from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_gateway_ports import isolate_gateway_ports

from roller.bundles import TaskBundleStore
from roller.cli import _build_parser, _collect, _init
from roller.cli.collect import _jsonl_equivalent
from roller.cli.preflight import _docker_preflight
from roller.harnesses.codex import codex_effort
from roller.models import RunRequest, Task, UserSimulatorSpec
from roller.tasks import load_tasks
from roller.thinking_capabilities import (
    ThinkingCapabilities,
    ThinkingCapability,
    validate_thinking_requests,
)


class CliTests(unittest.TestCase):
    def test_init_writes_examples_and_keeps_existing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            models = root / "examples" / "config" / "openclaw" / "models.json"
            models.parent.mkdir(parents=True)
            models.write_text("edited")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    _init(_build_parser().parse_args(["init", str(root)])), 0
                )
            self.assertEqual(models.read_text(), "edited")
            self.assertTrue((root / "examples" / "tasks" / "tasks.jsonl").is_file())
            self.assertTrue((root / "examples" / "env" / "api.env.example").is_file())
            self.assertTrue((root / "examples" / "benchmarks" / "base.yaml").is_file())
            self.assertEqual(list((root / "examples").rglob("*.env")), [])
            self.assertIn("1 existing files kept", output.getvalue())
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--tasks",
                    str(root / "examples" / "tasks" / "tasks.jsonl"),
                    "--model",
                    "provider/model",
                    "--dry-run",
                ]
            )
            self.assertEqual(len(load_tasks(Path(args.tasks))), 4)

    def test_review_preflight_matrix_uses_runtime_endpoint_and_codex_rules(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = root / "tasks.jsonl"
            tasks.write_text(json.dumps({"id": "hello", "prompt": "say hello"}) + "\n")
            capabilities = root / "capabilities.json"
            capabilities.write_text(
                json.dumps(
                    {
                        "schema_version": "roller.thinking-capabilities/v1",
                        "profiles": [
                            {
                                "harness": "claude-code",
                                "model": "served-model",
                                "api_base": "http://gateway.test",
                                "supported_efforts": ["low"],
                            }
                        ],
                    }
                )
            )
            for endpoint in (
                "http://gateway.test",
                "http://gateway.test/v1",
                "http://gateway.test/v1/messages",
            ):
                args = _build_parser().parse_args(
                    [
                        "collect",
                        "--tasks",
                        str(tasks),
                        "--harness",
                        "claude-code",
                        "--model",
                        "served-model",
                        "--thinking",
                        "high",
                        "--claude-api-base",
                        endpoint,
                        "--thinking-capabilities",
                        str(capabilities),
                        "--dry-run",
                    ]
                )
                with (
                    self.subTest(endpoint=endpoint),
                    self.assertRaisesRegex(ValueError, "not declared supported"),
                ):
                    _collect(args)
            for effort in ("off", "adaptive"):
                args = _build_parser().parse_args(
                    [
                        "collect",
                        "--tasks",
                        str(tasks),
                        "--harness",
                        "codex",
                        "--model",
                        "served-model",
                        "--thinking",
                        effort,
                        "--dry-run",
                    ]
                )
                with self.subTest(effort=effort), self.assertRaises(ValueError):
                    _collect(args)

    def test_codex_preflight_rejects_runtime_unsupported_efforts(self):
        for effort in ("off", "adaptive"):
            with self.subTest(effort=effort), self.assertRaises(ValueError):
                request = RunRequest(
                    0,
                    Task(
                        id="task", prompts=("hello",), source_index=0, thinking=effort
                    ),
                    "model",
                    30,
                )
                validate_thinking_requests(
                    [request],
                    cli_harness="codex",
                    harness="codex",
                    api_base=None,
                    default_effort=None,
                    effort_validator=codex_effort,
                    capabilities=None,
                )

    def test_capabilities_use_logical_effort_for_simulator_and_resolve_endpoint(self):
        profiles = ThinkingCapabilities(
            (
                ThinkingCapability(
                    harness="claude-code",
                    model="sim-model",
                    supported_efforts=frozenset({"ultra"}),
                    api_base="http://gateway.test",
                ),
            )
        )
        task = Task(
            id="task",
            prompts=("hello",),
            source_index=0,
            user_simulator=UserSimulatorSpec(
                instruction="test",
                harness="claude-code",
                model="sim-model",
                thinking="ultra",
            ),
        )
        request = RunRequest(0, task, "agent-model", 30)
        validate_thinking_requests(
            [request],
            cli_harness="pi",
            harness="claude-code",
            api_base=lambda model: "http://gateway.test/",
            default_effort="low",
            effort_validator=lambda effort: "ultracode",
            capabilities=profiles,
        )
        denied = ThinkingCapabilities(
            (
                ThinkingCapability(
                    harness="claude-code",
                    model="sim-model",
                    supported_efforts=frozenset({"low"}),
                ),
            )
        )
        with self.assertRaisesRegex(ValueError, "not declared supported"):
            validate_thinking_requests(
                [request],
                cli_harness="pi",
                harness="claude-code",
                api_base=None,
                default_effort="low",
                effort_validator=lambda effort: "ultracode",
                capabilities=denied,
            )

    def test_retired_cot_flags_are_rejected(self) -> None:
        for flag, value in (
            ("--external-thinking", "external"),
            ("--external-thinking", "external_always"),
            ("--external-thinking", "off"),
            ("--claude-signature-recovery", "fill"),
            ("--claude-signature-recovery", "prefer"),
            ("--claude-signature-recovery-attempts", "2"),
            ("--claude-signature-recovery-max-tokens", "8192"),
        ):
            with self.subTest(flag=flag, value=value):
                errors = io.StringIO()
                with (
                    contextlib.redirect_stderr(errors),
                    self.assertRaises(SystemExit) as raised,
                ):
                    _build_parser().parse_args(
                        ["collect", "--tasks", "tasks.jsonl", flag, value]
                    )
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("unrecognized arguments", errors.getvalue())

    def test_jsonl_equivalence_ignores_object_key_order(self) -> None:
        self.assertTrue(
            _jsonl_equivalent(
                b'{"id":"one","runtime":{"image":"test","args":{"a":1,"b":2}}}\n',
                b'{"runtime":{"args":{"b":2,"a":1},"image":"test"},"id":"one"}\n',
            )
        )
        self.assertFalse(_jsonl_equivalent(b'{"id":"one"}\n', b'{"id":"two"}\n'))

    def test_parser_accepts_samples_grader_parallel_and_bench_timeout_scale(
        self,
    ) -> None:
        collect = _build_parser().parse_args(
            [
                "collect",
                "--tasks",
                "tasks.jsonl",
                "--samples",
                "3",
                "--grader-parallel",
                "2",
            ]
        )
        export = _build_parser().parse_args(
            [
                "bench",
                "export",
                "pinchbench",
                "/bench",
                "-o",
                "tasks.jsonl",
                "--timeout-multiplier",
                "2.5",
            ]
        )
        self.assertEqual((collect.samples, collect.grader_parallel), (3, 2))
        self.assertEqual(collect.gateway_startup_timeout, 240.0)
        self.assertEqual(export.timeout_multiplier, 2.5)

    def test_contextual_skillsbench_defaults_are_applied(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = root / "tasks" / "demo"
            (task / "environment" / "skills").mkdir(parents=True)
            (task / "verifier").mkdir()
            (task / "environment" / "Dockerfile").write_text(
                "FROM python:3.12-slim\nWORKDIR /root\n", encoding="utf-8"
            )
            (task / "verifier" / "test.sh").write_text(
                "echo 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
            )
            (task / "task.md").write_text(
                "---\nmetadata:\n  category: demo\n"
                "agent:\n  timeout_sec: 30\n"
                "verifier:\n  timeout_sec: 30\n"
                "environment:\n  build_timeout_sec: 30\n"
                "---\n\nDo it.\n",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--bench",
                    "skillsbench",
                    "--bench-root",
                    str(root),
                    "--model",
                    "test-model",
                    "--dry-run",
                ]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(_collect(args), 0)
            payload = json.loads(output.getvalue())

        self.assertEqual(payload["samples"], 3)
        self.assertEqual(payload["trajectories"], 3)
        self.assertEqual(payload["opencode_max_steps"], 100)
        self.assertEqual(payload["opencode_output_tokens"], 32768)
        self.assertTrue(payload["opencode_vision"])

    def test_parser_requires_exactly_one_task_source(self) -> None:
        parser = _build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["collect", "--dry-run"])
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "collect",
                    "--tasks",
                    "tasks.jsonl",
                    "--bench",
                    "pinchbench",
                ]
            )

    def test_one_command_bench_dry_run_loads_selection_and_task_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks_dir = root / "tasks"
            assets_dir = root / "assets"
            tasks_dir.mkdir()
            assets_dir.mkdir()
            (tasks_dir / "manifest.yaml").write_text(
                "run_first: [task_sanity]\ncategories:\n  setup: [task_sanity]\n",
                encoding="utf-8",
            )
            (tasks_dir / "task_sanity.md").write_text(
                """---
id: task_sanity
name: Sanity
category: setup
grading_type: automated
timeout_seconds: 45
---

## Prompt

Say hello.

## Automated Checks

```python
def grade(transcript, workspace_path):
    return {"ok": 1.0}
```
""",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--bench",
                    "pinchbench",
                    "--bench-root",
                    str(root),
                    "--bench-task-id",
                    "task_sanity",
                    "--model",
                    "provider/model",
                    "--timeout",
                    "5",
                    "--dry-run",
                ]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = _collect(args)

        payload = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(payload["bench"]["name"], "pinchbench")
        self.assertEqual(payload["bench"]["task_ids"], ["task_sanity"])
        self.assertEqual(payload["tasks"], 1)
        self.assertEqual(payload["plan"][0]["timeout_seconds"], 45)

    def test_dry_run_model_label_preserves_upstream_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tasks = Path(temporary) / "tasks.jsonl"
            tasks.write_text(
                json.dumps({"id": "hello", "prompt": "say hello"}) + "\n",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--tasks",
                    str(tasks),
                    "--model",
                    "provider/external-served-id",
                    "--model-label",
                    "display-model",
                    "--dry-run",
                ]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                _collect(args)

        payload = json.loads(output.getvalue())
        self.assertEqual(payload["models"], ["provider/external-served-id"])
        self.assertEqual(payload["model_labels"], ["display-model"])
        self.assertEqual(payload["plan"][0]["model"], "provider/external-served-id")
        self.assertEqual(payload["plan"][0]["model_label"], "display-model")

    def test_dry_run_reports_bundle_digests_without_writing_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "brief.md").write_text("read me", encoding="utf-8")
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                json.dumps(
                    {
                        "id": "hello",
                        "prompt": "say hello",
                        "files": {"inputs": ["brief.md"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--tasks",
                    str(tasks),
                    "--model",
                    "provider/model",
                    "--output",
                    str(root / "runs"),
                    "--dry-run",
                ]
            )
            before = sorted(path.name for path in root.iterdir())
            output = io.StringIO()
            with (
                contextlib.redirect_stdout(output),
                patch(
                    "roller.cli.collect.tempfile.TemporaryDirectory",
                    side_effect=AssertionError("dry-run must not copy inputs"),
                ),
            ):
                self.assertEqual(_collect(args), 0)
            self.assertEqual(sorted(path.name for path in root.iterdir()), before)

            task = load_tasks(tasks)[0]
            bundle = TaskBundleStore(root / "run").prepare(task)

        row = json.loads(output.getvalue())["plan"][0]
        self.assertEqual(row["task_bundle_digest"], bundle.manifest_digest)
        self.assertEqual(row["input_tree_digest"], bundle.input_tree_digest)
        self.assertEqual(row["context_manifest_digest"], bundle.context_manifest_digest)

    def test_openclaw_model_must_be_declared_by_its_configured_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                json.dumps({"id": "hello", "prompt": "say hello"}) + "\n",
                encoding="utf-8",
            )
            config = root / "models.json"
            config.write_text(
                json.dumps(
                    {
                        "providers": {
                            "proxy": {
                                "baseUrl": "http://127.0.0.1:9/v1",
                                "apiKey": "placeholder",
                                "models": [
                                    {"id": "served-model"},
                                    {"id": "other-model"},
                                ],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            def dry_run(model: str) -> int:
                args = _build_parser().parse_args(
                    [
                        "collect",
                        "--tasks",
                        str(tasks),
                        "--model",
                        model,
                        "--model-config",
                        str(config),
                        "--dry-run",
                    ]
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    return _collect(args)

            self.assertEqual(dry_run("proxy/served-model"), 0)
            with self.assertRaisesRegex(
                ValueError,
                "'proxy/typo' is not declared for provider 'proxy'.*served-model, other-model",
            ):
                dry_run("proxy/typo")
            # A provider outside the file may be one OpenClaw ships itself.
            with self.assertLogs("roller.harnesses.openclaw_config", "WARNING") as logs:
                self.assertEqual(dry_run("builtin/model"), 0)
            self.assertIn("provider 'builtin' is not in --model-config", logs.output[0])

    def test_collect_help_groups_shared_options_by_scope(self) -> None:
        parser = _build_parser()
        collect_parser = parser._subparsers._group_actions[0].choices["collect"]
        groups = {
            group.title: {action.dest for action in group._group_actions}
            for group in collect_parser._action_groups
        }

        self.assertIn("thinking", groups["Harness runtime and trajectory"])
        self.assertIn("thinking_capabilities", groups["Harness runtime and trajectory"])
        self.assertIn("wire_trace", groups["Harness runtime and trajectory"])
        self.assertIn("model_config", groups["OpenClaw"])
        self.assertIn("openclaw_model_request_timeout", groups["OpenClaw"])
        self.assertIn("openclaw_max_tokens", groups["OpenClaw"])
        self.assertNotIn("thinking", groups["OpenClaw"])
        self.assertIn("api_base", groups["Harness API"])
        self.assertIn("api_key_env", groups["Harness API"])
        self.assertIn("pi_api_base", groups["Harness API"])

    def test_thinking_capabilities_reject_unsupported_effort_before_rollout(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                json.dumps({"id": "hello", "prompt": "say hello"}) + "\n",
                encoding="utf-8",
            )
            model_config = root / "models.json"
            model_config.write_text(
                json.dumps(
                    {
                        "providers": {
                            "test": {
                                "baseUrl": "http://gateway.test/v1",
                                "api": "openai-completions",
                                "models": [
                                    {"id": "served-model", "name": "served-model"}
                                ],
                            }
                        }
                    }
                )
            )
            for harness in (
                "hermes",
                "opencode",
                "deepseek",
                "pi",
                "codex",
                "claude-code",
                "openclaw",
            ):
                with self.subTest(harness=harness):
                    model = (
                        "test/served-model" if harness == "openclaw" else "served-model"
                    )
                    capabilities = root / f"{harness}-capabilities.json"
                    capabilities.write_text(
                        json.dumps(
                            {
                                "schema_version": "roller.thinking-capabilities/v1",
                                "profiles": [
                                    {
                                        "harness": harness,
                                        "model": model,
                                        "api_base": "http://gateway.test/v1",
                                        "supported_efforts": ["low"],
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    args = _build_parser().parse_args(
                        [
                            "collect",
                            "--tasks",
                            str(tasks),
                            "--harness",
                            harness,
                            "--model",
                            model,
                            "--api-base",
                            "http://gateway.test/v1/",
                            "--thinking",
                            "high",
                            "--thinking-capabilities",
                            str(capabilities),
                            "--dry-run",
                        ]
                        + (
                            ["--model-config", str(model_config)]
                            if harness == "openclaw"
                            else []
                        )
                    )
                    with self.assertRaisesRegex(ValueError, "not declared supported"):
                        _collect(args)

    def test_parser_accepts_codex_harness_options(self) -> None:
        args = _build_parser().parse_args(
            [
                "collect",
                "--tasks",
                "tasks.jsonl",
                "--harness",
                "codex",
                "--api-key-env",
                "ROLLER_CODEX_KEY",
                "--api-base",
                "http://example.test/v1",
                "--thinking",
                "xhigh",
                "--reasoning-summary",
                "detailed",
                "--codex-websockets",
            ]
        )
        self.assertEqual(args.harness, "codex")
        self.assertEqual(args.api_key_env, "ROLLER_CODEX_KEY")
        self.assertEqual(args.thinking, "xhigh")
        self.assertEqual(args.reasoning_summary, "detailed")
        self.assertTrue(args.codex_websockets)

    def test_parser_accepts_openclaw_model_request_timeout(self) -> None:
        args = _build_parser().parse_args(
            [
                "collect",
                "--tasks",
                "tasks.jsonl",
                "--harness",
                "openclaw",
                "--model-config",
                "models.json",
                "--openclaw-model-request-timeout",
                "300",
                "--openclaw-max-tokens",
                "32768",
            ]
        )

        self.assertEqual(args.openclaw_model_request_timeout, 300)
        self.assertEqual(args.openclaw_max_tokens, 32768)

    def test_parser_accepts_claude_code_harness_options(self) -> None:
        args = _build_parser().parse_args(
            [
                "collect",
                "--tasks",
                "tasks.jsonl",
                "--harness",
                "claude-code",
                "--api-key-env",
                "ROLLER_ANTHROPIC_KEY",
                "--anthropic-base-url",
                "http://example.test/v1/messages",
                "--thinking",
                "high",
                "--claude-max-turns",
                "20",
                "--claude-max-thinking-tokens",
                "4096",
                "--claude-permission-mode",
                "bypassPermissions",
            ]
        )
        self.assertEqual(args.harness, "claude-code")
        self.assertEqual(args.api_key_env, "ROLLER_ANTHROPIC_KEY")
        self.assertEqual(args.api_base, "http://example.test/v1/messages")
        self.assertEqual(args.thinking, "high")
        self.assertEqual(args.claude_max_turns, 20)
        self.assertEqual(args.claude_max_thinking_tokens, 4096)

    def test_claude_code_dry_run_normalizes_without_docker_or_secret(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tasks = Path(temporary) / "tasks.jsonl"
            tasks.write_text(
                json.dumps({"id": "hello", "prompt": "say hello"}) + "\n",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    "collect",
                    "--tasks",
                    str(tasks),
                    "--harness",
                    "claude-code",
                    "--model",
                    "claude-sonnet-4-6-thinking",
                    "--api-base",
                    "http://example.test/v1/messages",
                    "--thinking",
                    "high",
                    "--dry-run",
                ]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = _collect(args)
        payload = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(payload["harness"], "claude-code")
        self.assertEqual(payload["trajectories"], 1)
        self.assertEqual(payload["plan"][0]["turns"]["count"], 1)

    def test_task_harness_is_used_when_cli_harness_is_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tasks = Path(temporary) / "tasks.jsonl"
            tasks.write_text(
                json.dumps(
                    {
                        "id": "hello",
                        "harness": "codex",
                        "model": "gpt-model",
                        "prompt": "say hello",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                ["collect", "--tasks", str(tasks), "--dry-run"]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = _collect(args)
        payload = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(payload["harness"], "codex")
        self.assertEqual(payload["plan"][0]["harness"], "codex")

    @patch("roller.cli.preflight.subprocess.run")
    @patch("roller.cli.preflight.shutil.which", return_value="/usr/bin/docker")
    def test_docker_preflight_returns_resolved_image_id(self, _which, run) -> None:
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "27.5.1\n", ""),
            subprocess.CompletedProcess([], 0, "sha256:image-id\n", ""),
        ]

        digest = _docker_preflight("docker", "openclaw:test")

        self.assertEqual(digest, "sha256:image-id")

    @patch("roller.cli.preflight.subprocess.run")
    @patch("roller.cli.preflight.shutil.which", return_value="/usr/bin/docker")
    def test_docker_preflight_requires_a_local_image(self, _which, run) -> None:
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "27.5.1\n", ""),
            subprocess.CompletedProcess([], 1, "", "No such image"),
        ]

        with self.assertRaisesRegex(RuntimeError, "pull or load it first"):
            _docker_preflight("docker", "missing:test")


class LaunchIntervalCliTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        isolate_gateway_ports(self)
        self.tasks = self.root / "tasks.jsonl"
        self.tasks.write_text(json.dumps({"id": "task", "prompt": "hi"}) + "\n")
        self.intervals = []
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(
            patch("roller.cli.collect._docker_preflight", return_value="image-id")
        )
        patches.enter_context(
            patch("roller.cli.collect.Collector", side_effect=self._collector)
        )

    def _collector(self, config, harness_factory):
        self.intervals.append(config.launch_interval)
        collector = MagicMock()
        collector.collect.return_value = []
        return collector

    def invoke(self, *extra: str) -> int:
        args = [
            "collect",
            "--tasks",
            str(self.tasks),
            "--model",
            "provider/model",
            "--output",
            str(self.root / "runs"),
            "--run-name",
            "run",
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return _collect(_build_parser().parse_args(args))

    def test_defaults_to_no_spacing(self) -> None:
        args = _build_parser().parse_args(["collect", "--tasks", "t.jsonl"])
        self.assertEqual(args.launch_interval, 0.0)

    def test_rejects_negative_or_non_finite_values(self) -> None:
        for value in ("-1", "inf", "nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "--launch-interval"):
                    self.invoke("--launch-interval", value)

    def test_dry_run_reports_the_interval(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _collect(
                _build_parser().parse_args(
                    [
                        "collect",
                        "--tasks",
                        str(self.tasks),
                        "--model",
                        "provider/model",
                        "--dry-run",
                        "--launch-interval",
                        "5",
                    ]
                )
            )
        self.assertEqual(json.loads(output.getvalue())["launch_interval"], 5.0)

    def test_recorded_in_info_but_not_locked_so_resume_may_change_it(self) -> None:
        self.invoke("--launch-interval", "5")
        run = self.root / "runs" / "run"
        info = json.loads((run / "info.json").read_text())
        self.assertEqual(info["configuration"]["launch_interval"], 5.0)
        self.assertNotIn("launch_interval", (run / "lock.json").read_text())

        self.invoke("--launch-interval", "12", "--resume")
        self.assertEqual(self.intervals, [5.0, 12.0])


class RetryBackoffCliTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        isolate_gateway_ports(self)
        self.tasks = self.root / "tasks.jsonl"
        self.tasks.write_text(json.dumps({"id": "task", "prompt": "hi"}) + "\n")
        self.backoffs = []
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(
            patch("roller.cli.collect._docker_preflight", return_value="image-id")
        )
        patches.enter_context(
            patch("roller.cli.collect.Collector", side_effect=self._collector)
        )

    def _collector(self, config, harness_factory):
        self.backoffs.append(config.retry_backoff)
        collector = MagicMock()
        collector.collect.return_value = []
        return collector

    def invoke(self, *extra: str) -> int:
        args = [
            "collect",
            "--tasks",
            str(self.tasks),
            "--model",
            "provider/model",
            "--output",
            str(self.root / "runs"),
            "--run-name",
            "run",
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return _collect(_build_parser().parse_args(args))

    def test_defaults_to_immediate_retries(self) -> None:
        args = _build_parser().parse_args(["collect", "--tasks", "t.jsonl"])
        self.assertEqual(args.retry_backoff, 0.0)

    def test_rejects_negative_or_non_finite_values(self) -> None:
        for value in ("-1", "inf", "nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "--retry-backoff"):
                    self.invoke("--retry-backoff", value)

    def test_recorded_in_info_but_not_locked_so_resume_may_change_it(self) -> None:
        self.invoke()
        run = self.root / "runs" / "run"
        default_lock = (run / "lock.json").read_text()
        info = json.loads((run / "info.json").read_text())
        self.assertEqual(info["configuration"]["retry_backoff"], 0.0)

        self.invoke("--retries", "2", "--retry-backoff", "30", "--resume")
        info = json.loads((run / "info.json").read_text())
        self.assertEqual(info["configuration"]["retry_backoff"], 30.0)
        self.assertEqual((run / "lock.json").read_text(), default_lock)
        self.assertEqual(self.backoffs, [0.0, 30.0])


class DoctorTests(unittest.TestCase):
    def test_doctor_succeeds_without_docker_and_reports_versions_and_extras(
        self,
    ) -> None:
        from roller.cli import main

        buf = io.StringIO()
        with (
            patch("roller.cli.doctor.shutil.which", return_value=None),
            patch("roller.cli.doctor._dist_version", return_value=None),
            patch("roller.cli.doctor.importlib.metadata.entry_points", return_value=[]),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor"])

        self.assertEqual(ctx.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("Python:", out)
        self.assertIn("roller-agent:", out)
        self.assertIn("Docker: not found", out)
        self.assertIn("Optional extras:", out)
        self.assertIn("swebench-pro: not installed", out)
        self.assertIn("stirrup:", out)
        self.assertIn("Sandbox providers: none discovered", out)

    def test_doctor_reports_docker_and_sandbox_providers_when_available(self) -> None:
        from roller.cli import main

        ep = MagicMock()
        ep.name = "custom"
        ep.value = "custom_pkg:CustomSandbox"
        fake_runtime = MagicMock()
        fake_runtime.version.return_value = subprocess.CompletedProcess(
            args=["docker", "version"],
            returncode=0,
            stdout="27.0.3\n",
            stderr="",
        )
        versions = {"e2b": "2.66.0"}
        buf = io.StringIO()
        with (
            patch(
                "roller.cli.doctor.shutil.which", return_value="/usr/local/bin/docker"
            ),
            patch("roller.cli.doctor.DockerRuntime", return_value=fake_runtime),
            patch(
                "roller.cli.doctor._dist_version",
                side_effect=lambda name: versions.get(name),
            ),
            patch("roller.cli.doctor.sys.version_info", (3, 12, 0)),
            patch("roller.cli.doctor.sys.platform", "darwin"),
            patch(
                "roller.cli.doctor.importlib.metadata.entry_points", return_value=[ep]
            ),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor"])

        self.assertEqual(ctx.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("Docker: available (27.0.3)", out)
        self.assertIn("macOS host networking: check Docker Desktop", out)
        self.assertIn("custom (custom_pkg:CustomSandbox)", out)
        self.assertIn("e2b (roller.sandbox_e2b:E2BProvider, built-in)", out)

    def test_doctor_validates_extra_versions_python_markers_and_docker_errors(
        self,
    ) -> None:
        from roller.cli import main

        fake_runtime = MagicMock()
        fake_runtime.version.return_value = subprocess.CompletedProcess(
            args=["docker", "version"],
            returncode=1,
            stdout="",
            stderr="Cannot connect to the Docker daemon",
        )
        versions = {
            "pypdfium2": "4.30.0",
            "Pillow": "11.0.0",
            "stirrup": "0.2.2",
        }
        buf = io.StringIO()
        with (
            patch(
                "roller.cli.doctor.shutil.which", return_value="/usr/local/bin/docker"
            ),
            patch("roller.cli.doctor.DockerRuntime", return_value=fake_runtime),
            patch(
                "roller.cli.doctor._dist_version",
                side_effect=lambda name: versions.get(name),
            ),
            patch("roller.cli.doctor.sys.version_info", (3, 12, 0)),
            patch("roller.cli.doctor.sys.platform", "linux"),
            patch("roller.cli.doctor.importlib.metadata.entry_points", return_value=[]),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor"])

        self.assertEqual(ctx.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("Docker: daemon unavailable", out)
        self.assertNotIn("macOS host networking:", out)
        self.assertIn("pdf: incompatible (Pillow 11.0.0 (requires >=13))", out)
        self.assertIn("stirrup: installed (stirrup 0.2.2)", out)
        self.assertNotIn("conflicting Pillow requirements", out)

        buf = io.StringIO()
        with (
            patch("roller.cli.doctor.shutil.which", return_value=None),
            patch("roller.cli.doctor._dist_version", return_value=None),
            patch("roller.cli.doctor.sys.version_info", (3, 10, 14)),
            patch("roller.cli.doctor.importlib.metadata.entry_points", return_value=[]),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor"])

        self.assertEqual(ctx.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("pdf: unsupported (requires Python >= 3.11)", out)
        self.assertIn("e2b: unsupported (requires Python >= 3.11)", out)
        self.assertIn("stirrup: unsupported (requires Python >= 3.12)", out)

    def test_doctor_json_reports_all_facts_and_preserves_exit_code(self) -> None:
        from roller.cli import main

        ep = MagicMock()
        ep.name = "custom"
        ep.value = "custom_pkg:CustomSandbox"
        fake_runtime = MagicMock()
        fake_runtime.version.return_value = subprocess.CompletedProcess(
            args=["docker", "version"],
            returncode=0,
            stdout="27.0.3\n",
            stderr="",
        )
        versions = {"e2b": "2.66.0"}
        buf = io.StringIO()
        with (
            patch(
                "roller.cli.doctor.shutil.which", return_value="/usr/local/bin/docker"
            ),
            patch("roller.cli.doctor.DockerRuntime", return_value=fake_runtime),
            patch(
                "roller.cli.doctor._dist_version",
                side_effect=lambda name: versions.get(name),
            ),
            patch("roller.cli.doctor.sys.version_info", (3, 12, 0)),
            patch("roller.cli.doctor.sys.platform", "darwin"),
            patch(
                "roller.cli.doctor.importlib.metadata.entry_points", return_value=[ep]
            ),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor", "--json"])

        self.assertEqual(ctx.exception.code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["python"].startswith("3."))
        self.assertIn("roller_agent", data)
        self.assertEqual(data["docker"]["ok"], True)
        self.assertIn("27.0.3", data["docker"]["message"])
        self.assertIn("host networking", data["macos_host_networking"])
        names = [item["name"] for item in data["optional_extras"]]
        self.assertIn("swebench-pro", names)
        self.assertIn("e2b", names)
        self.assertIn("custom (custom_pkg:CustomSandbox)", data["sandbox_providers"])
        self.assertIn(
            "e2b (roller.sandbox_e2b:E2BProvider, built-in)",
            data["sandbox_providers"],
        )
        self.assertIsNone(data["warning"])

    def test_doctor_json_matches_text_facts_and_omits_macos_key_off_darwin(
        self,
    ) -> None:
        from roller.cli import main

        out = io.StringIO()
        with (
            patch("roller.cli.doctor.shutil.which", return_value=None),
            patch("roller.cli.doctor._dist_version", return_value=None),
            patch("roller.cli.doctor.sys.version_info", (3, 10, 14)),
            patch("roller.cli.doctor.sys.platform", "linux"),
            patch("roller.cli.doctor.importlib.metadata.entry_points", return_value=[]),
            contextlib.redirect_stdout(out),
            self.assertRaises(SystemExit),
        ):
            main(["doctor", "--json"])
        data = json.loads(out.getvalue())
        self.assertNotIn("macos_host_networking", data)
        self.assertEqual(data["docker"]["ok"], False)
        self.assertTrue(data["docker"]["message"].startswith("not found"))
        statuses = {item["name"]: item["status"] for item in data["optional_extras"]}
        self.assertIn("unsupported (requires Python >= 3.11)", statuses["pdf"])
        self.assertEqual(data["sandbox_providers"], [])

    def test_doctor_text_output_unchanged_without_json_flag(self) -> None:
        from roller.cli import main

        buf = io.StringIO()
        with (
            patch("roller.cli.doctor.shutil.which", return_value=None),
            patch("roller.cli.doctor._dist_version", return_value=None),
            patch("roller.cli.doctor.importlib.metadata.entry_points", return_value=[]),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            main(["doctor"])

        self.assertEqual(ctx.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("Python:", out)
        self.assertIn("Docker: not found", out)
        self.assertIn("Optional extras:", out)
        self.assertIn("Sandbox providers: none discovered", out)
        self.assertNotIn('"python"', out)


class BenchListJsonTests(unittest.TestCase):
    def test_parser_accepts_bench_list_json(self) -> None:
        args = _build_parser().parse_args(["bench", "list", "--json"])
        self.assertEqual(args.bench_command, "list")
        self.assertTrue(args.json)

    def test_bench_list_json_emits_all_adapters(self) -> None:
        from roller.benches import list_benches
        from roller.cli.bench import _bench

        adapters = list_benches()
        args = _build_parser().parse_args(["bench", "list", "--json"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exit_code = _bench(args)

        self.assertEqual(exit_code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload), len(adapters))
        self.assertEqual(
            [item["name"] for item in payload],
            [adapter.name for adapter in adapters],
        )
        for item, adapter in zip(payload, adapters):
            self.assertEqual(item["description"], adapter.description)
            self.assertEqual(item["variants"], list(adapter.variants))
            self.assertEqual(
                item["cli_options"],
                [
                    {
                        "flag": option.flag,
                        "yaml_key": option.yaml_key,
                        "help": option.help,
                    }
                    for option in adapter.cli_options
                ],
            )

    def test_bench_list_text_output_unchanged(self) -> None:
        from roller.cli.bench import _bench

        args = _build_parser().parse_args(["bench", "list"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exit_code = _bench(args)

        self.assertEqual(exit_code, 0)
        self.assertIn("qwenclawbench", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
