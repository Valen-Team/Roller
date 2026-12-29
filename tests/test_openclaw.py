from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from itertools import product
from pathlib import Path
from unittest import mock

from roller.bundles import TaskBundleStore
from roller.docker_runtime import DockerRuntime
from roller.harnesses.openclaw import (
    OPENCLAW_STATE_CONTAINER_PATH,
    TRANSCRIPT_EXPORT_CONTAINER_PATH,
    OpenClawConfig,
    OpenClawHarness,
    prepare_model_config,
    validate_openclaw_thinking,
)
from roller.harnesses.openclaw_config import (
    DEFAULT_OPENCLAW_IMAGE,
    expand_env_placeholders,
    load_model_config,
)
from roller.models import HarnessResult, RunRequest, Task
from roller.tasks import load_tasks
from roller.usage import extract_openclaw_usage


class GatewayReadinessTests(unittest.TestCase):
    def test_gateway_startup_timeout_is_an_error_not_a_task_timeout(self):
        runtime = mock.Mock()
        runtime.run.return_value = subprocess.CompletedProcess([], 1)
        process = mock.Mock()
        process.poll.return_value = None
        harness = OpenClawHarness(
            OpenClawConfig(gateway_startup_timeout=0.001), 0, runtime=runtime
        )
        request = RunRequest(
            0, Task(id="hello", prompts=("hello",), source_index=0), "model", 300
        )
        session = mock.Mock()
        session.start.side_effect = lambda: harness._wait_for_gateway(
            "container", process
        )
        session.finish.side_effect = lambda status, error: HarnessResult(
            status=status, elapsed_seconds=1, error=error
        )
        with (
            mock.patch.object(harness, "create_session", return_value=session),
            mock.patch("roller.harnesses.openclaw.time.sleep"),
        ):
            result = harness.run(request, Path("sample"), 1)

        self.assertEqual(result.status, "error")
        self.assertEqual(
            result.error,
            "OpenClaw gateway did not listen on port 18789 within 0.001s",
        )

    def test_checked_timeout_names_the_step_without_leaking_command(self):
        runtime = mock.Mock()
        runtime.run.side_effect = subprocess.TimeoutExpired(
            ["docker", "run", "-e", "API_KEY=secret"], 60
        )
        harness = OpenClawHarness(OpenClawConfig(), 0, runtime=runtime)

        with self.assertRaisesRegex(
            RuntimeError, "^container startup timed out after 60s$"
        ) as raised:
            harness._checked(
                ["run", "-e", "API_KEY=secret"], "container startup", timeout=60
            )

        # Tracebacks logged by the collector must not print the command either.
        self.assertTrue(raised.exception.__suppress_context__)

    def test_slow_probe_retries_within_startup_budget(self):
        runtime = DockerRuntime()
        runtime.run = mock.Mock(
            side_effect=[
                subprocess.TimeoutExpired("docker exec", 2),
                subprocess.CompletedProcess([], 0),
            ]
        )
        process = mock.Mock()
        process.poll.return_value = None
        harness = OpenClawHarness(
            OpenClawConfig(gateway_startup_timeout=10), 0, runtime=runtime
        )
        with mock.patch(
            "roller.harnesses.openclaw.time.monotonic", side_effect=[0, 0, 2]
        ):
            harness._wait_for_gateway("container", process)
        self.assertEqual(runtime.run.call_count, 2)

    def test_probe_timeouts_still_respect_startup_deadline(self):
        runtime = DockerRuntime()
        runtime.run = mock.Mock(side_effect=subprocess.TimeoutExpired("docker exec", 2))
        process = mock.Mock()
        process.poll.return_value = None
        harness = OpenClawHarness(
            OpenClawConfig(gateway_startup_timeout=3), 0, runtime=runtime
        )
        with mock.patch(
            "roller.harnesses.openclaw.time.monotonic", side_effect=[0, 0, 2, 4]
        ):
            with self.assertRaisesRegex(RuntimeError, "gateway did not listen.*3s"):
                harness._wait_for_gateway("container", process)
        self.assertEqual(runtime.run.call_count, 2)


class StartupBudgetTests(unittest.TestCase):
    def test_startup_commands_are_clipped_to_the_task_budget(self):
        calls = []

        class Runtime(FakeDockerRuntime):
            def run(self, args, timeout=None):
                calls.append((args[0], timeout))
                return super().run(args, timeout)

        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            0,
            runtime=Runtime(),
        )
        task = Task("task", ("hi",), 0, setup_commands=("sleep 3",))
        with tempfile.TemporaryDirectory() as tmp:
            result = harness.run(
                RunRequest(0, task, "provider/model", 5), Path(tmp), attempt=1
            )

        self.assertEqual(result.status, "ok")
        # From ``docker run`` through setup/configuration to the first gateway probe.
        start = calls.index(next(call for call in calls if call[0] == "run"))
        startup = [timeout for _, timeout in calls[start : calls.index(("exec", 2))]]
        self.assertGreater(len(startup), 5)
        self.assertTrue(
            all(timeout is not None and timeout <= 5 for timeout in startup)
        )

    def test_step_cut_short_by_the_budget_is_a_task_timeout(self):
        def expire(args, timeout=None):
            time.sleep(timeout)
            raise subprocess.TimeoutExpired(args, timeout)

        runtime = mock.Mock()
        runtime.run.side_effect = expire
        harness = OpenClawHarness(OpenClawConfig(), 0, runtime=runtime)
        harness.deadline = time.monotonic() + 0.05
        with self.assertRaisesRegex(
            TimeoutError, "^task setup command: task time budget exhausted$"
        ):
            harness._checked(
                ["exec", "c", "sleep", "3"], "task setup command", timeout=60
            )
        # Once the budget is spent, no further command starts.
        with self.assertRaisesRegex(TimeoutError, "task time budget exhausted"):
            harness._checked(["exec", "c", "true"], "task setup command")
        self.assertEqual(runtime.run.call_count, 1)

    def test_gateway_wait_cut_short_by_the_budget_is_a_task_timeout(self):
        runtime = mock.Mock()
        runtime.run.return_value = subprocess.CompletedProcess([], 1)
        process = mock.Mock()
        process.poll.return_value = None
        harness = OpenClawHarness(
            OpenClawConfig(gateway_startup_timeout=240), 0, runtime=runtime
        )
        harness.deadline = time.monotonic() + 0.3
        with self.assertRaisesRegex(
            TimeoutError, "gateway startup: task time budget exhausted"
        ):
            harness._wait_for_gateway("container", process)


class FakeProcess:
    def __init__(self, gateway: bool = False) -> None:
        self.gateway = gateway
        self.running = True
        self.returncode = None

    def poll(self):
        return None if self.running else self.returncode

    def wait(self, timeout=None):
        if not self.gateway:
            self.running = False
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.running = False
        self.returncode = 0

    def kill(self):
        self.running = False
        self.returncode = -9


class FakeDockerRuntime(DockerRuntime):
    """A runtime whose process boundary answers instead of running Docker.

    The named verbs are inherited from ``DockerRuntime`` and reach this ``run``
    unchanged, so the assertions below see the same argv a real container
    would have been given.
    """

    def __init__(self, version: str = "2026.1.0") -> None:
        super().__init__()
        self.version = version
        self.commands: list[list[str]] = []
        self.agent_messages: list[str] = []
        self.assistant_extractions = 0
        self.gateway_started = False

    def run(self, args, timeout=None):
        args = list(args)
        self.commands.append(args)
        if args and args[0] in ("rm", "stop"):
            self.gateway_started = False  # the gateway went with its container
        if args and "connect_ex" in args[-1]:
            # Nothing listens on the gateway port until the gateway starts.
            return subprocess.CompletedProcess(args, 0 if self.gateway_started else 111)
        stdout = f"{self.version}\n" if args[-2:] == ["openclaw", "--version"] else ""
        if args and "ROLLER_SDK_LAST_ASSISTANT" in args[-1]:
            self.assistant_extractions += 1
            stdout = (
                json.dumps(
                    {
                        "content": "done",
                        "assistant_count": self.assistant_extractions,
                    }
                )
                + "\n"
            )
        if (
            args
            and args[0] == "cp"
            and f":{TRANSCRIPT_EXPORT_CONTAINER_PATH}" in args[1]
        ):
            destination = Path(args[2])
            event = {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "openai-completions",
                    "content": [{"type": "text", "text": "done"}],
                    "usage": {"input": 3, "output": 2, "totalTokens": 5},
                },
            }
            destination.write_text(json.dumps(event) + "\n", encoding="utf-8")
        if args and args[0] == "cp" and ":/tmp_workspace/deliverables/." in args[1]:
            destination = Path(args[2])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "report.md").write_text("generated", encoding="utf-8")
            (destination / "extra.log").write_text("also collected", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    def popen(self, args, log_path, append=False):
        args = list(args)
        self.commands.append(args)
        if "agent" in args:
            self.agent_messages.append(args[args.index("--message") + 1])
        if any("exec openclaw gateway" in argument for argument in args):
            self.gateway_started = True
        return FakeProcess(gateway="gateway" in args)

    @staticmethod
    def close_log(process):
        return None


class FakeCacheTraceRuntime(FakeDockerRuntime):
    def run(self, args, timeout=None):
        result = super().run(args, timeout=timeout)
        args = list(args)
        if args and args[0] == "cp" and ":/tmp/roller-cache-trace.jsonl" in args[1]:
            Path(args[2]).write_text(
                json.dumps({"options": {"apiKey": "secret"}}) + "\n",
                encoding="utf-8",
            )
        return result


class CliDeliveryCopyRuntime(FakeDockerRuntime):
    """Transcripts that also record the CLI-delivered copy of each reply."""

    def run(self, args, timeout=None):
        result = super().run(args, timeout=timeout)
        args = list(args)
        if (
            args
            and args[0] == "cp"
            and f":{TRANSCRIPT_EXPORT_CONTAINER_PATH}" in args[1]
        ):
            with Path(args[2]).open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "type": "message",
                            "message": {
                                "role": "assistant",
                                "api": "cli",
                                "content": [{"type": "text", "text": "done"}],
                                "usage": {"input": 3, "output": 2, "totalTokens": 5},
                            },
                        }
                    )
                    + "\n"
                )
        return result


class CliOnlyReplyRuntime(FakeDockerRuntime):
    """A transcript with a real CLI reply and no provider original."""

    def run(self, args, timeout=None):
        result = super().run(args, timeout=timeout)
        args = list(args)
        if (
            args
            and args[0] == "cp"
            and f":{TRANSCRIPT_EXPORT_CONTAINER_PATH}" in args[1]
        ):
            path = Path(args[2])
            reply = json.loads(path.read_text(encoding="utf-8"))
            reply["message"]["api"] = "cli"
            user = {
                "type": "message",
                "message": {"role": "user", "content": self.agent_messages[0]},
            }
            path.write_text(
                json.dumps(user) + "\n" + json.dumps(reply) + "\n",
                encoding="utf-8",
            )
        return result


class OpenClawHelpersTests(unittest.TestCase):
    def test_rejects_advanced_thinking_on_known_downgrading_openclaw(self) -> None:
        for level in ("xhigh", "adaptive", "max", "ultra"):
            with self.subTest(level=level):
                with self.assertRaisesRegex(RuntimeError, "silently downgrade"):
                    validate_openclaw_thinking("OpenClaw 2026.3.11 (29dc654)", level)
        validate_openclaw_thinking("OpenClaw 2026.3.11 (29dc654)", "high")

    def test_modern_thinking_capabilities_are_owned_by_openclaw(self) -> None:
        for version in ("OpenClaw 2026.7.1", "OpenClaw 2026.8.0"):
            for level in ("xhigh", "adaptive", "max", "ultra"):
                with self.subTest(version=version, level=level):
                    validate_openclaw_thinking(version, level)

    def test_legacy_response_preserves_unicode_line_separators(self) -> None:
        class Runtime(FakeDockerRuntime):
            def run(self, args, timeout=None):
                if "ROLLER_SDK_LAST_ASSISTANT" in args[-1]:
                    return subprocess.CompletedProcess(args, 1, "", "SDK unavailable")
                if "ROLLER_LEGACY_LAST_ASSISTANT" not in args[-1]:
                    return super().run(args, timeout)
                # Keep both session roots inside the temporary directory.
                script = args[-1].replace("/root/.openclaw", ".openclaw")
                return subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=temporary,
                    env={"OPENCLAW_STATE_DIR": temporary, "PYTHONUTF8": "1"},
                    capture_output=True,
                    encoding="utf-8",
                    timeout=10,
                )

        def reply(text: str) -> str:
            return json.dumps(
                {"message": {"role": "assistant", "content": text}}, ensure_ascii=False
            )

        harness = OpenClawHarness(OpenClawConfig(), 0, runtime=Runtime())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "agents/main/sessions/roller.jsonl"
            path.parent.mkdir(parents=True)
            prompt = '{"message":{"role":"user","content":"hi"}}'
            for sep, eol, history in product(
                ("\u0085", "\u2028", "\u2029"),
                ("\n", "\r\n", "\r"),
                ([], [reply("old")], [reply("old"), "invalid"]),
            ):
                with self.subTest(sep=sep, eol=eol, history=history):
                    text = f"new{sep}reply"
                    rows = [*history, prompt, reply(text)]
                    path.write_bytes(eol.join(rows).encode("utf-8"))
                    self.assertEqual(
                        harness._latest_assistant_content("box"),
                        (text, 2 if history else 1),
                    )

    def test_defaults_to_stable_official_openclaw_image(self) -> None:
        self.assertEqual(OpenClawConfig().docker_image, DEFAULT_OPENCLAW_IMAGE)
        self.assertEqual(OpenClawConfig().gateway_startup_timeout, 240.0)

    def test_session_scope_matches_explicit_session_id_key(self) -> None:
        harness = OpenClawHarness(OpenClawConfig(session_id="roller"), worker_slot=0)
        self.assertEqual(
            harness._session_scope(),
            {
                "agentId": "main",
                "sessionId": "roller",
                "sessionKey": "agent:main:explicit:roller",
                "storePath": f"{OPENCLAW_STATE_CONTAINER_PATH}/agents/main/sessions/sessions.json",
            },
        )

    def test_both_transcript_readers_use_the_selected_session_store(self) -> None:
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(OpenClawConfig(), worker_slot=0, runtime=runtime)
        state = "/root/.openclaw"
        harness._latest_assistant_content("box", state_dir=state, session_id="second")
        harness._export_combined_transcript("box", ["second"], state_dir=state)
        scopes = [
            json.loads(arg.removeprefix("ROLLER_SESSION_SCOPE="))
            for command in runtime.commands
            for arg in command
            if arg.startswith("ROLLER_SESSION_SCOPE=")
        ]
        self.assertEqual(len(scopes), 2)
        for scope in scopes:
            self.assertEqual(scope["sessionId"], "second")
            self.assertEqual(
                scope["storePath"], f"{state}/agents/main/sessions/sessions.json"
            )

    def test_state_dir_keeps_legacy_image_compatibility(self) -> None:
        self.assertEqual(
            OpenClawHarness._state_dir_for_version("OpenClaw 2026.3.11 (29dc654)"),
            "/root/.openclaw",
        )
        self.assertEqual(
            OpenClawHarness._state_dir_for_version("OpenClaw 2026.7.1"),
            OPENCLAW_STATE_CONTAINER_PATH,
        )

    def test_expands_model_config_environment(self) -> None:
        value = {"providers": {"proxy": {"apiKey": "${API_KEY}", "other": 1}}}
        expanded = expand_env_placeholders(value, {"API_KEY": "secret"})
        self.assertEqual(expanded["providers"]["proxy"]["apiKey"], "secret")
        with self.assertRaisesRegex(ValueError, "missing environment variable"):
            expand_env_placeholders(value, {})

    def test_load_model_config_requires_object(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "models.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                load_model_config(path)

    def test_prepares_selected_model_for_reasoning_without_mutating_source(
        self,
    ) -> None:
        config = {
            "providers": {
                "proxy": {
                    "baseUrl": "http://example.test/v1",
                    "models": [
                        {"id": "plain", "name": "Plain"},
                        {"id": "think", "name": "Think", "tags": ["reasoning"]},
                    ],
                }
            }
        }

        prepared = prepare_model_config(config, "proxy/plain", enable_reasoning=True)

        models = prepared["providers"]["proxy"]["models"]
        self.assertTrue(models[0]["reasoning"])
        self.assertTrue(models[1]["reasoning"])
        self.assertNotIn("tags", models[1])
        self.assertNotIn("reasoning", config["providers"]["proxy"]["models"][1])
        self.assertEqual(
            config["providers"]["proxy"]["models"][1]["tags"], ["reasoning"]
        )

    def test_preserves_explicit_model_capabilities_and_effort_mapping(self) -> None:
        model = {
            "id": "plain",
            "name": "Plain",
            "reasoning": False,
            "tags": ["reasoning"],
            "thinkingLevelMap": {"medium": "high"},
            "compat": {
                "supportsReasoningEffort": False,
                "supportedReasoningEfforts": ["low", "high"],
                "reasoningEffortMap": {"medium": "high"},
            },
        }
        config = {"providers": {"proxy": {"models": [model]}}}
        original = json.loads(json.dumps(config))

        prepared = prepare_model_config(
            config,
            "proxy/plain",
            enable_reasoning=True,
        )

        saved = prepared["providers"]["proxy"]["models"][0]
        self.assertFalse(saved["reasoning"])
        self.assertEqual(saved["thinkingLevelMap"], model["thinkingLevelMap"])
        self.assertEqual(saved["compat"], model["compat"])
        self.assertNotIn("tags", saved)
        self.assertEqual(config, original)

    def test_rollout_limits_preserve_explicit_and_unset_reasoning(self) -> None:
        for capability in (None, False, True):
            for enable_reasoning in (False, True):
                with self.subTest(capability=capability, enabled=enable_reasoning):
                    model = {"id": "selected", "maxTokens": 1024}
                    if capability is not None:
                        model["reasoning"] = capability
                    config = {
                        "providers": {
                            "proxy": {
                                "timeoutSeconds": 30,
                                "models": [model, {"id": "other", "maxTokens": 2048}],
                            }
                        }
                    }
                    original = json.loads(json.dumps(config))
                    prepared = prepare_model_config(
                        config,
                        "proxy/selected",
                        enable_reasoning=enable_reasoning,
                        request_timeout_seconds=90,
                        max_tokens=8192,
                    )
                    provider = prepared["providers"]["proxy"]
                    selected = provider["models"][0]
                    self.assertEqual(provider["timeoutSeconds"], 90)
                    self.assertEqual(selected["maxTokens"], 8192)
                    if capability is None and not enable_reasoning:
                        self.assertNotIn("reasoning", selected)
                    else:
                        self.assertIs(
                            selected["reasoning"],
                            True if capability is None else capability,
                        )
                    self.assertEqual(
                        provider["models"][1],
                        original["providers"]["proxy"]["models"][1],
                    )
                    self.assertEqual(config, original)

    def test_no_keep_thinking_requires_interceptable_model_config(self) -> None:
        task = Task(id="task", prompts=("hello",), source_index=0)
        request = RunRequest(0, task, "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                wire_trace_mode="off",
                keep_thinking=False,
            ),
            worker_slot=0,
            runtime=FakeDockerRuntime(),
        )

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "requires --model-config"):
                harness._start_wire_proxy(request, Path(temporary))

    def test_cache_trace_redaction_failure_removes_unsanitized_file(self) -> None:
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image"),
            worker_slot=0,
            runtime=FakeCacheTraceRuntime(),
        )

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "cache_trace.jsonl"
            with mock.patch(
                "roller.harnesses.openclaw.redact_jsonl_file",
                side_effect=RuntimeError("redaction failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "redaction failed"):
                    harness._collect_cache_trace("container", Path(temporary))
            self.assertFalse(destination.exists())

    def test_extracts_usage_from_raw_trace(self) -> None:
        events = [
            {"type": "message", "message": {"role": "user", "content": "hello"}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "usage": {
                        "input": 10,
                        "output": 4,
                        "cacheRead": 3,
                        "cacheWrite": 2,
                        "totalTokens": 19,
                        "cost": {"total": 0.12},
                    },
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "usage": {"input": 2, "output": 1, "cost": {"total": 0.03}},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "trace.jsonl"
            trace.write_text(
                "\n".join(json.dumps(event) for event in events) + "\nnot-json\n",
                encoding="utf-8",
            )
            usage = extract_openclaw_usage(trace)

        self.assertEqual(usage["input_tokens"], 12)
        self.assertEqual(usage["output_tokens"], 5)
        self.assertEqual(usage["total_tokens"], 22)
        self.assertEqual(usage["request_count"], 2)
        self.assertEqual(usage["cost_usd"], 0.15)

    def test_extracts_usage_skipping_cli_delivery_copies(self) -> None:
        reply_usage = {
            "input": 16000,
            "output": 677,
            "totalTokens": 16677,
            "cost": {"total": 0.05},
        }
        events = [
            {"type": "message", "message": {"role": "user", "content": "hello"}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "openai-completions",
                    "content": [{"type": "text", "text": "done"}],
                    "usage": reply_usage,
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "cli",
                    "content": [{"type": "text", "text": "done"}],
                    "usage": dict(reply_usage),
                },
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "trace.jsonl"
            trace.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            usage = extract_openclaw_usage(trace)

        self.assertEqual(usage["request_count"], 1)
        self.assertEqual(usage["input_tokens"], 16000)
        self.assertEqual(usage["output_tokens"], 677)
        self.assertEqual(usage["total_tokens"], 16677)
        self.assertEqual(usage["cost_usd"], 0.05)

    def test_missing_total_tokens_falls_back_to_cache_inclusive_sum(self) -> None:
        events = [
            {"type": "message", "message": {"role": "user", "content": "hello"}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "openai-completions",
                    "provider": "provider",
                    "model": "model",
                    "content": [{"type": "text", "text": "done"}],
                    "stopReason": "stop",
                    "usage": {
                        "input": 10,
                        "output": 2,
                        "cacheRead": 3,
                        "cacheWrite": 1,
                    },
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "cli",
                    "provider": "provider",
                    "model": "model",
                    "content": [{"type": "text", "text": "done"}],
                    "stopReason": "stop",
                    "usage": {
                        "input": 10,
                        "output": 2,
                        "cacheRead": 3,
                        "cacheWrite": 1,
                        "totalTokens": 16,
                    },
                },
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "trace.jsonl"
            trace.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            usage = extract_openclaw_usage(trace)

        # One model request: the mirror is deduplicated and the provider's
        # fallback total is cache-inclusive, matching the CLI's explicit 16
        # instead of the old input+output fallback (12) or a double count (28).
        self.assertEqual(usage["request_count"], 1)
        self.assertEqual(usage["total_tokens"], 16)
        self.assertEqual(usage["cache_read_tokens"], 3)
        self.assertEqual(usage["cache_write_tokens"], 1)

    def _run_with_redaction_setting(
        self,
        returncode: int,
        setting=("openclaw", "config", "set", "logging.redactSensitive", "off"),
    ):
        setting = list(setting)

        class Runtime(FakeDockerRuntime):
            def run(self, args, timeout=None):
                result = super().run(args, timeout)
                if list(args)[-5:] == setting:
                    return subprocess.CompletedProcess(
                        args, returncode, "", "Unrecognized key"
                    )
                return result

        runtime = Runtime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            0,
            runtime=runtime,
        )
        request = RunRequest(0, Task("task", ("hi",), 0), "provider/model", 30)
        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)
        tails = [command[-5:] for command in runtime.commands]
        gateway = next(
            i for i, c in enumerate(runtime.commands) if "openclaw gateway" in c[-1]
        )
        return result, tails.index(setting), gateway

    def test_container_runs_the_inspected_image_id_or_the_tag(self) -> None:
        for image_id, expected in (
            ("sha256:inspected", "sha256:inspected"),
            ("", "test-image"),
        ):

            class Runtime(FakeDockerRuntime):
                def run(self, args, timeout=None):
                    result = super().run(args, timeout)
                    if list(args[:2]) == ["image", "inspect"]:
                        return subprocess.CompletedProcess(args, 0, image_id, "")
                    return result

            runtime = Runtime()
            harness = OpenClawHarness(
                OpenClawConfig(docker_image="test-image", set_image_model=False),
                0,
                runtime=runtime,
            )
            request = RunRequest(0, Task("task", ("hi",), 0), "provider/model", 30)
            with (
                self.subTest(image_id=image_id),
                tempfile.TemporaryDirectory() as temporary,
            ):
                result = harness.run(request, Path(temporary), attempt=1)
                self.assertEqual(result.status, "ok", result.error)
                start = next(c for c in runtime.commands if c[0] == "run")
                # A tag that moves after inspection cannot change the image in use.
                self.assertEqual(start[-4], expected)

    def test_session_transcript_redaction_is_disabled_before_the_gateway_starts(
        self,
    ) -> None:
        result, setting, gateway = self._run_with_redaction_setting(0)
        self.assertEqual(result.status, "ok")
        self.assertLess(setting, gateway)

    def test_openclaw_without_the_redaction_setting_still_runs(self) -> None:
        # Releases that retired logging.redactSensitive reject it.
        with self.assertLogs("roller.harnesses.openclaw", "WARNING") as logs:
            result, _, _ = self._run_with_redaction_setting(1)
        self.assertEqual(result.status, "ok")
        self.assertIn("logging.redactSensitive", logs.output[0])

    HEARTBEAT_OFF = (
        "openclaw",
        "config",
        "set",
        "agents.defaults.heartbeat.every",
        "0m",
    )

    def test_heartbeat_polls_are_disabled_before_the_gateway_starts(self) -> None:
        result, setting, gateway = self._run_with_redaction_setting(
            0, self.HEARTBEAT_OFF
        )
        self.assertEqual(result.status, "ok")
        self.assertLess(setting, gateway)
        with self.assertRaisesRegex(ValueError, "Roller sets itself"):
            OpenClawConfig(config_set=(("agents.defaults.heartbeat.every", "30m"),))

    def test_openclaw_that_rejects_the_heartbeat_setting_still_runs(self) -> None:
        with self.assertLogs("roller.harnesses.openclaw", "WARNING") as logs:
            result, _, _ = self._run_with_redaction_setting(1, self.HEARTBEAT_OFF)
        self.assertEqual(result.status, "ok")
        self.assertIn("heartbeat", logs.output[0])

    def test_attached_images_mark_the_first_message_and_stay_out_of_the_prompts(
        self,
    ) -> None:
        task = Task(
            id="task",
            prompts=("Describe it", "Finish"),
            source_index=0,
            attach_images=("inputs/chart.png",),
        )
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=runtime,
        )
        with tempfile.TemporaryDirectory() as temporary:
            session = harness.create_session(
                RunRequest(
                    index=0, task=task, model="provider/model", timeout_seconds=30
                ),
                Path(temporary),
                1,
            )
            session.start()
            for prompt in task.prompts:
                session.send(prompt, 30)
            self.assertEqual(session.messages, ["Describe it", "Finish"])
            session.finish("ok")

        workspace = harness.config.workspace_container_path
        self.assertEqual(
            runtime.agent_messages,
            [
                f"[media attached: {workspace}/inputs/chart.png (image/png)]\nDescribe it",
                "Finish",
            ],
        )

    def test_harness_collects_raw_trace_and_sends_messages_without_shell_quoting(
        self,
    ) -> None:
        task = Task(
            id="task",
            prompts=("Use $HOME and 'quotes' literally", "Finish"),
            source_index=0,
            setup_commands=("true",),
        )
        request = RunRequest(
            index=0,
            task=task,
            model="provider/model",
            timeout_seconds=30,
        )
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            result = harness.run(request, output_dir, attempt=1)
            canonical_trace = (output_dir / "rollout" / "trace.jsonl").read_text(
                encoding="utf-8"
            )

        self.assertEqual(result.status, "ok")
        self.assertEqual(
            runtime.agent_messages, ["Use $HOME and 'quotes' literally", "Finish"]
        )
        self.assertIn('"assistant"', canonical_trace)
        self.assertEqual(result.usage["total_tokens"], 5)
        flattened_commands = [" ".join(command) for command in runtime.commands]
        self.assertTrue(
            any(
                f"OPENCLAW_STATE_DIR={OPENCLAW_STATE_CONTAINER_PATH}" in command
                for command in flattened_commands
            )
        )
        container_command = next(
            command for command in runtime.commands if command[:2] == ["run", "-d"]
        )
        self.assertEqual(container_command[container_command.index("--user") + 1], "0")
        self.assertTrue(
            any(
                "ROLLER_SDK_EXPORT_TRANSCRIPT" in command
                for command in flattened_commands
            )
        )
        self.assertTrue(
            any(
                "openclaw config set gateway.mode local" in command
                for command in flattened_commands
            )
        )
        self.assertTrue(
            any(
                "openclaw config set gateway.bind loopback" in command
                for command in flattened_commands
            )
        )
        self.assertTrue(
            any(
                "ROLLER_GATEWAY_PORT=18789" in command for command in flattened_commands
            )
        )

    def test_harness_counts_single_request_when_transcript_has_cli_delivery_copy(
        self,
    ) -> None:
        task = Task(id="task", prompts=("Summarize inputs",), source_index=0)
        request = RunRequest(
            index=0,
            task=task,
            model="provider/model",
            timeout_seconds=30,
        )
        runtime = CliDeliveryCopyRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            result = harness.run(request, output_dir, attempt=1)
            raw_trace = (output_dir / "rollout" / "trace.jsonl").read_text(
                encoding="utf-8"
            )
            trajectory = json.loads(
                (output_dir / "rollout" / "trace_ACTF.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.status, "ok")
        # The raw trace keeps both events for traceability...
        self.assertEqual(raw_trace.count('"assistant"'), 2)
        # ...while usage and the ACTF trajectory count the reply once.
        self.assertEqual(result.usage["request_count"], 1)
        self.assertEqual(result.usage["total_tokens"], 5)
        self.assertEqual(len(trajectory["steps"]), 1)

    def test_trace_conversion_failure_does_not_invalidate_evaluation(self) -> None:
        task = Task(id="task", prompts=("Summarize inputs",), source_index=0)
        request = RunRequest(0, task, "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=FakeDockerRuntime(),
        )

        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch(
                "roller.actf.openclaw.convert_openclaw_trace",
                side_effect=ValueError("invalid trace"),
            ),
        ):
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "ok", result.error)
        self.assertIsNone(result.trajectory_path)
        self.assertEqual(
            result.metadata["trajectory_conversion"],
            {
                "status": "unavailable",
                "target": "actf",
                "error": "invalid trace",
            },
        )

    def test_cli_only_reply_finalizes_as_successful_sft_sample(self) -> None:
        from roller.collector import CollectionConfig, Collector

        request = RunRequest(
            0, Task("cli-only", ("Summarize inputs",), 0), "provider/model", 30
        )
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=CliOnlyReplyRuntime(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collector = Collector(CollectionConfig(root), lambda slot: harness)
            result = collector.collect([request])[0]
            self.assertEqual(result["status"], "ok", result.get("error"))
            self.assertEqual(result["usage"]["request_count"], 1)
            self.assertEqual(result["usage"]["total_tokens"], 5)
            sft = json.loads((root / "sft.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(
                [message["role"] for message in sft["messages"]],
                ["system", "user", "assistant"],
            )
            self.assertEqual(sft["messages"][-1]["content"], "done")

    def test_harness_passes_thinking_to_each_agent_turn_and_clears_retry_traces(
        self,
    ) -> None:
        task = Task(id="task", prompts=("first", "second"), source_index=0)
        request = RunRequest(0, task, "provider/model", 30)
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                thinking="high",
                wire_trace_mode="off",
                set_image_model=False,
            ),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "rollout").mkdir()
            (output_dir / "cache_trace.jsonl").write_text("stale", encoding="utf-8")
            (output_dir / "wire_trace.jsonl").write_text("stale", encoding="utf-8")
            (output_dir / "rollout" / "wire_strip.jsonl").write_text(
                "stale", encoding="utf-8"
            )

            result = harness.run(request, output_dir, attempt=2)

            self.assertFalse((output_dir / "cache_trace.jsonl").exists())
            self.assertFalse((output_dir / "wire_trace.jsonl").exists())
            self.assertFalse((output_dir / "rollout" / "wire_strip.jsonl").exists())

        self.assertEqual(result.status, "ok")
        agent_commands = [command for command in runtime.commands if "agent" in command]
        self.assertEqual(len(agent_commands), 2)
        gateway_command = next(
            command
            for command in runtime.commands
            if any("openclaw gateway" in argument for argument in command)
        )
        self.assertIn("/roller/task/environment", gateway_command[-1])
        self.assertIn("exec openclaw gateway", gateway_command[-1])
        gateway_token = next(
            value
            for value in gateway_command
            if value.startswith("OPENCLAW_GATEWAY_TOKEN=")
        )
        for command in agent_commands:
            self.assertEqual(command[command.index("--thinking") + 1], "high")
            self.assertIn(gateway_token, command)

    def test_config_set_runs_after_roller_settings_and_before_gateway(self) -> None:
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                wire_trace_mode="off",
                config_set=(
                    ("diagnostics.stuckSessionAbortMs", "2700000"),
                    ("agents.defaults.timeoutSeconds", "-1"),
                ),
            ),
            worker_slot=0,
            runtime=runtime,
        )
        request = RunRequest(0, Task("task", ("solve",), 0), "provider/model", 30)

        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "ok", result.error)
        commands = runtime.commands
        overrides = [
            index
            for index, command in enumerate(commands)
            if command[2:6] == ["openclaw", "config", "set", "--"]
        ]
        self.assertEqual(
            [commands[index][6:] for index in overrides],
            [
                ["diagnostics.stuckSessionAbortMs", "2700000"],
                ["agents.defaults.timeoutSeconds", "-1"],
            ],
        )
        image_model = next(
            index
            for index, command in enumerate(commands)
            if "agents.defaults.imageModel.primary" in command
        )
        gateway = next(
            index
            for index, command in enumerate(commands)
            if any("exec openclaw gateway" in argument for argument in command)
        )
        self.assertLess(image_model, overrides[0])
        self.assertLess(overrides[-1], gateway)

    def test_config_set_rejects_paths_roller_manages(self) -> None:
        for key, hint in (
            ("gateway.port", "--gateway-port"),
            ("gateway", "--gateway-port"),
            ("gateway.auth.mode", "token per rollout"),
            ("models.providers.local.baseUrl", "--model-config"),
            ("agents.defaults", "--model"),
            ("agents.defaults.thinkingDefault", "--thinking"),
            ('diagnostics["cacheTrace"].enabled', "--cache-trace"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, hint):
                    OpenClawConfig(config_set=((key, "1"),))
        # Siblings of managed paths stay open.
        config = OpenClawConfig(
            config_set=(
                ("diagnostics.stuckSessionAbortMs", "2700000"),
                ("agents.defaults.timeoutSeconds", "900"),
            )
        )
        self.assertEqual(len(config.config_set), 2)

    def test_every_path_roller_sets_is_managed(self) -> None:
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                wire_trace_mode="off",
                thinking="high",
                search_provider="brave",
                capture_cache_trace=True,
                set_image_model=True,
            ),
            worker_slot=0,
            runtime=runtime,
        )
        request = RunRequest(0, Task("task", ("solve",), 0), "provider/model", 30)

        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "ok", result.error)
        keys = [
            command[5]
            for command in runtime.commands
            if command[2:5] == ["openclaw", "config", "set"]
        ]
        self.assertLessEqual(
            {"gateway.auth.token", "tools.web.search.provider"}, set(keys)
        )
        for key in keys:
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "Roller sets itself"):
                    OpenClawConfig(config_set=((key, "1"),))

    def test_occupied_gateway_port_fails_before_the_gateway_starts(self) -> None:
        class OccupiedPortRuntime(FakeDockerRuntime):
            def run(self, args, timeout=None):
                if args and "connect_ex" in args[-1]:
                    self.commands.append(list(args))
                    return subprocess.CompletedProcess(args, 0)  # someone listens
                return super().run(args, timeout)

        runtime = OccupiedPortRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", wire_trace_mode="off"),
            worker_slot=2,
            runtime=runtime,
        )
        request = RunRequest(0, Task("task", ("solve",), 0), "provider/model", 30)

        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "error")
        self.assertIn("gateway port 18809 is already in use", result.error)
        self.assertFalse(
            any(
                any("exec openclaw gateway" in argument for argument in command)
                for command in runtime.commands
            )
        )

    def test_gateway_port_is_checked_only_on_the_host_network(self) -> None:
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", network="bridge"),
            worker_slot=0,
            runtime=runtime,
        )
        harness._ensure_gateway_port_free("container")
        self.assertEqual(runtime.commands, [])

    def test_harness_passes_task_max_override_without_downgrading(self) -> None:
        task = Task(
            id="task",
            prompts=("solve",),
            source_index=0,
            thinking="max",
        )
        request = RunRequest(0, task, "provider/model", 30)
        runtime = FakeDockerRuntime()
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                thinking="low",
                wire_trace_mode="off",
                set_image_model=False,
            ),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "ok")
        config_command = next(
            command
            for command in runtime.commands
            if "agents.defaults.thinkingDefault" in command
        )
        self.assertEqual(config_command[-1], "max")
        agent_command = next(
            command for command in runtime.commands if "agent" in command
        )
        self.assertEqual(agent_command[agent_command.index("--thinking") + 1], "max")

    def test_modern_harness_passes_explicit_levels_without_injecting_a_default(
        self,
    ) -> None:
        for level in ("ultra", "off", None):
            with self.subTest(level=level):
                runtime = FakeDockerRuntime(version="OpenClaw 2026.7.1")
                harness = OpenClawHarness(
                    OpenClawConfig(
                        docker_image="test-image",
                        thinking=level,
                        wire_trace_mode="off",
                        set_image_model=False,
                    ),
                    worker_slot=0,
                    runtime=runtime,
                )
                request = RunRequest(
                    0,
                    Task("task", ("solve",), 0),
                    "provider/model",
                    30,
                )

                with tempfile.TemporaryDirectory() as temporary:
                    result = harness.run(request, Path(temporary), attempt=1)

                self.assertEqual(result.status, "ok", result.error)
                agent = next(
                    command for command in runtime.commands if "agent" in command
                )
                defaults = [
                    command
                    for command in runtime.commands
                    if "agents.defaults.thinkingDefault" in command
                ]
                if level is None:
                    self.assertNotIn("--thinking", agent)
                    self.assertEqual(defaults, [])
                else:
                    self.assertEqual(agent[agent.index("--thinking") + 1], level)
                    self.assertEqual(defaults[0][-1], level)

    def test_markdown_inside_one_message_remains_one_turn(self) -> None:
        prompt = (
            "## Round 1\nKeep this whole message.\n## Round 2\nStill the same message."
        )
        task = Task(id="task", prompts=(prompt,), source_index=0)
        request = RunRequest(0, task, "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image"),
            worker_slot=0,
            runtime=FakeDockerRuntime(),
        )

        self.assertEqual(harness._prompts(request), (prompt,))

    def test_new_session_boundary_uses_fresh_id_and_keeps_one_container(self) -> None:
        runtime = FakeDockerRuntime()
        task = Task(
            id="task",
            prompts=("first", "second"),
            source_index=0,
            new_session=(False, True),
        )
        request = RunRequest(0, task, "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(docker_image="test-image", set_image_model=False),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            result = harness.run(request, Path(temporary), attempt=1)

        self.assertEqual(result.status, "ok", result.error)
        agent_commands = [command for command in runtime.commands if "agent" in command]
        self.assertEqual(len(agent_commands), 2)
        self.assertEqual(
            [command[command.index("--session-id") + 1] for command in agent_commands],
            ["roller", "roller-2"],
        )
        starts = [
            command for command in runtime.commands if command[:2] == ["run", "-d"]
        ]
        self.assertEqual(len(starts), 1)

    def test_subagent_drain_failure_preserves_successful_root_turn(self) -> None:
        runtime = FakeDockerRuntime()
        request = RunRequest(0, Task("task", ("first",), 0), "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                set_image_model=False,
                capture_calls=True,
                model_config={},
            ),
            0,
            runtime=runtime,
        )
        with tempfile.TemporaryDirectory() as tmp:
            session = harness.create_session(request, Path(tmp), attempt=1)
            session.container_started = True
            session.gateway_process = FakeProcess(gateway=True)
            harness.capture = mock.Mock(errors=[])
            with mock.patch.object(
                harness, "_checked", side_effect=TimeoutError("pending announcement")
            ):
                turn = session.send("first", 30)
            self.assertEqual(turn.content, "done")
            self.assertEqual(turn.return_code, 0)
            self.assertEqual(session.messages, ["first"])
            self.assertIn("pending announcement", harness.capture.errors[0])

    def test_retained_error_container_is_stopped_to_release_gateway_port(self) -> None:
        runtime = FakeDockerRuntime()
        request = RunRequest(0, Task("task", ("first",), 0), "provider/model", 30)
        harness = OpenClawHarness(
            OpenClawConfig(
                docker_image="test-image",
                set_image_model=False,
                keep_container_on_error=True,
            ),
            worker_slot=0,
            runtime=runtime,
        )

        with tempfile.TemporaryDirectory() as temporary:
            session = harness.create_session(request, Path(temporary), attempt=1)
            session.start()
            result = session.finish("error", "test failure")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.metadata["container"], session.container)
        self.assertIn(["stop", "--time", "1", session.container], runtime.commands)
        self.assertNotIn(["rm", "-f", session.container], runtime.commands)

    def test_harness_mounts_bundle_injects_context_and_collects_all_outputs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "inputs").mkdir()
            (root / "inputs" / "input.txt").write_text("input", encoding="utf-8")
            (root / "SYSTEM.md").write_text("system", encoding="utf-8")
            tasks_path = root / "tasks.json"
            tasks_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "bundle",
                            "prompt": "write outputs/report.md",
                            "files": {
                                "output_dir": "deliverables",
                                "inputs": ["inputs/input.txt"],
                                "context": [{"role": "system", "source": "SYSTEM.md"}],
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            task = load_tasks(tasks_path)[0]
            store = TaskBundleStore(root / "run")
            bundle = store.prepare(task)
            request = RunRequest(0, task, "provider/model", 30, bundle=bundle)
            runtime = FakeDockerRuntime()
            harness = OpenClawHarness(
                OpenClawConfig(docker_image="test-image", set_image_model=False),
                worker_slot=0,
                runtime=runtime,
            )
            output_dir = root / "sample"
            result = harness.run(request, output_dir, attempt=1)

            flattened_commands = [" ".join(command) for command in runtime.commands]

            self.assertEqual(result.status, "ok")
            self.assertEqual(
                result.metadata["provenance"]["task_bundle_digest"],
                bundle.manifest_digest,
            )
            self.assertTrue(result.metadata["output_collection"]["passed"])
            self.assertEqual(
                result.metadata["output_collection"]["agent_output_dir"],
                "deliverables",
            )
            self.assertEqual(result.metadata["output_collection"]["file_count"], 2)
            self.assertTrue((output_dir / "results" / "report.md").is_file())
            self.assertTrue((output_dir / "results" / "extra.log").is_file())
            self.assertTrue(
                any(
                    "/roller/task/inputs:ro" in command
                    for command in flattened_commands
                )
            )
            self.assertTrue(
                any(
                    "/tmp_workspace/inputs/input.txt:ro" in command
                    for command in flattened_commands
                )
            )
            self.assertTrue(
                any(
                    '/roller/task/context/. "$HOME"/' in command
                    for command in flattened_commands
                )
            )
            # The agent runs in OpenClaw's own workspace path, which is a link
            # to the task workspace, so the session records that path.
            self.assertTrue(
                any(
                    "ln -s /tmp_workspace /root/.openclaw/workspace" in command
                    for command in flattened_commands
                )
            )
            self.assertTrue(
                any(
                    "openclaw config set agents.defaults.workspace "
                    "/root/.openclaw/workspace" in command
                    for command in flattened_commands
                )
            )

    def test_copy_input_mode_uses_a_writable_workspace_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "seed.txt").write_text("before", encoding="utf-8")
            tasks_path = root / "tasks.json"
            tasks_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "editable",
                            "prompt": "edit seed.txt",
                            "files": {
                                "inputs": ["seed.txt"],
                                "input_mode": "copy",
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            task = load_tasks(tasks_path)[0]
            bundle = TaskBundleStore(root / "run").prepare(task)
            request = RunRequest(0, task, "provider/model", 30, bundle=bundle)
            runtime = FakeDockerRuntime()
            harness = OpenClawHarness(
                OpenClawConfig(docker_image="test-image", set_image_model=False),
                worker_slot=0,
                runtime=runtime,
            )

            result = harness.run(request, root / "sample", attempt=1)
            commands = [" ".join(command) for command in runtime.commands]

            self.assertEqual(result.status, "ok", result.error)
            self.assertFalse(
                any("/tmp_workspace/seed.txt:ro" in command for command in commands)
            )
            self.assertTrue(
                any(
                    "cp -a /roller/task/inputs/. /tmp_workspace/" in command
                    and "chmod -R u+w /tmp_workspace" in command
                    for command in commands
                )
            )


if __name__ == "__main__":
    unittest.main()
