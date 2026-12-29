from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from roller.harnesses.codex import (
    CODEX_ENCRYPTED_CONTENT_RETRIES,
    CodexConfig,
    CodexHarness,
    redact_api_base,
)
from roller.models import RunRequest, Task


def _session_meta(thread_id: str, **fields: object) -> bytes:
    record = {"type": "session_meta", "payload": {"id": thread_id, **fields}}
    return (json.dumps(record) + "\n").encode()


class CodexHarnessTests(unittest.TestCase):
    def _request(self, thinking: str | None = None) -> RunRequest:
        return RunRequest(
            index=0,
            task=Task(
                id="task",
                prompts=("hello",),
                source_index=0,
                thinking=thinking,
            ),
            model="gpt-5.6-sol",
            timeout_seconds=30,
        )

    def test_maps_named_host_secret_to_openai_api_key(self) -> None:
        harness = CodexHarness(CodexConfig(api_key_env="ROLLER_TEST_CODEX_KEY"), 0)
        with patch.dict(
            os.environ,
            {"ROLLER_TEST_CODEX_KEY": "secret", "HTTPS_PROXY": "proxy"},
            clear=True,
        ):
            environment = harness._environment(self._request())
        self.assertEqual(environment["OPENAI_API_KEY"], "secret")
        self.assertEqual(environment["HTTPS_PROXY"], "proxy")
        self.assertNotIn("ROLLER_TEST_CODEX_KEY", environment)

    def test_builds_version_stable_exec_command(self) -> None:
        harness = CodexHarness(
            CodexConfig(
                api_base="http://example.test/v1",
                reasoning_effort="high",
                reasoning_summary="detailed",
                web_search="disabled",
                supports_websockets=False,
            ),
            0,
        )
        command = harness._codex_command(
            "container", self._request(), "hello", resume=False
        )
        self.assertIn("--json", command)
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", command)
        self.assertIn('model_reasoning_effort="high"', command)
        self.assertIn('model_reasoning_summary="detailed"', command)
        self.assertIn('model_provider="roller_api"', command)
        self.assertIn(
            'model_providers.roller_api.base_url="http://example.test/v1"',
            command,
        )
        self.assertIn("model_providers.roller_api.supports_websockets=false", command)
        self.assertIn("disable_response_storage=true", command)
        self.assertEqual(command[-2:], ["--", "hello"])

    def _collect_rollouts(
        self, *rollouts: bytes, capture_calls: bool = True, copied: bytes | None = None
    ) -> tuple[CodexHarness, bytes | None]:
        runtime = MagicMock()
        runtime.exec.side_effect = lambda container, argv: subprocess.run(
            argv, capture_output=True, text=True, check=True
        )

        def copy_out(container, source, destination):
            destination.write_bytes(
                Path(source).read_bytes() if copied is None else copied
            )
            return subprocess.CompletedProcess([], 0)

        runtime.copy_out.side_effect = copy_out
        config = CodexConfig(
            api_base="http://example.test/v1", capture_calls=capture_calls
        )
        harness = CodexHarness(config, 0, runtime)
        with (
            tempfile.TemporaryDirectory() as home,
            patch("roller.harnesses.codex.CODEX_HOME_CONTAINER_PATH", home),
        ):
            sessions = Path(home) / "sessions"
            sessions.mkdir()
            for mtime, data in enumerate(rollouts, 1):
                path = sessions / f"rollout-{mtime}.jsonl"
                path.write_bytes(data)
                os.utime(path, (mtime, mtime))
            trace = harness._collect_trace("container", Path(home), 1)
            return harness, trace.read_bytes() if trace else None

    def _resume(self, harness: CodexHarness) -> list[str]:
        return harness._codex_argv(
            self._request(), "next", resume=True, api_base=harness.config.api_base
        )[2:4]

    def test_capture_resumes_root_when_a_subagent_rollout_is_newer(self) -> None:
        root = _session_meta("root", source="exec")
        for marker in (
            {"parent_thread_id": "root"},
            {"thread_source": "subagent"},
            {"source": {"subagent": "review"}},
            {"source": "subagent"},
            {"source": "SUBAGENT_REVIEW"},
            {"source": {"SubAgent": {"thread_spawn": {"depth": 1}}}},
            {"thread_source": "SubAgent", "source": "cli"},
            {"source": {"Internal": "guardian"}},
            {"source": {"internal": "memory_consolidation"}},
            {"thread_source": "MEMORY_CONSOLIDATION"},
            {"thread_source": "guardian_review"},
        ):
            with self.subTest(marker=marker):
                child = _session_meta("child", **marker)
                harness, trace = self._collect_rollouts(root, child)
                self.assertEqual(self._resume(harness), ["resume", "root"])
                self.assertEqual(trace, root)

    def test_capture_selects_newest_legitimate_root(self) -> None:
        for fields in (
            {},
            {"source": "cli"},
            {"source": "vscode", "thread_source": "user"},
            {"source": {"custom": "subagent-viewer"}},
            {"source": "not_subagent"},
            {"source": "my_subagent_client"},
        ):
            with self.subTest(fields=fields):
                root = _session_meta("root", **fields)
                harness, trace = self._collect_rollouts(_session_meta("older"), root)
                self.assertEqual(trace, root)
                self.assertEqual(self._resume(harness), ["resume", "root"])

    def test_capture_skips_broken_sibling_rollouts(self) -> None:
        root = _session_meta("root")
        harness, trace = self._collect_rollouts(
            root,
            b"",
            b"  \n",
            b'{"type":"session_meta","payload":',
            b"\xff\xfe\n",
            b'null\n[]\n"str"\n',
            b'{"type":"session_meta","payload":null}\n',
            b'{"type":"session_meta","payload":[]}\n',
            b'{"type":"event_msg","payload":{"id":"event"}}\n',
            b"\n" + _session_meta("child", source="subagent"),
            b"\xef\xbb\xbf" + _session_meta("child", source={"subagent": "review"}),
        )
        self.assertEqual(trace, root)
        self.assertEqual(self._resume(harness), ["resume", "root"])

    def test_capture_uses_first_valid_session_meta(self) -> None:
        event = b'{"type":"event_msg","payload":{"type":"boot"}}\n'
        child = event + _session_meta("child", source={"subagent": "review"})
        root = _session_meta("root")
        harness, trace = self._collect_rollouts(root, child + _session_meta("later"))
        self.assertEqual(trace, root)
        self.assertEqual(self._resume(harness), ["resume", "root"])

        prefix = b'\n{bad\n\xff\nnull\n{"type":"session_meta","payload":null}\n'
        for data in (prefix + event + root, b"\xef\xbb\xbf" + root + b"\xff\n"):
            with self.subTest(data=data):
                harness, trace = self._collect_rollouts(data)
                self.assertEqual(trace, data)
                self.assertEqual(self._resume(harness), ["resume", "root"])

    def test_capture_rechecks_copied_rollout_before_resume(self) -> None:
        for copied in (
            _session_meta("child", parent_thread_id="root"),
            _session_meta("child", thread_source="SUBAGENT"),
            _session_meta("child", source={"subagent": "review"}),
            _session_meta("worker", source={"internal": "memory_consolidation"}),
            b'{"type":"session_meta","payload":null}\n',
        ):
            with self.subTest(copied=copied):
                harness, trace = self._collect_rollouts(
                    _session_meta("root"), copied=copied
                )
                self.assertIsNone(harness._root_thread_id)
                self.assertIsNone(trace)
                with self.assertRaisesRegex(RuntimeError, "confirmed root thread"):
                    self._resume(harness)

    def test_child_only_rollouts_leave_resume_unconfirmed(self) -> None:
        child = _session_meta("child", source={"subagent": "review"})
        harness, trace = self._collect_rollouts(child)
        self.assertIsNone(trace)
        with self.assertRaisesRegex(RuntimeError, "confirmed root thread"):
            self._resume(harness)
        harness, trace = self._collect_rollouts(child, capture_calls=False)
        self.assertIsNone(trace)
        self.assertEqual(self._resume(harness), ["resume", "--last"])

    def test_attached_images_join_the_first_prompt_only(self) -> None:
        harness = CodexHarness(CodexConfig(workspace_container_path="/work"), 0)
        request = RunRequest(
            0,
            Task("task", ("hello",), 0, attach_images=("inputs/a.png", "inputs/b.jpg")),
            "gpt-5.6-sol",
            30,
        )
        first = harness._codex_command("container", request, "hello", resume=False)
        self.assertEqual(
            first[-6:],
            [
                "--image",
                "/work/inputs/a.png",
                "--image",
                "/work/inputs/b.jpg",
                "--",
                "hello",
            ],
        )
        resumed = harness._codex_command("container", request, "next", resume=True)
        self.assertNotIn("--image", resumed)
        self.assertNotIn(
            "--image",
            harness._codex_command("container", self._request(), "hello", resume=False),
        )

    def test_config_set_follows_roller_overrides_on_every_turn(self) -> None:
        harness = CodexHarness(
            CodexConfig(
                api_base="http://example.test/v1",
                config_set=(
                    ("model_providers.roller_api.stream_idle_timeout_ms", "1800000"),
                    ("model_verbosity", '"low"'),
                ),
            ),
            0,
        )
        harness._root_thread_id = "thread"
        for resume in (False, True):
            with self.subTest(resume=resume):
                command = harness._codex_command(
                    "container", self._request(), "hello", resume=resume
                )
                overrides = [
                    command[index + 1]
                    for index, argument in enumerate(command)
                    if argument == "-c"
                ]
                self.assertEqual(
                    overrides[-2:],
                    [
                        "model_providers.roller_api.stream_idle_timeout_ms=1800000",
                        'model_verbosity="low"',
                    ],
                )
                self.assertIn('model_provider="roller_api"', overrides)
                self.assertEqual(command[-2:], ["--", "hello"])

    def test_config_set_rejects_paths_roller_manages(self) -> None:
        for key, hint in (
            ("model_provider", "--codex-api-base"),
            ("model_providers.roller_api", "--codex-api-base"),
            ("model_providers.roller_api.base_url", "--codex-api-base"),
            ("model_reasoning_effort", "--thinking"),
            ("web_search", "--codex-web-search"),
            ("features", "Roller enables it"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, hint):
                    CodexConfig(config_set=((key, "1"),))
        with self.assertRaisesRegex(ValueError, "overlaps 'model_verbosity'"):
            CodexConfig(config_set=(("model_verbosity", "1"), ("model_verbosity", "2")))

    def test_config_set_may_disable_multi_agent_only_without_capture(self) -> None:
        setting = (("features.multi_agent", "false"),)
        self.assertEqual(CodexConfig(config_set=setting).config_set, setting)
        with self.assertRaisesRegex(ValueError, "--capture-calls"):
            CodexConfig(
                api_base="http://example.test/v1",
                capture_calls=True,
                config_set=setting,
            )

    def test_config_set_roller_provider_requires_api_base(self) -> None:
        setting = (("model_providers.roller_api.stream_idle_timeout_ms", "1800000"),)
        with self.assertRaisesRegex(ValueError, "--api-base / --codex-api-base"):
            CodexConfig(config_set=setting)
        config = CodexConfig(api_base="http://example.test/v1", config_set=setting)
        self.assertEqual(config.config_set, setting)

    def test_every_path_roller_passes_is_managed(self) -> None:
        options = {"api_base": "http://example.test/v1", "capture_calls": True}
        harness = CodexHarness(
            CodexConfig(**options, reasoning_effort="high", reasoning_summary="auto"), 0
        )
        command = harness._codex_command(
            "container", self._request(), "hello", resume=False
        )
        keys = [
            command[index + 1].split("=", 1)[0]
            for index, argument in enumerate(command)
            if argument == "-c"
        ] + [
            f"features.{command[index + 1]}"
            for index, argument in enumerate(command)
            if argument == "--enable"
        ]
        self.assertLessEqual(
            {"model_providers.roller_api.base_url", "features.multi_agent"}, set(keys)
        )
        for key in keys:
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "Roller sets itself"):
                    CodexConfig(**options, config_set=((key, "1"),))

    def test_task_effort_overrides_cli_and_rejects_openclaw_profiles(self) -> None:
        harness = CodexHarness(CodexConfig(reasoning_effort="low"), 0)
        self.assertEqual(harness._effective_effort(self._request("xhigh")), "xhigh")
        with self.assertRaisesRegex(ValueError, "reasoning-off"):
            harness._effective_effort(self._request("off"))
        with self.assertRaisesRegex(ValueError, "adaptive"):
            harness._effective_effort(self._request("adaptive"))
        self.assertEqual(harness._effective_effort(self._request("max")), "max")

    def test_forwards_advanced_effort_to_codex_for_runtime_validation(self) -> None:
        for effort in ("max", "ultra"):
            with self.subTest(effort=effort):
                harness = CodexHarness(CodexConfig(reasoning_effort=effort), 0)
                command = harness._codex_command(
                    "container", self._request(), "hello", resume=False
                )
                self.assertIn(f'model_reasoning_effort="{effort}"', command)

    def test_requires_absolute_http_api_base(self) -> None:
        with self.assertRaisesRegex(ValueError, "absolute http"):
            CodexConfig(api_base="example.test/v1")

    def test_full_wire_trace_requires_api_base_and_host_network(self) -> None:
        with self.assertRaisesRegex(ValueError, "full requires --api-base"):
            CodexConfig(wire_trace_mode="full")
        with self.assertRaisesRegex(ValueError, "network host"):
            CodexConfig(
                api_base="http://example.test/v1",
                wire_trace_mode="full",
                network=None,
            )

    def test_wire_proxy_retries_encrypted_content_rejections(self) -> None:
        harness = CodexHarness(CodexConfig(api_base="http://example.test/v1"), 0)
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("roller.harnesses.codex.WireTraceProxy") as proxy,
        ):
            harness._start_wire_proxy(Path(temporary))
        self.assertEqual(
            proxy.call_args.kwargs["encrypted_content_retries"],
            CODEX_ENCRYPTED_CONTENT_RETRIES,
        )
        self.assertGreater(CODEX_ENCRYPTED_CONTENT_RETRIES, 0)
        proxy.return_value.start.assert_called_once_with()

    def test_wire_proxy_shutdown_redacts_sensitive_body_fields(self) -> None:
        harness = CodexHarness(CodexConfig(), 0)
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "wire.jsonl"
            log_path.write_text(
                json.dumps({"body": {"api_key": "secret", "input": "keep"}}) + "\n",
                encoding="utf-8",
            )
            proxy = MagicMock(
                log_path=log_path, recording_error=None, responses_tools_path=None
            )
            harness._wire_proxy = proxy

            harness._stop_wire_proxy()

            entry = json.loads(log_path.read_text(encoding="utf-8"))
        proxy.stop.assert_called_once_with()
        self.assertEqual(entry["body"]["api_key"], "<redacted>")
        self.assertEqual(entry["body"]["input"], "keep")
        self.assertIsNone(harness._wire_proxy)

    def test_redacts_api_base_credentials_and_query(self) -> None:
        self.assertEqual(
            redact_api_base("https://user:secret@example.test:8443/v1?api_key=x"),
            "https://example.test:8443/v1",
        )


if __name__ == "__main__":
    unittest.main()
