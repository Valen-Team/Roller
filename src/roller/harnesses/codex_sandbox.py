"""Execute and recover a native Codex session in a managed remote sandbox."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

from roller.blobs import BLOBS_DIR
from roller.capture_runtime import CaptureRuntime
from roller.execution import SandboxWorkspace, WorkspaceBackend, WorkspaceProcess
from roller.harnesses.codex_config import (
    CODEX_ENCRYPTED_CONTENT_RETRIES,
    CODEX_HOME_CONTAINER_PATH,
)
from roller.harnesses.container import (
    CONTEXT_CONTAINER_PATH,
    INPUTS_CONTAINER_PATH,
    WORKSPACE_INPUT_CONTAINER_PATH,
)
from roller.models import RunRequest
from roller.redaction import redact_jsonl_file
from roller.sandbox import SandboxRun
from roller.storage import atomic_write_json
from roller.token_ids import TOKEN_IDS_FILE

if TYPE_CHECKING:
    from roller.harnesses.codex import CodexHarness

logger = logging.getLogger(__name__)

WIRE_DIR = "/roller/codex-wire"
RECOVERY_TIMEOUT = 120


class CodexSandbox:
    def __init__(
        self,
        harness: CodexHarness,
        request: RunRequest,
        output_dir: Path,
        name: str,
        sandbox_run: SandboxRun,
    ) -> None:
        self.harness = harness
        self.request = request
        self.output_dir = output_dir
        self.name = name
        self.sandbox_run = sandbox_run
        self.backend: WorkspaceBackend | None = None
        self.environment: dict[str, str] = {}
        self.api_base: str | None = None
        self.proxy: WorkspaceProcess | None = None

    def _remaining(self, limit: float = 120) -> float:
        remaining = self.harness._bounded(limit, "Codex sandbox setup")
        assert remaining is not None
        return remaining

    def _checked(
        self, argv: list[str], description: str, *, cwd: str | None = None
    ) -> str:
        assert self.backend is not None
        result = self.backend.run(
            argv, cwd=cwd, env=self.environment, timeout=self._remaining()
        )
        if result.returncode:
            raise RuntimeError(
                f"{description} failed: {self.harness._error_text(result)}"
            )
        return result.stdout.strip()

    def _upload(self, source: Path, target: str, *, contents: bool = False) -> None:
        assert self.backend is not None
        result = self.backend.upload(
            source, target, contents=contents, timeout=self._remaining()
        )
        if result.returncode:
            raise RuntimeError(f"Codex sandbox upload failed: {result.stderr}")

    def start(self) -> str:
        config, task, bundle = (
            self.harness.config,
            self.request.task,
            self.request.bundle,
        )
        box = self.sandbox_run.create(
            self.name, self.request.timeout_seconds + 900, self._remaining(60)
        )
        backend = SandboxWorkspace(box, name=self.name, sandbox_run=self.sandbox_run)
        self.backend = backend
        if box.version != self.sandbox_run.target.version:
            raise RuntimeError("sandbox environment version changed since preflight")
        self.environment = self.harness._environment(self.request)
        self.environment.update(
            CODEX_HOME=CODEX_HOME_CONTAINER_PATH, CODEX_CI="1", DISABLE_AUTOUPDATER="1"
        )
        # The native client and providers' local routes can reach loopback
        # directly even when the collector passes through proxy variables.
        for name in ("NO_PROXY", "no_proxy"):
            self.environment[name] = ",".join(
                filter(None, (self.environment.get(name), "localhost,127.0.0.1"))
            )
        self.api_base = config.api_base
        if self.api_base:
            self.api_base, self.environment["OPENAI_API_KEY"] = backend.route_http(
                self.api_base, self.environment["OPENAI_API_KEY"], self._remaining()
            )
            self.environment["OPENAI_BASE_URL"] = self.api_base

        if bundle is not None:
            self._checked(
                ["mkdir", "-p", INPUTS_CONTAINER_PATH, CONTEXT_CONTAINER_PATH],
                "Codex task directories setup",
            )
            self._upload(bundle.inputs_root, INPUTS_CONTAINER_PATH, contents=True)
            self._upload(bundle.context_root, CONTEXT_CONTAINER_PATH, contents=True)
        elif task.workspace is not None:
            self._checked(
                ["mkdir", "-p", WORKSPACE_INPUT_CONTAINER_PATH], "Codex input setup"
            )
            self._upload(task.workspace, WORKSPACE_INPUT_CONTAINER_PATH, contents=True)
        self._checked(
            ["/bin/bash", "-c", self.harness._workspace_setup_script(self.request)],
            "Codex workspace setup",
        )
        if bundle is not None:
            self._checked(
                ["/bin/bash", "-c", self.harness._context_setup_script()],
                "Codex context injection",
            )
        for command in task.setup_commands:
            self._checked(
                ["/bin/bash", "-lc", command],
                f"task setup command {command!r}",
                cwd=config.workspace_container_path,
            )
        if config.config_path is not None:
            self._upload(config.config_path, f"{CODEX_HOME_CONTAINER_PATH}/config.toml")
        version = self._checked(["codex", "--version"], "Codex version check")
        if (
            self.api_base
            and config.wire_trace_mode != "off"
            and not config.supports_websockets
        ):
            self.api_base = self._start_wire(self.api_base)
        return version

    def _start_wire(self, api_base: str) -> str:
        assert self.backend is not None
        config = self.harness.config
        self._checked(["mkdir", "-p", WIRE_DIR], "Codex wire recorder setup")
        with tempfile.TemporaryDirectory() as temporary:
            settings = Path(temporary) / "config.json"
            atomic_write_json(
                settings,
                {
                    "api_base": api_base,
                    "calls": config.capture_calls,
                    "token_ids": config.token_ids,
                    "codex": {
                        "mode": "full"
                        if config.wire_trace_mode == "full" or config.capture_calls
                        else "tools",
                        "encrypted_content_retries": CODEX_ENCRYPTED_CONTENT_RETRIES,
                        "responses_image_detail": config.responses_image_detail,
                        "responses_tool_images_as_user": config.responses_tool_images_as_user,
                        "chat_completions": config.chat_completions,
                    },
                },
            )
            self._upload(settings, f"{WIRE_DIR}/config.json")
        log_path = (
            self.output_dir
            / "rollout"
            / f"wire-recorder.attempt-{self.harness._capture_attempt}.log"
        )
        log_path.unlink(missing_ok=True)
        self.proxy = self.backend.spawn(
            ["python3", "-m", "roller.sandbox_wire", WIRE_DIR],
            env=self.environment,
            log_path=log_path,
        )
        deadline = time.monotonic() + self._remaining(30)
        while time.monotonic() < deadline:
            ready = self.backend.run(
                ["cat", f"{WIRE_DIR}/ready.json"], env={}, timeout=self._remaining(5)
            )
            if ready.returncode == 0:
                return json.loads(ready.stdout)["url"]
            time.sleep(0.1)
        raise RuntimeError("Codex sandbox wire recorder did not become ready")

    def run_turn(
        self, argv: list[str], *, timeout: float, log_path: Path, append: bool
    ) -> int:
        assert self.backend is not None
        deadline = time.monotonic() + timeout
        process = self.backend.spawn(
            argv,
            cwd=self.harness.config.workspace_container_path,
            env=self.environment,
            log_path=log_path,
            append=append,
        )
        try:
            return process.wait(timeout=max(0, deadline - time.monotonic()))
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            try:
                process.kill()
            except Exception:
                logger.warning("Codex sandbox process stop failed", exc_info=True)
            raise TimeoutError("Codex sandbox turn timed out") from exc
        finally:
            process.close_log()

    def collect_wire(self, capture: CaptureRuntime | None) -> None:
        if self.proxy is None or self.backend is None:
            return
        backend = self.backend
        try:
            backend.run(
                ["touch", f"{WIRE_DIR}/stop"], env={}, timeout=15
            ).check_returncode()
            if self.proxy.wait(timeout=30):
                raise RuntimeError("Codex sandbox wire recorder exited with an error")
            if capture is not None:
                backend.download(
                    f"{WIRE_DIR}/capture",
                    capture.recorder.directory,
                    contents=True,
                    timeout=RECOVERY_TIMEOUT,
                ).check_returncode()
                finished = backend.run(
                    ["cat", f"{WIRE_DIR}/finished.json"], env={}, timeout=15
                )
                finished.check_returncode()
                capture.recorder.error = json.loads(finished.stdout)["error"]
            for name in (
                BLOBS_DIR,
                "wire_trace.jsonl",
                "tools_capture.jsonl",
                TOKEN_IDS_FILE,
            ):
                source = f"{WIRE_DIR}/{name}"
                if (
                    backend.run(["test", "-e", source], env={}, timeout=15).returncode
                    == 0
                ):
                    backend.download(
                        source,
                        self.output_dir / name,
                        contents=name == BLOBS_DIR,
                        timeout=RECOVERY_TIMEOUT,
                    ).check_returncode()
            wire = self.output_dir / "wire_trace.jsonl"
            if wire.exists():
                redact_jsonl_file(wire)
        finally:
            self.proxy.close_log()
