from __future__ import annotations

import inspect
import json
import logging
import shlex
import shutil
import subprocess
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import roller.responses_bridge as responses_bridge
from roller.artifacts import ArtifactCollectionResult
from roller.capture_runtime import CaptureRuntime
from roller.codex_capture import retain_root_tools
from roller.docker_runtime import DockerRuntime, remove_container
from roller.execution import WorkspaceBackend
from roller.harness_registry import convert_native_trace
from roller.harnesses.base import InteractiveHarness, InteractiveSession, TurnResult
from roller.harnesses.codex_config import (
    CODEX_ENCRYPTED_CONTENT_RETRIES,
    CODEX_HOME_CONTAINER_PATH,
    CODEX_PROVIDER_ID,
    CodexConfig,
    codex_effort,
    redact_api_base,
)
from roller.harnesses.codex_sandbox import CodexSandbox
from roller.harnesses.container import (
    CONTEXT_CONTAINER_PATH,
    INPUTS_CONTAINER_PATH,
    OUTPUTS_CONTAINER_PATH,
    ContainerCommands,
    build_provenance,
    docker_run_args,
    host_api_key,
    host_environment,
    output_collection_metadata,
)
from roller.models import HarnessResult, RunRequest
from roller.native_images import attached_images
from roller.redaction import redact_jsonl_file
from roller.storage import safe_component
from roller.thinking import resolve_thinking
from roller.token_ids import TOKEN_IDS_FILE
from roller.usage import ZERO_USAGE, extract_codex_usage
from roller.wire_trace import WireTraceProxy

logger = logging.getLogger(__name__)


def _is_non_root_source(source: object) -> bool:
    if isinstance(source, dict):
        return any(key.lower() in {"subagent", "internal"} for key in source)
    if not isinstance(source, str):
        return False
    name = source.lower()
    return name.startswith("subagent_") or name in {
        "subagent",
        "internal",
        "guardian_review",
        "memory_consolidation",
    }


def _root_session_meta(path: Path) -> dict | None:
    # Decode each line independently so a partial write cannot hide earlier metadata.
    with path.open("rb") as stream:
        for line in stream:
            try:
                record = json.loads(line.decode("utf-8-sig"))
            except (TypeError, ValueError, RecursionError):
                # ValueError covers both UnicodeDecodeError and JSONDecodeError.
                continue
            if not isinstance(record, dict) or record.get("type") != "session_meta":
                continue
            meta = record.get("payload")
            if not isinstance(meta, dict):
                continue
            if (
                meta.get("parent_thread_id")
                or _is_non_root_source(meta.get("thread_source"))
                or _is_non_root_source(meta.get("source"))
            ):
                return None
            return meta
    return None


# The workspace need not have Roller installed. Send the same reader used after copy.
_FIND_ROOT_ROLLOUT = f"""
from __future__ import annotations
import json
import stat
import sys
from pathlib import Path

{inspect.getsource(_is_non_root_source)}
{inspect.getsource(_root_session_meta)}

latest = ""
mtime = None
for path in Path(sys.argv[1]).rglob("*.jsonl"):
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            continue
        if mtime is not None and info.st_mtime_ns <= mtime:
            continue
        if _root_session_meta(path) is not None:
            latest, mtime = path, info.st_mtime_ns
    except OSError:
        continue
print(latest)
"""


class CodexHarness(ContainerCommands, InteractiveHarness):
    """Run Codex CLI in an isolated workspace and retain its native session JSONL."""

    name = "codex"

    def __init__(
        self,
        config: CodexConfig,
        worker_slot: int,
        runtime: DockerRuntime | None = None,
    ) -> None:
        self.config = config
        self.worker_slot = worker_slot
        self.runtime = runtime or DockerRuntime(config.docker_binary)
        self._wire_proxy: WireTraceProxy | None = None
        self.capture = None
        self._capture_attempt = 0
        self._root_thread_id: str | None = None

    def create_session(
        self,
        request: RunRequest,
        output_dir: Path,
        attempt: int,
        *,
        collect_outputs: bool = True,
    ) -> InteractiveSession:
        return CodexSession(
            self, request, output_dir, attempt, collect_outputs=collect_outputs
        )

    def _prepare_capture(self, output_dir: Path, attempt: int) -> None:
        self._root_thread_id = None
        self.capture = (
            CaptureRuntime(output_dir, attempt, "codex", self.config.capture_debug)
            if self.config.capture_calls
            else None
        )
        self._capture_attempt = attempt
        self._wire_proxy = None
        tools_path = output_dir / "tools_capture.jsonl"
        tools_path.unlink(missing_ok=True)
        token_ids_path = output_dir / TOKEN_IDS_FILE
        token_ids_path.unlink(missing_ok=True)

    def _start_wire_proxy(self, output_dir: Path, attempt: int = 1) -> None:
        self._prepare_capture(output_dir, attempt)
        if (
            self.config.wire_trace_mode == "off"
            or not self.config.api_base
            or self.config.supports_websockets
        ):
            return
        log_path = output_dir / "wire_trace.jsonl"
        log_path.unlink(missing_ok=True)
        self._wire_proxy = WireTraceProxy(
            self.config.api_base,
            log_path,
            mode="full"
            if self.config.wire_trace_mode == "full" or self.config.capture_calls
            else "tools",
            capture_recorder=self.capture.recorder if self.capture else None,
            capture_identity_header="thread-id" if self.capture else None,
            responses_tools_path=output_dir / "tools_capture.jsonl",
            encrypted_content_retries=CODEX_ENCRYPTED_CONTENT_RETRIES,
            responses_image_detail=self.config.responses_image_detail,
            responses_tool_images_as_user=self.config.responses_tool_images_as_user,
            chat_bridge=responses_bridge if self.config.chat_completions else None,
            token_ids_path=output_dir / TOKEN_IDS_FILE
            if self.config.token_ids
            else None,
        )
        self._wire_proxy.start()

    def _stop_wire_proxy(self) -> None:
        if self._wire_proxy is None:
            return
        proxy = self._wire_proxy
        try:
            proxy.stop()
            if proxy.recording_error and proxy.responses_tools_path is not None:
                proxy.write_tools(
                    {"kind": "codex_tools_error", "error": proxy.recording_error}
                )
            elif proxy.responses_tools_path is not None:
                proxy.write_tools(
                    {
                        "kind": "codex_tools_complete",
                        "request_count": proxy.responses_request_count,
                    }
                )
            if proxy.log_path.is_file():
                redact_jsonl_file(proxy.log_path)
        finally:
            self._wire_proxy = None

    def _environment(self, request: RunRequest) -> dict[str, str]:
        environment = host_environment(request.task, self.config.pass_env)
        environment["OPENAI_API_KEY"] = host_api_key("Codex", self.config.api_key_env)
        if self.config.api_base:
            environment["OPENAI_BASE_URL"] = self.config.api_base
        return environment

    def _start_container(
        self, container: str, request: RunRequest, image: str | None = None
    ) -> dict[str, str]:
        environment = self._environment(request)
        args = docker_run_args(
            self.name,
            container,
            self.config,
            environment,
            request,
            extra_env={"CODEX_HOME": CODEX_HOME_CONTAINER_PATH},
        )
        args.extend(
            [image or self.config.docker_image, "/bin/bash", "-c", "tail -f /dev/null"]
        )
        self._checked(args, "Codex container startup", timeout=60)
        return environment

    def _workspace_setup_script(self, request: RunRequest) -> str:
        workspace = self.config.workspace_container_path
        output_root = f"{workspace}/{request.task.output_dir}"
        if request.bundle is not None:
            if request.bundle.legacy_workspace or request.task.input_mode == "copy":
                setup = (
                    f"mkdir -p {shlex.quote(workspace)} && "
                    f"cp -a {INPUTS_CONTAINER_PATH}/. {shlex.quote(workspace)}/ && "
                    f"chmod -R u+w {shlex.quote(workspace)} && "
                    f"rm -rf {shlex.quote(workspace)}/context && "
                    f"ln -s {CONTEXT_CONTAINER_PATH} {shlex.quote(workspace)}/context"
                )
            else:
                setup = f"mkdir -p {shlex.quote(workspace)}"
        elif request.task.workspace is not None:
            setup = (
                f"mkdir -p {shlex.quote(workspace)} && "
                f"cp -a /roller-input/. {shlex.quote(workspace)}/ && "
                f"chmod -R u+w {shlex.quote(workspace)}"
            )
        else:
            setup = f"mkdir -p {shlex.quote(workspace)}"
        return (
            f"{setup} && rm -rf {shlex.quote(output_root)} && "
            f"mkdir -p {shlex.quote(output_root)} {CODEX_HOME_CONTAINER_PATH} && "
            f"mkdir -p /roller/task && rm -rf {OUTPUTS_CONTAINER_PATH} && "
            f"ln -s {shlex.quote(output_root)} {OUTPUTS_CONTAINER_PATH}"
        )

    def _prepare_workspace(self, container: str, request: RunRequest) -> None:
        self._checked(
            self.runtime.exec_args(
                container, ["/bin/bash", "-c", self._workspace_setup_script(request)]
            ),
            "Codex workspace setup",
        )

    def _context_setup_script(self) -> str:
        workspace = shlex.quote(self.config.workspace_container_path)
        return (
            f"cp -a {CONTEXT_CONTAINER_PATH}/. {workspace}/ && "
            "if [ -d /roller/task/context/skills ]; then "
            'mkdir -p "$HOME/.agents/skills" && '
            'cp -a /roller/task/context/skills/. "$HOME/.agents/skills/"; fi'
        )

    def _prepare_context_and_setup(self, container: str, request: RunRequest) -> None:
        if request.bundle is not None:
            self._checked(
                self.runtime.exec_args(
                    container, ["/bin/bash", "-c", self._context_setup_script()]
                ),
                "Codex context injection",
            )
        for command in request.task.setup_commands:
            self._checked(
                self.runtime.exec_args(
                    container,
                    ["/bin/bash", "-lc", command],
                    workdir=self.config.workspace_container_path,
                ),
                f"task setup command {command!r}",
            )

    def _prepare_config(self, container: str) -> None:
        self._checked(
            self.runtime.exec_args(
                container, ["mkdir", "-p", CODEX_HOME_CONTAINER_PATH]
            ),
            "Codex home setup",
        )
        if self.config.config_path is None:
            return
        self._checked(
            self.runtime.copy_in_args(
                self.config.config_path,
                container,
                f"{CODEX_HOME_CONTAINER_PATH}/config.toml",
            ),
            "Codex config copy",
        )

    def _effective_effort(self, request: RunRequest) -> str | None:
        effort = resolve_thinking(request.task.thinking, self.config.reasoning_effort)
        return codex_effort(effort)

    def _codex_command(
        self,
        container: str,
        request: RunRequest,
        prompt: str,
        *,
        resume: bool,
    ) -> list[str]:
        api_base = (
            self._wire_proxy.proxy_base_url
            if self._wire_proxy is not None
            else self.config.api_base
        )
        return self.runtime.exec_args(
            container,
            self._codex_argv(request, prompt, resume=resume, api_base=api_base),
            env={"CODEX_HOME": CODEX_HOME_CONTAINER_PATH},
            workdir=self.config.workspace_container_path,
        )

    def _codex_argv(
        self, request: RunRequest, prompt: str, *, resume: bool, api_base: str | None
    ) -> list[str]:
        command = ["codex", "exec"]
        if resume:
            if self.config.capture_calls and not self._root_thread_id:
                raise RuntimeError(
                    "Cannot resume Codex capture without a confirmed root thread"
                )
            command.extend(
                ["resume", self._root_thread_id]
                if self._root_thread_id
                else ["resume", "--last"]
            )
        command.extend(
            [
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "--model",
                request.model,
                "--json",
                "--enable",
                "unified_exec",
            ]
        )
        if self.config.capture_calls:
            command.extend(["--enable", "multi_agent"])
        effort = self._effective_effort(request)
        if effort:
            command.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
        if self.config.reasoning_summary:
            command.extend(
                [
                    "-c",
                    "model_reasoning_summary="
                    f"{json.dumps(self.config.reasoning_summary)}",
                ]
            )
        command.extend(["-c", f"web_search={json.dumps(self.config.web_search)}"])
        if api_base:
            command.extend(
                [
                    "-c",
                    f'model_provider="{CODEX_PROVIDER_ID}"',
                    "-c",
                    f'model_providers.{CODEX_PROVIDER_ID}.name="Roller API"',
                    "-c",
                    f"model_providers.{CODEX_PROVIDER_ID}.base_url="
                    f"{json.dumps(api_base)}",
                    "-c",
                    f'model_providers.{CODEX_PROVIDER_ID}.env_key="OPENAI_API_KEY"',
                    "-c",
                    f'model_providers.{CODEX_PROVIDER_ID}.wire_api="responses"',
                    "-c",
                    f"model_providers.{CODEX_PROVIDER_ID}.supports_websockets="
                    f"{str(self.config.supports_websockets).lower()}",
                    "-c",
                    "disable_response_storage=true",
                ]
            )
        for key, value in self.config.config_set:
            command.extend(["-c", f"{key}={value}"])
        for image in attached_images(
            request, self.config.workspace_container_path, first_message=not resume
        ):
            command.extend(["--image", image["path"]])
        command.extend(["--", prompt])
        return command

    def _run_turn(
        self,
        container: str,
        request: RunRequest,
        prompt: str,
        *,
        resume: bool,
        timeout_seconds: float,
        log_path: Path,
    ) -> int:
        process = self.runtime.popen(
            self._codex_command(container, request, prompt, resume=resume),
            log_path,
            append=resume,
        )
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            self.runtime.exec(container, ["pkill", "-f", "codex exec"])
            raise TimeoutError("Codex turn timed out") from exc
        finally:
            self.runtime.close_log(process)
        return self._check_turn(container, log_path, return_code)

    def _check_turn(
        self,
        container: str,
        log_path: Path,
        return_code: int,
        backend: WorkspaceBackend | None = None,
    ) -> int:
        if return_code != 0:
            detail = ""
            try:
                detail = log_path.read_text(encoding="utf-8", errors="replace").strip()[
                    -2000:
                ]
            except OSError:
                pass
            raise RuntimeError(
                f"Codex exec exited with code {return_code}"
                + (f": {detail}" if detail else "")
            )
        if self.capture is not None:
            self._collect_trace(
                container, self.capture.output_dir, self._capture_attempt, backend
            )
        return return_code

    def _collect_trace(
        self,
        container: str,
        output_dir: Path,
        attempt: int,
        backend: WorkspaceBackend | None = None,
    ) -> Path | None:
        rollout_dir = output_dir / "rollout"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        destination = rollout_dir / f"trace.attempt-{attempt}.jsonl"
        destination.unlink(missing_ok=True)
        argv = [
            "python3",
            "-c",
            _FIND_ROOT_ROLLOUT,
            f"{CODEX_HOME_CONTAINER_PATH}/sessions",
        ]
        found = (
            backend.run(argv, env={}, timeout=30)
            if backend is not None
            else self.runtime.exec(container, argv)
        )
        source = found.stdout.strip() if found.returncode == 0 else ""
        if not source:
            return None
        copied = (
            backend.download(source, destination, timeout=120)
            if backend is not None
            else self.runtime.copy_out(container, source, destination)
        )
        if copied.returncode != 0 or not destination.is_file():
            return None
        meta = _root_session_meta(destination)
        if meta is None:
            return None
        trace_path = rollout_dir / "trace.jsonl"
        shutil.copyfile(destination, trace_path)
        if self.config.capture_calls and isinstance(meta.get("id"), str):
            self._root_thread_id = meta["id"]
        return trace_path

    def run(self, request: RunRequest, output_dir: Path, attempt: int) -> HarnessResult:
        session = CodexSession(self, request, output_dir, attempt)
        status, error = "error", None
        try:
            session.start()
            for index, prompt in enumerate(request.task.prompts):
                remaining = request.timeout_seconds - (
                    time.monotonic() - session.started_monotonic
                )
                if remaining <= 0:
                    raise TimeoutError("Codex task timed out")
                session.return_codes.append(
                    session._run_turn(
                        prompt,
                        resume=index > 0,
                        timeout_seconds=remaining,
                    )
                )
            status = "ok"
        except (TimeoutError, subprocess.TimeoutExpired):
            status = "timeout"
            error = f"task exceeded {request.timeout_seconds}s"
        except Exception as exc:
            status = "error"
            error = str(exc)
        return session.finish(status, error, user_messages=request.task.prompts)


class CodexSession(InteractiveSession):
    """Persistent Codex CLI session used by the conversation manager.

    Codex's ``resume --last`` keeps the native session alive in one container;
    this adapter exposes one turn at a time while retaining the same trace and
    output semantics as :meth:`CodexHarness.run`.
    """

    def __init__(
        self,
        harness: CodexHarness,
        request: RunRequest,
        output_dir: Path,
        attempt: int,
        *,
        collect_outputs: bool = True,
    ) -> None:
        self.harness = harness
        self.request = request
        self.output_dir = output_dir
        self.attempt = attempt
        self.collect_outputs = collect_outputs
        self.started = False
        self.container_started = False
        self.container = (
            f"roller-codex-{request.index}-{safe_component(request.display_model, 20)}-"
            f"{uuid.uuid4().hex[:8]}"
        ).lower()
        self.messages: list[str] = []
        self.return_codes: list[int] = []
        self._pending_message = ""
        self.environment: dict[str, str] = {}
        sandbox_run = harness.config.sandbox_run
        self.sandbox = (
            CodexSandbox(harness, request, output_dir, self.container, sandbox_run)
            if sandbox_run is not None
            else None
        )
        self.codex_version = ""
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.started_monotonic = time.monotonic()
        self.image_digest = harness._image_digest() if self.sandbox is None else None
        suffix = "log" if self.sandbox is not None else "jsonl"
        self.log_path = output_dir / "rollout" / f"codex.attempt-{attempt}.{suffix}"
        self._finished: HarnessResult | None = None

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Codex session has already started")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        for relative in (
            "rollout/trace.jsonl",
            f"rollout/trace.attempt-{self.attempt}.jsonl",
            "wire_trace.jsonl",
        ):
            (self.output_dir / relative).unlink(missing_ok=True)
        # On failure ``finish`` is still responsible for stopping the proxy/container.
        self.harness.deadline = self.started_monotonic + self.request.timeout_seconds
        if self.sandbox is not None:
            self.log_path.unlink(missing_ok=True)
            self.harness._prepare_capture(self.output_dir, self.attempt)
            try:
                self.codex_version = self.sandbox.start()
            finally:
                self.container_started = self.sandbox.backend is not None
                self.environment = self.sandbox.environment
        else:
            self.harness._start_wire_proxy(self.output_dir, self.attempt)
            # Mark before run: a timed-out Docker client may already have created it.
            self.container_started = True
            self.environment = self.harness._start_container(
                self.container, self.request, self.image_digest
            )
            self.harness._prepare_workspace(self.container, self.request)
            self.harness._prepare_context_and_setup(self.container, self.request)
            self.harness._prepare_config(self.container)
            self.codex_version = self.harness._checked(
                self.harness.runtime.exec_args(self.container, ["codex", "--version"]),
                "Codex version check",
            ).stdout.strip()
        self.started = True

    def _run_turn(self, prompt: str, *, resume: bool, timeout_seconds: float) -> int:
        if self.sandbox is None:
            return self.harness._run_turn(
                self.container,
                self.request,
                prompt,
                resume=resume,
                timeout_seconds=timeout_seconds,
                log_path=self.log_path,
            )
        argv = self.harness._codex_argv(
            self.request, prompt, resume=resume, api_base=self.sandbox.api_base
        )
        code = self.sandbox.run_turn(
            argv, timeout=timeout_seconds, log_path=self.log_path, append=resume
        )
        return self.harness._check_turn(
            self.container, self.log_path, code, self.sandbox.backend
        )

    def _collect_trace(self) -> Path | None:
        return self.harness._collect_trace(
            self.container,
            self.output_dir,
            self.attempt,
            self.sandbox.backend if self.sandbox is not None else None,
        )

    def _latest_reply(self) -> str:
        trace = self._collect_trace()
        if trace is None:
            raise RuntimeError("Codex turn produced no native session trace")
        destination = (
            self.output_dir / "rollout" / f".turn-{len(self.messages) + 1}.ACTF.json"
        )
        trajectory = convert_native_trace(
            "codex",
            trace,
            destination,
            user_messages=[*self.messages, self._pending_message],
            keep_thinking=self.harness.config.keep_thinking,
            tools_trace=self.output_dir / "tools_capture.jsonl",
        )
        steps = trajectory.get("steps")
        if not isinstance(steps, list):
            raise RuntimeError("Codex turn produced an invalid ACTF trajectory")
        for step in reversed(steps):
            if not isinstance(step, Mapping):
                continue
            assistant = step.get("assistant_content")
            if not isinstance(assistant, Mapping):
                continue
            content = assistant.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
        raise RuntimeError("Codex turn produced no visible assistant reply")

    def send(self, message: str, timeout_seconds: float) -> TurnResult:
        if not self.started or not self.container_started:
            raise RuntimeError("Codex session has not started")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Codex session messages must be non-empty strings")
        prompt = message.strip()
        turn_started = time.monotonic()
        self._pending_message = prompt
        self.return_codes.append(
            self._run_turn(
                prompt,
                resume=bool(self.messages),
                timeout_seconds=timeout_seconds,
            )
        )
        reply = self._latest_reply()
        self.messages.append(prompt)
        return TurnResult(reply, time.monotonic() - turn_started, self.return_codes[-1])

    def finish(
        self,
        status: str,
        error: str | None = None,
        *,
        user_messages: Sequence[str] | None = None,
    ) -> HarnessResult:
        """Collect traces and outputs, release the container and build the result.

        ``user_messages`` defaults to the messages delivered through :meth:`send`;
        :meth:`CodexHarness.run` passes the task prompts it ran directly.
        """

        if self._finished is not None:
            return self._finished
        backend = self.sandbox.backend if self.sandbox is not None else None
        try:
            return self._finish(status, error, user_messages=user_messages)
        finally:
            if backend is not None:
                try:
                    backend.close()
                finally:
                    self.container_started = False

    def _finish(
        self, status: str, error: str | None, *, user_messages: Sequence[str] | None
    ) -> HarnessResult:
        harness, config = self.harness, self.harness.config
        task_id = self.request.task.id
        messages = list(self.messages if user_messages is None else user_messages)
        trace_path: Path | None = None
        trajectory_path: Path | None = None
        artifact_result: ArtifactCollectionResult | None = None
        output_copy_error: str | None = None
        backend = self.sandbox.backend if self.sandbox is not None else None
        try:
            if self.sandbox is None:
                harness._stop_wire_proxy()
            else:
                self.sandbox.collect_wire(harness.capture)
        except Exception as exc:
            logger.warning("[%s] Codex wire proxy shutdown failed: %s", task_id, exc)
            if self.sandbox is not None:
                if harness.capture is not None:
                    harness.capture.errors.append("Codex sandbox wire recovery failed")
                if status == "ok":
                    status, error = "error", "Codex sandbox wire recovery failed"
        if self.container_started:
            try:
                trace_path = self._collect_trace()
            except Exception as exc:
                logger.warning("[%s] Codex trace collection failed: %s", task_id, exc)
            if self.collect_outputs:
                try:
                    if backend is None:
                        artifact_result, output_copy_error = harness._collect_outputs(
                            self.container, self.request, self.output_dir
                        )
                    else:
                        source = f"{config.workspace_container_path}/{self.request.task.output_dir}"
                        artifact_result, output_copy_error = backend.collect_outputs(
                            source, self.output_dir, timeout=120
                        )
                except Exception as exc:
                    output_copy_error = str(exc)
                    logger.warning(
                        "[%s] Codex output collection failed: %s", task_id, exc
                    )
        if harness.capture is not None and trace_path is not None:
            retain_root_tools(harness.capture, trace_path)
        if trace_path is not None:
            try:
                trajectory_path = self.output_dir / "rollout" / "trace_ACTF.json"
                trajectory = convert_native_trace(
                    "codex",
                    trace_path,
                    trajectory_path,
                    user_messages=messages,
                    keep_thinking=config.keep_thinking,
                    tools_trace=self.output_dir / "tools_capture.jsonl",
                )
                if not trajectory.get("steps"):
                    raise ValueError("Codex native trace produced no assistant steps")
            except Exception as exc:
                trajectory_path = None
                if status == "ok":
                    status, error = (
                        "error",
                        f"Codex trajectory conversion failed: {exc}",
                    )
        if status == "ok" and trace_path is None:
            status, error = (
                "error",
                "Codex finished but no native session trace was found",
            )
        if status == "ok" and output_copy_error is not None:
            status, error = "error", f"output collection failed: {output_copy_error}"
        if (
            status == "ok"
            and artifact_result is not None
            and not artifact_result.passed
        ):
            status, error = "error", "unsafe output files were rejected"
        capture_metadata = {}
        if harness.capture is not None:
            if backend is not None:
                copied = backend.download(
                    f"{CODEX_HOME_CONTAINER_PATH}/sessions",
                    harness.capture.recorder.directory / "native" / "sessions",
                    contents=True,
                    timeout=120,
                )
                if copied.returncode:
                    harness.capture.errors.append(
                        "native evidence collection failed: sessions"
                    )
            elif self.sandbox is None:
                harness.capture.copy_native(
                    harness.runtime,
                    self.container,
                    CODEX_HOME_CONTAINER_PATH + "/sessions/.",
                    "sessions",
                )
            capture_metadata = harness.capture.finish(status)
        retained_container: str | None = None
        if self.container_started and self.sandbox is None:
            if config.keep_container_on_error and status != "ok":
                retained_container = self.container
            else:
                removed = remove_container(harness.runtime, self.container)
                if removed.returncode != 0:
                    logger.warning(
                        "[%s] failed to remove container %s", task_id, self.container
                    )
        elapsed = time.monotonic() - self.started_monotonic
        usage = (
            extract_codex_usage(trace_path)
            if trace_path is not None
            else dict(ZERO_USAGE)
        )
        usage["elapsed_seconds"] = round(elapsed, 3)
        provenance = build_provenance(
            self.request,
            harness=harness.name,
            codex_version=self.codex_version,
            docker_image=config.docker_image if self.sandbox is None else None,
            docker_image_digest=self.image_digest,
            api_base_urls=[redact_api_base(config.api_base)] if config.api_base else [],
            environment=self.environment,
            attempt=self.attempt,
            started_at=self.started_at,
            finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(self.sandbox.sandbox_run.target.provenance() if self.sandbox else {}),
        )
        try:
            reasoning_effort = resolve_thinking(
                self.request.task.thinking, config.reasoning_effort
            )
        except Exception:
            reasoning_effort = None
        self._finished = HarnessResult(
            status=status,
            elapsed_seconds=elapsed,
            error=error,
            usage=usage,
            trace_path=trace_path.relative_to(self.output_dir).as_posix()
            if trace_path
            else None,
            trajectory_path=trajectory_path.relative_to(self.output_dir).as_posix()
            if trajectory_path
            else None,
            metadata={
                **capture_metadata,
                "raw_trace_schema": "codex-session-jsonl",
                "codex_version": self.codex_version,
                "container": retained_container,
                "agent_return_codes": self.return_codes,
                "turns": len(messages),
                "reasoning_effort": reasoning_effort,
                "wire_trace": config.wire_trace_mode,
                "reasoning_summary": config.reasoning_summary,
                "keep_thinking": config.keep_thinking,
                "web_search": config.web_search,
                "supports_websockets": config.supports_websockets,
                **(
                    {"responses_tool_images_as_user": True}
                    if config.responses_tool_images_as_user
                    else {}
                ),
                **(
                    {"responses_image_detail": config.responses_image_detail}
                    if config.responses_image_detail
                    else {}
                ),
                **({"chat_completions": True} if config.chat_completions else {}),
                "output_collection": output_collection_metadata(
                    artifact_result, self.request, self.output_dir
                ),
                "output_copy_error": output_copy_error,
                "attempt": self.attempt,
                "provenance": provenance,
            },
        )
        return self._finished
