from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roller.harness_registry import (
    HarnessInputs,
    convert_native_trace,
    extract_native_usage,
)
from roller.harnesses.bridge import (
    BridgeHarness,
    BridgeSession,
    bridge_options,
    validate_bridge_config,
    validate_step_limits,
)
from roller.harnesses.container import PROXY_ENV_NAMES as COMMON_ENV_NAMES
from roller.sandbox import SandboxRun
from roller.thinking import normalize_thinking, resolve_thinking
from roller.thinking_capabilities import validate_thinking_requests

DEEPSEEK_VERSION = "0.2.2rc2"
DEFAULT_DEEPSEEK_IMAGE = "roller-deepseek:0.2.2rc2"
RUNNER_PATH = Path(__file__).resolve().parents[1] / "assets" / "deepseek" / "runner.py"
STATE = "/roller/deepseek-state"
RUNNER = "/roller/deepseek_runner.py"
PLUGIN = "/roller/deepseek_journal.mjs"
DEEPSEEK_TOOLS = ("bash", "read_image", "working_directory")
DEEPSEEK_PERMISSION_MODES = ("read-only", "workspace-write", "danger-full-access")


def deepseek_effort(value: str | None) -> str | None:
    value = normalize_thinking(value, field="DeepSeek reasoning effort")
    if value not in {None, "off", "low", "high", "max"}:
        raise ValueError(
            "DeepSeek reasoning effort must be off|low|high|max; provider support is required"
        )
    return value


@dataclass(frozen=True)
class DeepSeekConfig:
    docker_image: str = DEFAULT_DEEPSEEK_IMAGE
    container_user: str | None = "0"
    network: str | None = "host"
    workspace_container_path: str = "/roller/workspace"
    api_base: str | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"
    pass_env: tuple[str, ...] = COMMON_ENV_NAMES
    reasoning_effort: str | None = None
    profile: str = "sdk-minimal"
    permission_mode: str | None = None
    max_steps: int = 12
    context_length: int = 128000
    output_tokens: int = 8192
    input_modalities: tuple[str, ...] = ("text",)
    capture_calls: bool = False
    token_ids: bool = False
    capture_debug: str = "on-error"
    wire_trace_mode: str = "actf"
    keep_thinking: bool = True
    keep_container_on_error: bool = False
    docker_binary: str = "docker"
    preflight_image_digest: str | None = None
    remote_sandbox: bool = False
    sandbox_run: SandboxRun | None = None

    @property
    def native_permission_mode(self) -> str | None:
        """Permission mode exported to the SDK.

        Profiles other than ``sdk-minimal`` default to a file sandbox that has
        no backend inside the task container, so every shell command would be
        refused. The container is the sandbox; run them unconfined in it.
        """

        if self.permission_mode is not None or self.profile == "sdk-minimal":
            return self.permission_mode
        return "danger-full-access"

    @property
    def tools(self) -> list[str] | None:
        """The fixed tool list of ``sdk-minimal``; other profiles discover tools natively."""

        return list(DEEPSEEK_TOOLS) if self.profile == "sdk-minimal" else None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reasoning_effort", deepseek_effort(self.reasoning_effort)
        )
        validate_bridge_config(self, "DeepSeek")
        if not isinstance(self.profile, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.profile
        ):
            raise ValueError("DeepSeek profile must be a native profile name")
        if self.input_modalities not in (("text",), ("text", "image")):
            raise ValueError("DeepSeek input modalities must be text or text,image")
        if (
            self.permission_mode is not None
            and self.permission_mode not in DEEPSEEK_PERMISSION_MODES
        ):
            raise ValueError(
                "DeepSeek permission mode must be read-only|workspace-write|danger-full-access"
            )
        validate_step_limits(self, "DeepSeek")


class DeepSeekSession(BridgeSession):
    label = "DeepSeek"
    state_dir = STATE
    runner = RUNNER
    runner_source = RUNNER_PATH
    raw_trace_schema = "roller.deepseek-events/v1"
    api_key_name = "DEEPSEEK_API_KEY"
    messages_api = True
    default_api_base = "https://api.deepseek.com/anthropic"
    assets = (
        ("journal.mjs", PLUGIN, "journal plugin copy"),
        ("roller.patch.yml", STATE + "/roller.patch.yml", "profile patch copy"),
    )
    redact_trace = True
    _uses_remote_native_server = True

    def effort(self) -> str | None:
        return deepseek_effort(
            resolve_thinking(
                self.request.task.thinking, self.harness.config.reasoning_effort
            )
        )

    def harness_environment(self, api_base: str) -> dict[str, str]:
        config = self.harness.config
        return dict(
            DEEPSEEK_BASE_URL=api_base,
            HOME=self.home,
            DSH_HOME=self.home,
            DSH_RUNTIME_MODE="exe",
            ROLLER_DEEPSEEK_JOURNAL=STATE + "/trace.jsonl",
            **(
                {"DSH_PERMISSION_MODE": config.native_permission_mode}
                if config.native_permission_mode
                else {}
            ),
        )

    def turn_options(self, timeout: float) -> dict[str, Any]:
        # Context is present as explicit workspace files; the selected profile
        # owns tool discovery inside the isolated DSH_HOME.
        config = self.harness.config
        return {
            "turn": self.turns,
            "profile": config.profile,
            "max_steps": config.max_steps,
            "context_length": config.context_length,
            "output_tokens": config.output_tokens,
            "input_modalities": list(config.input_modalities),
            "tool_env_names": sorted(
                set((*config.pass_env, *self.request.task.env_names))
            ),
        }

    def convert_trace(self, trace: Path, destination: Path) -> dict[str, Any]:
        return convert_native_trace(
            "deepseek",
            trace,
            destination,
            keep_thinking=self.harness.config.keep_thinking,
        )

    def extract_usage(self, trace: Path) -> dict[str, int | float]:
        return extract_native_usage("deepseek", trace)

    def version_fields(self) -> dict[str, Any]:
        config = self.harness.config
        return {
            "deepseek_version": self.version,
            "profile": config.profile,
            **(
                {"permission_mode": config.native_permission_mode}
                if config.native_permission_mode
                else {}
            ),
            **(
                {"input_modalities": list(config.input_modalities)}
                if config.input_modalities != ("text",)
                else {}
            ),
        }

    def settings(self) -> dict[str, Any]:
        config = self.harness.config
        return {
            "max_steps": config.max_steps,
            "context_length": config.context_length,
            "output_tokens": config.output_tokens,
            "tools": config.tools,
        }


class DeepSeekHarness(BridgeHarness):
    """Run an official DeepSeek SDK profile in a task Docker container."""

    name = "deepseek"
    session_class = DeepSeekSession


def _deepseek_cli_options():
    from roller.option_specs import OptionSpec

    return (
        OptionSpec(
            "--deepseek-profile",
            yaml_key="profile",
            default="sdk-minimal",
            metavar="NAME",
            help="native DeepSeek SDK profile (default: sdk-minimal; sdk selects the full native tool set)",
        ),
        OptionSpec(
            "--deepseek-permission-mode",
            yaml_key="permission_mode",
            choices=DEEPSEEK_PERMISSION_MODES,
            help="native DeepSeek permission mode inside the task container (default: the profile's own)",
        ),
        OptionSpec(
            "--deepseek-max-steps",
            yaml_key="max_steps",
            type=int,
            default=12,
            help="maximum model steps per DeepSeek user turn (default: 12)",
        ),
        OptionSpec(
            "--deepseek-input-modalities",
            yaml_key="input_modalities",
            choices=("text", "text,image"),
            default="text",
            help="DeepSeek model input capabilities (default: text; text,image lets read_image send images to the model)",
        ),
        OptionSpec(
            "--deepseek-context-length",
            yaml_key="context_length",
            type=int,
            default=128000,
            help="DeepSeek model context window (default: 128000 tokens)",
        ),
        OptionSpec(
            "--deepseek-output-tokens",
            yaml_key="output_tokens",
            type=int,
            default=8192,
            help="DeepSeek maximum output tokens (default: 8192)",
        ),
    )


CLI_OPTIONS = _deepseek_cli_options()


def configure(args: argparse.Namespace, inputs: HarnessInputs) -> DeepSeekConfig:
    config = DeepSeekConfig(
        **bridge_options(args, inputs),
        remote_sandbox=inputs.remote,
        max_steps=args.deepseek_max_steps,
        context_length=args.deepseek_context_length,
        output_tokens=args.deepseek_output_tokens,
        profile=args.deepseek_profile,
        permission_mode=args.deepseek_permission_mode,
        input_modalities=tuple(args.deepseek_input_modalities.split(",")),
    )
    validate_thinking_requests(
        inputs.requests,
        cli_harness=inputs.cli_harness,
        harness="deepseek",
        api_base=config.api_base or DeepSeekSession.default_api_base,
        default_effort=config.reasoning_effort,
        effort_validator=deepseek_effort,
        capabilities=inputs.thinking_capabilities,
    )
    return config


def run_settings(
    args: argparse.Namespace, config: DeepSeekConfig, inputs: HarnessInputs
) -> dict[str, object]:
    return {
        **(
            inputs.sandbox_run.target.provenance()
            if inputs.sandbox_run is not None
            else {
                "docker_image": inputs.image,
                "container_user": args.container_user,
                "network": args.network,
            }
        ),
        "api_base": inputs.api_base or DeepSeekSession.default_api_base,
        "api_key_env": inputs.api_key_env,
        "reasoning_effort": args.thinking,
        "max_steps": args.deepseek_max_steps,
        "deepseek_version": DEEPSEEK_VERSION,
        "context_length": args.deepseek_context_length,
        "output_tokens": args.deepseek_output_tokens,
        "tools": config.tools,
        "api_mode": "anthropic_messages",
        **({"chat_completions": True} if config.token_ids else {}),
        "wire_trace": args.wire_trace,
        "keep_thinking": args.keep_thinking,
        "pass_env_names": list(config.pass_env),
        "profile": config.profile,
        "retry_count": 0,
        **(
            {"permission_mode": config.native_permission_mode}
            if config.native_permission_mode
            else {}
        ),
        **(
            {"input_modalities": list(config.input_modalities)}
            if config.input_modalities != ("text",)
            else {}
        ),
        **(
            {"capture_calls": True, "capture_debug": args.capture_debug}
            if config.capture_calls
            else {}
        ),
    }
