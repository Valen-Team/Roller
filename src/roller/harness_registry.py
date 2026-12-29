"""Dependency-free Harness capabilities shared by parsing and artifact checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from roller.option_specs import OptionSpec


@dataclass(frozen=True)
class HarnessCapabilities:
    label: str
    cache_trace: bool = False
    capture_reader: str = ""
    capture_reader_kwargs: tuple[tuple[str, str], ...] = ()
    trace_converter: str = ""
    usage_extractor: str = ""
    compaction_mode: str = "request"
    allows_raw_only_actf: bool = False
    # The CLI or SDK accepts ``files.attach_images`` on a user message.
    attach_images: bool = False
    # From the API base to the Chat Completions endpoint whose calls
    # ``--token-ids`` records.
    chat_completions: str = "/chat/completions"
    # ``module:attribute`` references, imported when first used so that this
    # module never imports a Harness adapter. ``harness`` is the class, built
    # as ``harness(config, worker_slot)``; ``configure(args, inputs)`` returns
    # its config and ``run_settings(args, config, inputs)`` the settings
    # recorded in info.json and the run lock.
    harness: str = ""
    configure: str = ""
    run_settings: str = ""
    default_image: str = ""
    cli_options: str = ""
    # The help group of ``cli_options`` and the override flags; ``label`` when empty.
    title: str = ""
    # ``--<api_flag>-api-base`` and ``--<api_flag>-api-key-env``; the Harness
    # name when empty. With ``api_key_env`` empty the Harness takes neither.
    api_flag: str = ""
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    # The ``model.api_protocol`` a bench run configuration may name.
    api_protocol: str = ""


@dataclass(frozen=True)
class HarnessInputs:
    """What ``configure`` and ``run_settings`` receive besides the parsed arguments."""

    image: str
    api_base: str | None
    api_key_env: str | None
    container_user: str | None
    remote: bool
    requests: Sequence[Any]
    cli_harness: str | None
    thinking_capabilities: Any
    # The remote sandbox run, for ``run_settings`` only.
    sandbox_run: Any = None


HARNESSES = {
    "openclaw": HarnessCapabilities(
        "OpenClaw",
        cache_trace=True,
        capture_reader="roller.openclaw_capture:read_openclaw_native",
        trace_converter="roller.actf.openclaw:convert_openclaw_trace",
        usage_extractor="roller.usage:extract_openclaw_usage",
        compaction_mode="openclaw",
        allows_raw_only_actf=True,
        attach_images=True,
        harness="roller.harnesses.openclaw:OpenClawHarness",
        configure="roller.harnesses.openclaw_config:configure",
        run_settings="roller.harnesses.openclaw_config:run_settings",
        default_image="roller.harnesses.openclaw_config:DEFAULT_OPENCLAW_IMAGE",
        cli_options="roller.harnesses.openclaw_config:CLI_OPTIONS",
        api_key_env="",
    ),
    "codex": HarnessCapabilities(
        "Codex",
        capture_reader="roller.codex_capture:read_codex_native",
        trace_converter="roller.actf.codex:convert_codex_trace",
        usage_extractor="roller.usage:extract_codex_usage",
        compaction_mode="codex",
        attach_images=True,
        harness="roller.harnesses.codex:CodexHarness",
        configure="roller.harnesses.codex_config:configure",
        run_settings="roller.harnesses.codex_config:run_settings",
        default_image="roller.harnesses.codex_config:DEFAULT_CODEX_IMAGE",
        cli_options="roller.harnesses.codex_config:CLI_OPTIONS",
        api_protocol="openai-responses",
    ),
    "claude-code": HarnessCapabilities(
        "Claude Code",
        capture_reader="roller.claude_capture:read_claude_native",
        trace_converter="roller.actf.claude_code:convert_claude_code_trace",
        usage_extractor="roller.usage:extract_claude_code_usage",
        compaction_mode="claude",
        attach_images=True,
        # Its API base has no version segment.
        chat_completions="/v1/chat/completions",
        harness="roller.harnesses.claude_code:ClaudeCodeHarness",
        configure="roller.harnesses.claude_code_config:configure",
        run_settings="roller.harnesses.claude_code_config:run_settings",
        default_image="roller.harnesses.claude_code_config:DEFAULT_CLAUDE_CODE_IMAGE",
        cli_options="roller.harnesses.claude_code_config:CLI_OPTIONS",
        api_flag="claude",
        base_url_env="ANTHROPIC_BASE_URL",
        api_key_env="ANTHROPIC_API_KEY",
        api_protocol="anthropic-messages",
    ),
    "hermes": HarnessCapabilities(
        "Hermes",
        capture_reader="roller.bridge_capture:read_bridge_native",
        capture_reader_kwargs=(("harness", "hermes"),),
        trace_converter="roller.actf.hermes:convert_hermes_trace",
        usage_extractor="roller.actf.hermes:extract_hermes_usage",
        harness="roller.harnesses.hermes:HermesHarness",
        configure="roller.harnesses.hermes:configure",
        run_settings="roller.harnesses.hermes:run_settings",
        default_image="roller.harnesses.hermes:DEFAULT_HERMES_IMAGE",
        cli_options="roller.harnesses.hermes:CLI_OPTIONS",
        api_protocol="openai-completions",
    ),
    "opencode": HarnessCapabilities(
        "OpenCode",
        capture_reader="roller.opencode_capture:read_opencode_native",
        trace_converter="roller.actf.opencode:convert_opencode_trace",
        usage_extractor="roller.actf.opencode:extract_opencode_usage",
        compaction_mode="opencode",
        allows_raw_only_actf=True,
        attach_images=True,
        harness="roller.harnesses.opencode:OpenCodeHarness",
        configure="roller.harnesses.opencode:configure",
        run_settings="roller.harnesses.opencode:run_settings",
        default_image="roller.harnesses.opencode:DEFAULT_OPENCODE_IMAGE",
        cli_options="roller.harnesses.opencode:CLI_OPTIONS",
        api_protocol="openai-completions",
    ),
    "deepseek": HarnessCapabilities(
        "DeepSeek Harness",
        capture_reader="roller.bridge_capture:read_bridge_native",
        capture_reader_kwargs=(("harness", "deepseek"),),
        trace_converter="roller.actf.deepseek:convert_deepseek_trace",
        usage_extractor="roller.actf.deepseek:extract_deepseek_usage",
        harness="roller.harnesses.deepseek:DeepSeekHarness",
        configure="roller.harnesses.deepseek:configure",
        run_settings="roller.harnesses.deepseek:run_settings",
        default_image="roller.harnesses.deepseek:DEFAULT_DEEPSEEK_IMAGE",
        cli_options="roller.harnesses.deepseek:CLI_OPTIONS",
        title="DeepSeek",
        base_url_env="DEEPSEEK_BASE_URL",
        api_key_env="DEEPSEEK_API_KEY",
        api_protocol="anthropic-messages",
    ),
    "pi": HarnessCapabilities(
        "Pi Agent",
        capture_reader="roller.bridge_capture:read_bridge_native",
        capture_reader_kwargs=(("harness", "pi"),),
        trace_converter="roller.actf.pi:convert_pi_trace",
        usage_extractor="roller.actf.pi:extract_pi_usage",
        compaction_mode="pi",
        attach_images=True,
        harness="roller.harnesses.pi:PiHarness",
        configure="roller.harnesses.pi:configure",
        run_settings="roller.harnesses.pi:run_settings",
        default_image="roller.harnesses.pi:DEFAULT_PI_IMAGE",
        cli_options="roller.harnesses.pi:CLI_OPTIONS",
        title="Pi",
        api_protocol="openai-completions",
    ),
    "stirrup": HarnessCapabilities(
        "Stirrup",
        capture_reader="roller.actf.stirrup:read_stirrup_native",
        trace_converter="roller.actf.stirrup:convert_stirrup_trace",
        usage_extractor="roller.actf.stirrup:extract_stirrup_usage",
        compaction_mode="stirrup",
        harness="roller.harnesses.stirrup:StirrupHarness",
        configure="roller.harnesses.stirrup:configure",
        run_settings="roller.harnesses.stirrup:run_settings",
        default_image="roller.harnesses.stirrup:DEFAULT_STIRRUP_IMAGE",
        cli_options="roller.harnesses.stirrup:CLI_OPTIONS",
        api_protocol="openai-completions",
    ),
}


def requires_cache_trace(harness: object) -> bool:
    """Unknown/legacy metadata retains the collector's strict capture policy."""
    capability = HARNESSES.get(harness) if isinstance(harness, str) else None
    return capability.cache_trace if capability is not None else True


def compaction_mode(harness: object) -> str:
    capability = HARNESSES.get(harness) if isinstance(harness, str) else None
    return capability.compaction_mode if capability is not None else "request"


def allows_raw_only_actf(harness: object) -> bool:
    capability = HARNESSES.get(harness) if isinstance(harness, str) else None
    return capability.allows_raw_only_actf if capability is not None else False


def resolve(reference: str) -> Any:
    """Import the attribute a ``module:attribute`` reference names."""
    module_name, attribute = reference.split(":", 1)
    return getattr(import_module(module_name), attribute)


def read_native_capture(harness: str, directory: Path) -> Any:
    """Load a harness's native evidence reader without importing adapters at startup."""
    capability = HARNESSES[harness]
    reader = resolve(capability.capture_reader)
    return reader(directory, **dict(capability.capture_reader_kwargs))


def convert_native_trace(harness: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke a harness's ACTF converter without coupling harness adapters to ACTF."""
    return resolve(HARNESSES[harness].trace_converter)(*args, **kwargs)


def extract_native_usage(harness: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke a harness's usage extractor without coupling harness adapters to ACTF."""
    return resolve(HARNESSES[harness].usage_extractor)(*args, **kwargs)


def harness_options(harness: str) -> tuple[OptionSpec, ...]:
    """The ``roller collect`` options a Harness declares in its ``CLI_OPTIONS``."""
    reference = HARNESSES[harness].cli_options
    return resolve(reference) if reference else ()


def image_override(harness: str) -> OptionSpec:
    """``--<name>-image``, the Harness image in a mixed-Harness task file."""
    capability = HARNESSES[harness]
    title = capability.title or capability.label
    return OptionSpec(
        f"--{harness}-image", help=f"{title} image override (for mixed Harness runs)"
    )


def api_overrides(harness: str) -> tuple[OptionSpec, ...]:
    """The Harness's own API base and key variable in a mixed-Harness task file."""
    capability = HARNESSES[harness]
    if not capability.api_key_env:
        return ()
    title = capability.title or capability.label
    prefix = capability.api_flag or harness
    return (
        OptionSpec(
            f"--{prefix}-api-base",
            help=f"{title}-only API base override (for mixed Harness runs)",
        ),
        OptionSpec(
            f"--{prefix}-api-key-env",
            help=f"{title}-only API key environment variable",
        ),
    )


def override_options(harness: str) -> tuple[OptionSpec, ...]:
    """Every per-Harness override flag; a run configuration sets none of them."""
    return (image_override(harness), *api_overrides(harness))
