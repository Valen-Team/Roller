"""Harness configuration assembly and run-info metadata for ``roller collect``."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roller.benches import BENCHES, binding_from_task_row, missing_grader_env
from roller.cli.preflight import TaskResolution, _preflight_environment
from roller.harness_registry import (
    HARNESSES,
    HarnessInputs,
    api_overrides,
    image_override,
    resolve,
)
from roller.thinking_capabilities import (
    ThinkingCapabilities,
    load_thinking_capabilities,
)


@dataclass
class HarnessSetup:
    configs: dict[str, Any]
    images: dict[str, str]
    inputs: dict[str, HarnessInputs]
    thinking_capabilities_path: Path | None
    thinking_capabilities_digest: str | None


def build_harness_setup(
    args: argparse.Namespace, resolution: TaskResolution
) -> HarnessSetup:
    selected_harnesses = resolution.selected_harnesses
    cli_harness = resolution.cli_harness
    tasks = resolution.tasks
    requests = resolution.requests
    remote = resolution.remote

    requested_api_base = args.api_base
    if args.api_base is None:
        if selected_harnesses == {"codex"}:
            args.api_base = os.environ.get("OPENAI_BASE_URL")
        elif selected_harnesses == {"claude-code"}:
            args.api_base = os.environ.get("ANTHROPIC_BASE_URL")
    requested_api_key_env = args.api_key_env
    if args.api_key_env is None:
        args.api_key_env = (
            "ANTHROPIC_API_KEY"
            if selected_harnesses == {"claude-code"}
            else "OPENAI_API_KEY"
        )
    api_bases: dict[str, str | None] = {}
    api_key_envs: dict[str, str] = {}
    for name, capability in HARNESSES.items():
        if not capability.api_key_env:
            continue
        base, key = (getattr(args, item.resolved_dest) for item in api_overrides(name))
        api_bases[name] = (
            base or requested_api_base or os.environ.get(capability.base_url_env)
        )
        api_key_envs[name] = key or requested_api_key_env or capability.api_key_env
    images = {
        name: (
            getattr(args, image_override(name).resolved_dest)
            or args.docker_image
            or os.environ.get(
                f"ROLLER_{name.upper().replace('-', '_')}_IMAGE",
                resolve(HARNESSES[name].default_image),
            )
        )
        for name in selected_harnesses
    }
    args.docker_image = args.docker_image or images[args.harness]
    if args.collect_path and "openclaw" not in selected_harnesses:
        raise ValueError("--collect-path requires an OpenClaw participant")

    if args.model_config and "openclaw" not in selected_harnesses:
        raise ValueError(
            "--model-config is only valid when an OpenClaw participant is selected"
        )
    if args.openclaw_model_request_timeout is not None and not args.model_config:
        raise ValueError("--openclaw-model-request-timeout requires --model-config")
    if args.openclaw_max_tokens is not None and not args.model_config:
        raise ValueError("--openclaw-max-tokens requires --model-config")
    if args.openclaw_config_set and "openclaw" not in selected_harnesses:
        raise ValueError(
            "--openclaw-config-set is only valid when an OpenClaw participant is selected"
        )
    if args.codex_config_set and "codex" not in selected_harnesses:
        raise ValueError(
            "--codex-config-set is only valid when a Codex participant is selected"
        )

    thinking_capabilities: ThinkingCapabilities | None = None
    thinking_capabilities_path: Path | None = None
    thinking_capabilities_digest: str | None = None
    if args.thinking_capabilities:
        thinking_capabilities_path = (
            Path(args.thinking_capabilities).expanduser().resolve()
        )
        if not thinking_capabilities_path.is_file():
            raise FileNotFoundError(
                f"thinking capabilities not found: {thinking_capabilities_path}"
            )
        thinking_capabilities = load_thinking_capabilities(thinking_capabilities_path)
        thinking_capabilities_digest = hashlib.sha256(
            thinking_capabilities_path.read_bytes()
        ).hexdigest()

    if args.codex_config and "codex" not in selected_harnesses:
        raise ValueError(
            "--codex-config is only valid when a Codex participant is selected"
        )
    if args.claude_settings and "claude-code" not in selected_harnesses:
        raise ValueError(
            "--claude-settings is only valid when a Claude Code participant is selected"
        )

    container_user = None if args.container_user == "image" else args.container_user
    configs: dict[str, Any] = {name: None for name in HARNESSES}
    inputs: dict[str, HarnessInputs] = {}
    for name in HARNESSES:
        if name not in selected_harnesses:
            continue
        inputs[name] = HarnessInputs(
            image=images[name],
            api_base=api_bases.get(name),
            api_key_env=api_key_envs.get(name),
            container_user=container_user,
            remote=remote,
            requests=requests,
            cli_harness=cli_harness,
            thinking_capabilities=thinking_capabilities,
        )
        configs[name] = resolve(HARNESSES[name].configure)(args, inputs[name])

    for task in tasks:
        harness = cli_harness or task.harness
        binding = binding_from_task_row(task.raw)
        if binding and binding.grade and (adapter := BENCHES.get(binding.name)):
            adapter.validate_harness(harness, configs[harness])
        if not task.attach_images:
            continue
        if not HARNESSES[harness].attach_images:
            supported = ", ".join(
                name for name, item in HARNESSES.items() if item.attach_images
            )
            raise ValueError(
                f"task {task.id!r}: files.attach_images is not supported by the "
                f"{HARNESSES[harness].label} Harness; use {supported}"
            )
        if harness == "opencode" and not args.opencode_vision:
            raise ValueError(
                f"task {task.id!r}: files.attach_images requires --opencode-vision"
            )
        if harness == "pi" and args.pi_input_modalities == "text":
            raise ValueError(
                f"task {task.id!r}: files.attach_images requires --pi-input-modalities text,image"
            )

    _preflight_environment(requests, cli_harness, configs)
    missing_env = missing_grader_env(task.raw for task in tasks)
    if missing_env:
        raise ValueError(
            "benchmark graders need environment variables that are not set: "
            + "; ".join(missing_env)
        )

    return HarnessSetup(
        configs=configs,
        images=images,
        inputs=inputs,
        thinking_capabilities_path=thinking_capabilities_path,
        thinking_capabilities_digest=thinking_capabilities_digest,
    )


def build_harness_configurations(
    args: argparse.Namespace, setup: HarnessSetup, sandbox_run: Any
) -> dict[str, dict[str, object]]:
    return {
        name: resolve(HARNESSES[name].run_settings)(
            args,
            config,
            dataclasses.replace(setup.inputs[name], sandbox_run=sandbox_run),
        )
        for name, config in setup.configs.items()
        if config is not None
    }
