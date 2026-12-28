"""Claw-Eval tasks, including the distinct multi-turn and multimodal splits."""

from __future__ import annotations

import ast
import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from roller.benches.base import BenchBinding, BenchFormatError, GradeSpec, required_env
from roller.benches.claw_common import (
    Case,
    ClawAdapter,
    file_input,
    read_mapping,
    relative,
    source,
)
from roller.native_images import image_media_type

JUDGE_ENV = (
    "CLAW_EVAL_JUDGE_BASE_URL",
    "CLAW_EVAL_JUDGE_API_KEY",
    "CLAW_EVAL_JUDGE_MODEL",
)
MCP = {
    "url": "http://127.0.0.1:9456/mcp",
    "transport": "streamable-http",
    "requestTimeoutMs": 60000,
}
# The inherited graders call the judge in their base implementation.
_JUDGE_NAMES = {
    "judge",
    "UserAgentClarifyGraderBase",
    "DynamicWebpageGrader",
    "ImageReproductionGrader",
}


def _split(data):
    if (data.get("user_agent") or {}).get("enabled"):
        return "multi_turn"
    return "multimodal" if "multimodal" in data.get("tags", []) else "general"


def _graders(root: Path, path: Path) -> tuple[list[Path], bool]:
    """Find literal peer imports without importing or executing task modules."""
    pending = [path]
    paths: list[Path] = []
    judged = False
    while pending:
        grader = source(root, pending.pop())
        if grader in paths:
            continue
        paths.append(grader)
        try:
            tree = ast.parse(grader.read_text(encoding="utf-8"), str(grader))
        except SyntaxError as exc:
            raise BenchFormatError(f"{grader}: {exc}") from exc
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and node.id in _JUDGE_NAMES
                and isinstance(node.ctx, ast.Load)
            ):
                judged = True
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "load_peer_grader"
            ):
                if not node.args or not isinstance(node.args[0], ast.Constant):
                    raise BenchFormatError(f"{grader}: expected literal peer id")
                pending.append(
                    root / "tasks" / relative(node.args[0].value) / "grader.py"
                )
    return paths, judged


class ClawEvalAdapter(ClawAdapter):
    name = "claw-eval"
    private_ports = True
    score_metrics = ("safety", "completion", "robustness", "communication")
    description = (
        "Claw-Eval — assistant tasks with mock services, media and simulated users"
    )
    variants = ("all", "general", "multimodal", "multi_turn")
    default_variant = "all"

    def cases(self, root: Path, variant: str) -> Iterable[Case]:
        for path in sorted((root / "tasks").glob("*/task.yaml")):
            data = read_mapping(root, path)
            if variant == "all" or _split(data) == variant:
                if data.get("task_id") != path.parent.name:
                    raise BenchFormatError(f"{path}: task_id must match directory name")
                yield Case(path, data, data["task_id"], data.get("category"))

    def make_row(self, root: Path, case: Case, variant: str) -> dict[str, Any]:
        data = case.data
        folder = case.path.parent
        environment = data.get("environment") or {}
        user = data.get("user_agent") or {}
        rounds = user.get("max_rounds", 3) if user.get("enabled") else 0
        if type(rounds) is not int or rounds < 0:
            raise BenchFormatError(f"{case.path}: invalid user_agent.max_rounds")
        if rounds and not user.get("persona"):
            raise BenchFormatError(f"{case.path}: missing user_agent.persona")
        prompt = data["prompt"]["text"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise BenchFormatError(f"{case.path}: missing prompt.text")
        parts = [prompt]
        if today := environment.get("mock_today"):
            parts.append(f"Today's date is {today}.")
        if rounds and user.get("system_prompt_suffix"):
            parts.append(user["system_prompt_suffix"])
        endpoints = data.get("tool_endpoints") or []
        if endpoints:
            names = ", ".join("claweval__" + item["tool_name"] for item in endpoints)
            parts.append(f"Use the following Claw-Eval tools for this task: {names}.")
        attachments = data["prompt"].get("attachments", [])
        if attachments:
            parts.append(
                "Attachments: "
                + ", ".join("/workspace/" + relative(a) for a in attachments)
            )
        files = data.get("sandbox_files") or environment.get("fixtures") or []
        inputs = []
        for name in dict.fromkeys([*files, *attachments]):
            name = relative(name)
            path = source(root, folder / name, root / name)
            inputs.append(file_input(root, path, name))

        graders, judged = _graders(root, folder / "grader.py")
        private = [case.path, *graders, root / "src/claw_eval"]
        # ImageQAOracleMixin resolves this relative to task.task_file. It is
        # intentionally absent from sandbox_files and local_grader_files.
        oracle = folder / "fixtures/oracle.json"
        if oracle.is_file():
            private.append(oracle)
        private.extend(
            folder / relative(name) for name in data.get("local_grader_files", [])
        )
        stage = [
            (str(source(root, p)), f".roller-claw-eval/{p.relative_to(root)}")
            for p in private
        ]
        for name in data.get("sandbox_grader_files", []):
            name = relative(name)
            stage.append((str(source(root, folder / name, root / name)), name))
        web = any(
            "mock_services/web_real" in s["command"] for s in data.get("services", [])
        )
        grade = GradeSpec(
            code=Path(__file__).with_name("grader.py").read_text(encoding="utf-8"),
            kwargs={"task_id": case.task_id, "judged": judged},
            stage=tuple(stage),
            timeout_seconds=1200,
            env_names=JUDGE_ENV if judged else (),
        )
        row = case.row(
            root,
            self,
            variant,
            prompt="\n\n".join(parts),
            inputs=inputs,
            seconds=environment.get("timeout_seconds", 300),
            grade=grade,
            runtime={"workspace_path": "/workspace"},
            metadata={
                "split": _split(data),
                "language": data["prompt"].get("language", "zh"),
                "difficulty": data.get("difficulty"),
                "max_turns": environment.get("max_turns", 20),
                "max_rounds": rounds,
                "tools": len(endpoints),
                "services": len(data.get("services", [])),
                "web_search": web,
                "judged": judged,
            },
        )
        images = [a for a in attachments if image_media_type(a)]
        if images:
            row["files"]["attach_images"] = images
        return row

    def required_env(self, binding: BenchBinding) -> tuple[tuple[str, ...], ...]:
        groups = required_env(binding)
        if binding.metadata.get("web_search"):
            groups += (("SERP_DEV_KEY",),)
        if binding.metadata.get("max_rounds"):
            groups += tuple(
                (name.replace("_JUDGE_", "_USER_"), name)
                for name in JUDGE_ENV
                if (name,) not in groups
            )
        return groups

    def wrap_harness(self, harness, binding, **kwargs):
        from roller.benches.claw_eval.session import ClawEvalGradedHarness

        self.validate_harness(harness.name, harness.config)
        config = harness.config
        settings = list(config.config_set)
        # Keep the initial tool definitions within the context window. The MCP
        # server publishes only those tools declared in the selected task.
        tools = ["read", "write", "edit", "exec", "process", "image", "pdf", "browser"]
        if binding.metadata["tools"]:
            settings.append(("mcp.servers.claweval", json.dumps(MCP)))
            tools.append("claweval__*")
        settings.extend(
            [("tools.toolSearch", "false"), ("tools.allow", json.dumps(tools))]
        )
        harness.config = replace(config, config_set=tuple(settings))
        return ClawEvalGradedHarness(harness, binding, **kwargs)
