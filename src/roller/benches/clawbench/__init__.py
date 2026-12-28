"""TIGER-AI-Lab ClawBench browser tasks."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from roller.benches.base import BenchFormatError, GradeSpec
from roller.benches.claw_common import (
    Case,
    ClawAdapter,
    file_input,
    read_mapping,
    relative,
    source,
)

_BROWSER = {
    "enabled": True,
    "attachOnly": True,
    "defaultProfile": "openclaw",
    "profiles": {"openclaw": {"cdpUrl": "http://127.0.0.1:9222", "attachOnly": True}},
}
_INSTRUCTIONS = """Use the browser tool for all web interactions. Use read to consult the synthetic profile, email_credentials.json and alex_green_resume.pdf in ./my-info/. Do not use scripts, direct API calls or any other accounts. Stop and explain if required information is missing or a submission is blocked."""


def _extras(root: Path, case: Case) -> tuple[list[dict[str, str]], list[str]]:
    entries = case.data.get("extra_info") or []
    files, notes = [], []
    for item in entries if isinstance(entries, list) else [entries]:
        if not isinstance(item, dict):
            notes.append(str(item))
            continue
        note = next(
            (
                str(item[key])
                for key in (
                    "description",
                    "note",
                    "content",
                    "text",
                    "message",
                    "value",
                )
                if item.get(key)
            ),
            "",
        )
        if path := item.get("path"):
            directory = case.path.parent.resolve()
            src = source(directory, directory / relative(path))
            if not src.is_file():
                raise BenchFormatError(f"{src}: expected an extra_info file")
            target = f"my-info/{src.name}"
            files.append(file_input(root, src, target))
            notes.append(f"{target}: {note}")
        elif note:
            notes.append(note)
    return files, notes


class ClawBenchAdapter(ClawAdapter):
    name = "clawbench"
    private_ports = True
    score_metrics = ("intercepted", "reward_lenient", "reward_strict")
    description = "ClawBench — live browser tasks with CDP request interception"
    variants = (
        "v2",
        "v1",
        "v1-lite",
        "claw-eval",
        "environmental-observation",
        "scientific-databases",
    )
    default_variant = "v2"

    def cases(self, root: Path, variant: str) -> Iterable[Case]:
        for path in sorted((root / "test-cases" / variant).glob("*/task.json")):
            data = read_mapping(root, path)
            meta = data.get("metadata") or {}
            yield Case(
                path.resolve(), data, path.parent.name, meta.get("metaclass") or variant
            )

    def make_row(self, root: Path, case: Case, variant: str) -> dict[str, Any]:
        data = case.data
        meta = data.get("metadata") or {}
        schema = data.get("eval_schema")
        if not isinstance(schema, dict) or not all(
            isinstance(schema.get(k), str) and schema[k].strip()
            for k in ("url_pattern", "method")
        ):
            raise BenchFormatError(
                f"{case.path}: expected eval_schema.url_pattern and method"
            )
        try:
            re.compile(schema["url_pattern"])
        except re.error as exc:
            raise BenchFormatError(
                f"{case.path}: invalid interception pattern: {exc}"
            ) from exc
        if (
            not isinstance(data.get("instruction"), str)
            or not data["instruction"].strip()
        ):
            raise BenchFormatError(f"{case.path}: missing instruction")
        minutes = data.get("time_limit")
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
            raise BenchFormatError(f"{case.path}: expected time_limit in minutes")
        inputs, notes = _extras(root, case)
        mode = os.environ.get("CLAWBENCH_SCORING", "judge")
        if mode not in ("judge", "intercept"):
            raise BenchFormatError("CLAWBENCH_SCORING must be judge or intercept")
        verify = source(root, root / "src/clawbench/runtime/harbor/verify.py")
        grade = GradeSpec(
            code=Path(__file__).with_name("grader.py").read_text(encoding="utf-8"),
            stage=(
                (str(verify), ".roller-clawbench/verify.py"),
                (str(case.path), ".roller-clawbench/task.json"),
            ),
            kwargs={"mode": mode},
            needs_transcript=False,
            grade_on_agent_failure=True,
            env_names=("CLAWBENCH_JUDGE_BASE_URL", "CLAWBENCH_JUDGE_API_KEY")
            if mode == "judge"
            else (),
            optional_env_names=("CLAWBENCH_JUDGE_MODEL", "CLAWBENCH_JUDGE_API_TYPE"),
            timeout_seconds=600,
        )
        launch = shlex.join(
            ["python3", "/opt/roller/clawbench/launch.py", json.dumps(schema)]
        )
        return case.row(
            root,
            self,
            variant,
            prompt="\n\n".join([data["instruction"], _INSTRUCTIONS, *notes]),
            seconds=minutes * 60,
            grade=grade,
            inputs=inputs,
            runtime={"setup": [launch]},
            metadata={
                "scoring": mode,
                "platform": meta.get("platform"),
                "task_number": meta.get("task_id"),
            },
        )

    def wrap_harness(self, harness, binding, **kwargs):
        self.validate_harness(harness.name, harness.config)
        config = harness.config
        harness.config = replace(
            config,
            config_set=(
                *config.config_set,
                ("browser", json.dumps(_BROWSER)),
                ("tools.toolSearch", "false"),
                ("tools.allow", '["browser","read"]'),
                ("tools.fs.workspaceOnly", "true"),
            ),
        )
        return super().wrap_harness(harness, binding, **kwargs)
