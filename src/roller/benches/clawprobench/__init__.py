"""ClawProBench live scenarios and the upstream deterministic grader."""

from __future__ import annotations

import shlex
from collections.abc import Iterable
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

_PROFILES = {
    "core": {"benchmark_group": "intelligence", "benchmark_core": True},
    "intelligence": {"benchmark_group": "intelligence"},
    "coverage": {"benchmark_group": "coverage"},
    "native": {"signal_source": "openclaw_native"},
    "full": {},
    "all": {},
}


class ClawProBenchAdapter(ClawAdapter):
    name = "clawprobench"
    description = "ClawProBench — live workspace and OpenClaw-native scenarios"
    variants = tuple(_PROFILES)
    default_variant = "core"

    def cases(self, root: Path, variant: str) -> Iterable[Case]:
        for path in sorted((root / "scenarios").rglob("*.yaml")):
            data = read_mapping(root, path)
            if variant != "all" and data.get("benchmark_status", "active") != "active":
                continue
            if all(data.get(k) == v for k, v in _PROFILES[variant].items()):
                yield Case(path, data, data.get("id"), data.get("dimension"))

    def make_row(self, root: Path, case: Case, variant: str) -> dict[str, Any]:
        data = case.data

        def resolve(name: str) -> Path:
            return source(root, case.path.parent / name, root / name)

        inputs = []
        staged = [root / "harness", case.path]
        if (root / "frameworks").is_dir():
            staged.append(root / "frameworks")
        if check := data.get("custom_check"):
            staged.append(root / "custom_checks" / relative(check))
        if seed := data.get("workspace_seed_dir"):
            directory = resolve(seed)
            staged.append(directory)  # pristine files for seeded_inputs_unchanged
            inputs.extend(
                file_input(root, p, p.name) for p in sorted(directory.iterdir())
            )
        for item in data.get("workspace_files", []):
            if isinstance(item, str):
                item = {"source": item}
            if "content" in item:
                inputs.append(
                    {"target": relative(item["path"]), "content": str(item["content"])}
                )
            else:
                name = item["source"].replace("\\", "/")
                target = (
                    item.get("dest")
                    or item.get("path")
                    or (
                        name.split("fixtures/", 1)[1]
                        if "fixtures/" in name
                        else Path(name).name
                    )
                )
                inputs.append(file_input(root, resolve(name), target))

        setup = []
        if script := data.get("setup_script"):
            setup.append(
                "bash -c " + shlex.quote(resolve(script).read_text(encoding="utf-8"))
            )
        if script := data.get("teardown_script"):
            staged.append(resolve(script))
        if not (root / "harness/loader.py").is_file():
            raise BenchFormatError(f"{root}: missing ClawProBench harness/loader.py")
        grade = GradeSpec(
            code=Path(__file__).with_name("grader.py").read_text(encoding="utf-8"),
            kwargs={"scenario_path": case.path.relative_to(root).as_posix()},
            stage=tuple(
                (str(source(root, p)), f".roller-clawprobench/{p.relative_to(root)}")
                for p in staged
            ),
            timeout_seconds=600,
        )
        return case.row(
            root,
            self,
            variant,
            prompt=data["prompt"],
            seconds=data.get("timeout_seconds", 180),
            inputs=inputs,
            grade=grade,
            runtime={"setup": setup},
            metadata={
                k: data[k]
                for k in (
                    "name",
                    "difficulty",
                    "benchmark_group",
                    "benchmark_core",
                    "benchmark_status",
                    "signal_source",
                    "pass_threshold",
                )
                if k in data
            },
        )

    def aggregate(self, samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
        result = super().aggregate(samples)
        metrics = result["metrics"]
        if "pass^3" in metrics:
            r_all = metrics["pass^3"] ** (1 / 3)
            r_any = 1 - (1 - metrics["pass@3"]) ** (1 / 3)
            metrics["FinalScore"] = round(
                100 * result["average"] ** 0.40 * r_all**0.45 * r_any**0.15, 6
            )
        return result
