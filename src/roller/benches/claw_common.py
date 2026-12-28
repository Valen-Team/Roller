"""Shared parsing and repeated-run metrics for the three OpenClaw adapters."""

from __future__ import annotations

import json
import math
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from roller.benches.base import (
    BenchAdapter,
    BenchBinding,
    BenchFormatError,
    GradeSpec,
    validate_timeout_multiplier,
)
from roller.benches.report import mean_aggregate
from roller.option_specs import BENCH_RUNS_PER_TASK_OPTION
from roller.tasks import TASK_SCHEMA_V1, TaskFormatError, normalize_relative_path


def source(root: Path, *paths: Path) -> Path:
    """Resolve upstream-relative references, including ../datasets, inside root."""
    for path in paths:
        resolved = path.resolve()
        if resolved.is_relative_to(root) and resolved != root and resolved.exists():
            return resolved
    raise BenchFormatError(f"missing file or path outside {root}: {paths[0]}")


def relative(value: str) -> str:
    try:
        return normalize_relative_path(value, "benchmark path")
    except TaskFormatError as exc:
        raise BenchFormatError(str(exc)) from exc


def file_input(root: Path, path: Path, target: str) -> dict[str, str]:
    name = source(root, path).relative_to(root).as_posix()
    return {"source": relative(name), "target": relative(target)}


def read_mapping(root: Path, path: Path) -> dict[str, Any]:
    try:
        text = source(root, path).read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise BenchFormatError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BenchFormatError(f"{path}: expected a mapping")
    return data


@dataclass
class Case:
    path: Path
    data: dict[str, Any]
    task_id: str
    category: str

    def row(
        self,
        root: Path,
        adapter: ClawAdapter,
        variant: str,
        *,
        prompt: str,
        seconds: int,
        grade: GradeSpec,
        inputs: list[dict[str, str]],
        metadata: dict[str, Any],
        runtime: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise BenchFormatError(f"{self.path}: missing prompt")
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise BenchFormatError(f"{self.path}: invalid time limit {seconds!r}")
        binding = BenchBinding(
            name=adapter.name,
            category=self.category,
            grade=grade,
            metadata={
                "upstream_task_id": self.task_id,
                "variant": variant,
                "run_index": 1,
                "runs_per_task": 1,
                **metadata,
            },
        )
        return {
            "schema_version": TASK_SCHEMA_V1,
            "harness": "openclaw",
            "id": self.task_id,
            "prompt": prompt.strip(),
            "file_root": str(root),
            "files": {
                "input_mode": "copy",
                "inputs": inputs,
                "output_dir": ".roller_outputs",
            },
            "timeout_seconds": seconds,
            "runtime": runtime,
            "bench": binding.as_dict(),
        }


class ClawAdapter(BenchAdapter):
    cli_options = (BENCH_RUNS_PER_TASK_OPTION,)
    default_variant: str
    private_ports = False
    score_metrics: tuple[str, ...] = ()

    def validate_harness(self, name: str, config: Any) -> None:
        if name != "openclaw":
            raise ValueError(f"{self.name} requires the OpenClaw harness")
        if self.private_ports and (
            config.network != "bridge"
            or config.wire_trace_mode != "off"
            or not config.keep_thinking
        ):
            raise ValueError(
                f"{self.name} needs private service ports: use --network bridge "
                "--wire-trace off --keep-thinking"
            )

    @abstractmethod
    def cases(self, root: Path, variant: str) -> Iterable[Case]: ...

    @abstractmethod
    def make_row(self, root: Path, case: Case, variant: str) -> dict[str, Any]: ...

    def load(
        self,
        root: Path,
        *,
        categories: Sequence[str] | None = None,
        task_ids: Sequence[str] | None = None,
        variant: str | None = None,
        timeout_multiplier: float = 1.0,
    ) -> list[dict[str, Any]]:
        root = root.resolve()
        variant = self.default_variant if variant is None else variant
        if variant not in self.variants:
            raise BenchFormatError(
                f"{self.name}: unknown variant {variant!r}, choose from {', '.join(self.variants)}"
            )
        scale = validate_timeout_multiplier(timeout_multiplier)
        wanted, selected = set(task_ids or ()), set(categories or ())
        ids: set[str] = set()
        available: set[str] = set()
        rows = []
        for case in self.cases(root, variant):
            for name, value in (("task id", case.task_id), ("category", case.category)):
                if not isinstance(value, str) or not value.strip():
                    raise BenchFormatError(f"{case.path}: missing {name}")
            if case.task_id in ids:
                raise BenchFormatError(
                    f"{case.path}: duplicate task id {case.task_id!r}"
                )
            ids.add(case.task_id)
            available.add(case.category)
            if (wanted and case.task_id not in wanted) or (
                selected and case.category not in selected
            ):
                continue
            try:
                row = self.make_row(root, case, variant)
            except (KeyError, TypeError, AttributeError, OSError) as exc:
                raise BenchFormatError(f"{case.path}: invalid task: {exc}") from exc
            row["timeout_seconds"] = max(1, math.ceil(row["timeout_seconds"] * scale))
            rows.append(row)
        label = f"{self.name} ({variant})"
        if not ids:
            raise BenchFormatError(f"{label}: no tasks found under {root}")
        for kind, missing in (
            ("categories", selected - available),
            ("task ids", wanted - ids),
        ):
            if missing:
                raise BenchFormatError(
                    f"{label}: unknown {kind}: {', '.join(sorted(missing))}"
                )
        return rows

    def aggregate(self, samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
        rows = list(samples)
        report = mean_aggregate(rows)
        groups = defaultdict(list)
        passed_by_category = defaultdict(int)
        totals = defaultdict(float)
        passed = 0
        for row, task in zip(rows, report["tasks"]):
            meta = row.get("bench_metadata") or {}
            key = meta.get("upstream_task_id") or row.get("task_id")
            scores = row.get("bench_scores") if task["score"] is not None else {}
            ok = bool(scores.get("passed"))
            passed += int(ok)
            passed_by_category[task["category"]] += int(ok)
            for name in self.score_metrics:
                if scores.get(name) is not None:
                    totals[name] += scores[name]
            groups[key].append(
                (meta.get("runs_per_task", 1), meta.get("run_index", 1), ok)
            )
        report["upstream_task_count"] = len(groups)
        report["pass_rate"] = round(passed / len(rows), 6) if rows else None
        for category, values in report["categories"].items():
            values["pass_rate"] = round(
                passed_by_category[category] / values["task_count"], 6
            )
        metrics = {key: round(total / len(rows), 6) for key, total in totals.items()}
        # Don't call two passes out of a truncated three-run selection pass^3.
        sizes = {n for group in groups.values() for n, _, _ in group}
        if len(sizes) == 1:
            k = sizes.pop()
            if k > 1 and all(
                len(g) == k and {i for _, i, _ in g} == set(range(1, k + 1))
                for g in groups.values()
            ):
                for name, rule in (("pass@", any), ("pass^", all)):
                    count = sum(rule(ok for _, _, ok in g) for g in groups.values())
                    metrics[f"{name}{k}"] = round(count / len(groups), 6)
        report["metrics"] = metrics
        return report
