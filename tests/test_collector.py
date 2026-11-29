from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from roller.actf import convert_openclaw_trace, openclaw_events_to_actf
from roller.collector import CollectionConfig, Collector
from roller.harness_registry import (
    HARNESSES,
    HarnessCapabilities,
    convert_native_trace,
    extract_native_usage,
)
from roller.harnesses.base import Harness
from roller.models import HarnessResult, RunRequest, Task, TaskBundle
from roller.sft import SFTConversionError
from roller.storage import atomic_write_json
from roller.usage import ZERO_USAGE


class FakeHarness(Harness):
    name = "fake"

    def __init__(self, state: dict, slot: int) -> None:
        self.state = state
        self.slot = slot
        self.name = state.get("harness_name", "fake")

    def run(self, request: RunRequest, output_dir: Path, attempt: int) -> HarnessResult:
        key = (request.task.id, request.model)
        with self.state["lock"]:
            self.state["calls"][key] = self.state["calls"].get(key, 0) + 1
            self.state["active"] += 1
            self.state["max_active"] = max(
                self.state["max_active"], self.state["active"]
            )
        try:
            time.sleep(self.state.get("delay", 0.01))
            if self.state.get("interrupt_task") == request.task.id:
                raise KeyboardInterrupt("interrupted for test")
            if self.state.get("fail_first") and attempt == 1:
                return HarnessResult.error_result("transient")
            if self.state.get("auxiliary_traces"):
                (output_dir / "cache_trace.jsonl").write_text("", encoding="utf-8")
                (output_dir / "wire_trace.jsonl").write_text("", encoding="utf-8")
            trace = output_dir / "trace.jsonl"
            events = [
                {
                    "type": "message",
                    "message": {
                        "role": "user",
                        "content": request.task.prompts[0],
                        "timestamp": 900,
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input": 1, "output": 2},
                        "stopReason": "stop",
                        "timestamp": 1000,
                    },
                },
            ]
            tools = None
            if self.state.get("image_result"):
                events[1]["message"] = {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "inputs/frame.png"},
                        }
                    ],
                    "usage": {"input": 1, "output": 2},
                    "stopReason": "toolUse",
                    "timestamp": 1000,
                }
                events.append(
                    {
                        "type": "message",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "call-1",
                            "toolName": "read",
                            "content": [
                                {
                                    "type": "image",
                                    "data": self.state.get("image_data", "AA=="),
                                    "mimeType": "image/png",
                                }
                            ],
                            "timestamp": 1100,
                        },
                    }
                )
                events.append(
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "done"}],
                            "usage": {"input": 1, "output": 2},
                            "stopReason": "stop",
                            "timestamp": 1200,
                        },
                    }
                )
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read",
                            "description": "Read a file",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ]
            trace.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            trajectory = output_dir / "trajectory.json"
            convert_openclaw_trace(
                trace,
                trajectory,
                user_messages=request.task.prompts,
                tools=tools,
            )
            usage = {
                "input_tokens": 1,
                "output_tokens": 2,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "total_tokens": 3,
                "cost_usd": 0.01,
                "request_count": 1,
            }
            metadata = {"slot": self.slot}
            if "reasoning_effort" in self.state:
                metadata["settings"] = {
                    "reasoning_effort": self.state["reasoning_effort"],
                    "keep_thinking": self.state.get("keep_thinking", True),
                }
            trajectory_path = str(trajectory)
            if self.state.get("raw_only"):
                trajectory.unlink()
                trajectory_path = None
                if self.state.get("structured_conversion_error", True):
                    metadata["trajectory_conversion"] = {
                        "status": "unavailable",
                        "target": "actf",
                        "error": "attachments cannot be exported as text-only SFT",
                    }
            elif self.state.get("non_text_observation"):
                payload = json.loads(trajectory.read_text(encoding="utf-8"))
                payload["tools"] = [
                    {"type": "function", "function": {"name": "inspect"}}
                ]
                step = payload["steps"][0]
                call = {
                    "type": "toolCall",
                    "id": "inspect:0",
                    "name": "inspect",
                    "arguments": {},
                }
                step["assistant_content"]["tool_calls"] = [call]
                step["tools"] = [call]
                step["observation"] = [
                    {
                        "role": "toolResult",
                        "toolCallId": "inspect:0",
                        "toolName": "inspect",
                        "content": [{"type": "image", "data": "redacted"}],
                        "isError": False,
                    }
                ]
                trajectory.write_text(json.dumps(payload), encoding="utf-8")
            if self.state.get("reasoning_text") and trajectory.is_file():
                payload = json.loads(trajectory.read_text(encoding="utf-8"))
                payload["steps"][0]["assistant_content"]["reasoning_content"] = (
                    self.state["reasoning_text"]
                )
                trajectory.write_text(json.dumps(payload), encoding="utf-8")
            if "final_content" in self.state or "stop_reason" in self.state:
                payload = json.loads(trajectory.read_text())
                last = payload["steps"][-1]
                if "final_content" in self.state:
                    last["assistant_content"]["content"] = self.state["final_content"]
                if "stop_reason" in self.state:
                    last["metric"]["stop_reason"] = self.state["stop_reason"]
                trajectory.write_text(json.dumps(payload))
            if "wire_efforts" in self.state:
                (output_dir / "wire_trace.jsonl").write_text(
                    "".join(
                        json.dumps(
                            {
                                "seq": i,
                                "path": "/v1/chat/completions",
                                "params": {"reasoning_effort": effort},
                            }
                        )
                        + "\n"
                        for i, effort in enumerate(self.state["wire_efforts"])
                    )
                )
            if self.state.get("record_output"):
                artifact = output_dir / "results" / "artifact.txt"
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text("artifact", encoding="utf-8")
                metadata["output_collection"] = {
                    "passed": True,
                    "files": [
                        {"path": "artifact.txt", "size": artifact.stat().st_size}
                    ],
                }
            return HarnessResult(
                status=self.state.get("final_status", "ok"),
                elapsed_seconds=0.01,
                usage=usage,
                trace_path=str(trace),
                trajectory_path=trajectory_path,
                metadata=metadata,
            )
        finally:
            with self.state["lock"]:
                self.state["active"] -= 1


class FailingHarnessWithLogs(Harness):
    name = "fake"

    def __init__(self, crash: bool = False) -> None:
        self.crash = crash

    def run(self, request: RunRequest, output_dir: Path, attempt: int) -> HarnessResult:
        rollout = output_dir / "rollout"
        rollout.mkdir(parents=True, exist_ok=True)
        (rollout / f"gateway.attempt-{attempt}.log").write_text(
            "gateway startup detail"
        )
        (rollout / f"agent.attempt-{attempt}.log").write_text("agent startup detail")
        (rollout / "trace_ACTF.json").write_text("partial trajectory")
        if self.crash:
            raise RuntimeError("gateway startup crashed")
        return HarnessResult.error_result("gateway startup timed out")


def make_requests() -> list[RunRequest]:
    requests: list[RunRequest] = []
    for index in range(4):
        task = Task(id=f"task-{index}", prompts=("hello",), source_index=index)
        requests.append(
            RunRequest(
                index=index, task=task, model="provider/model", timeout_seconds=30
            )
        )
    return requests


class CollectorTests(unittest.TestCase):
    def test_training_audits_exclude_without_changing_execution_status(self) -> None:
        for state_update, reason in (
            ({"final_content": ""}, "empty_final_answer"),
            ({"stop_reason": "length"}, "token_limit"),
            (
                {"reasoning_effort": "low", "wire_efforts": ["low", "high"]},
                "wire_effort_mismatch",
            ),
        ):
            with (
                self.subTest(reason=reason),
                tempfile.TemporaryDirectory() as temporary,
            ):
                run_dir = Path(temporary)
                state = self._state()
                state.update(state_update)
                collector = Collector(
                    CollectionConfig(run_dir=run_dir),
                    lambda slot: FakeHarness(state, slot),
                )
                result = collector.collect(make_requests()[:1])[0]
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["runtime"]["sft_eligibility"]["reason"], reason)
                if reason != "empty_final_answer":
                    self.assertIsNotNone(result["trajectory"]["sft"])
                self.assertEqual((run_dir / "sft.jsonl").read_text(), "")
                resumed = Collector(
                    CollectionConfig(run_dir=run_dir, resume=True),
                    lambda slot: FakeHarness(state, slot),
                ).collect(make_requests()[:1])[0]
                self.assertEqual(resumed["status"], "skipped")
                self.assertEqual((run_dir / "sft.jsonl").read_text(), "")
                summary = json.loads((run_dir / "info.json").read_text())["summary"]
                self.assertEqual(summary["training"]["sft_included"], 0)
                self.assertEqual(summary["training"]["sft_excluded"], 1)

    def _state(self, fail_first: bool = False) -> dict:
        return {
            "lock": threading.Lock(),
            "calls": {},
            "active": 0,
            "max_active": 0,
            "fail_first": fail_first,
        }

    def test_collects_in_parallel_and_writes_compact_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            collector = Collector(
                CollectionConfig(run_dir=run_dir, parallel=2),
                lambda slot: FakeHarness(state, slot),
            )
            results = collector.collect(make_requests())

            self.assertEqual([result["status"] for result in results], ["ok"] * 4)
            self.assertEqual(state["max_active"], 2)
            info = json.loads((run_dir / "info.json").read_text())
            summary = info["summary"]
            self.assertEqual(info["state"], "finished")
            self.assertEqual(summary["total"], 4)
            self.assertEqual(summary["processed"], 4)
            self.assertEqual(summary["pending"], 0)
            self.assertEqual(summary["ok"], 4)
            self.assertEqual(summary["training"]["sft_included"], 4)
            self.assertEqual(summary["training"]["sft_excluded"], 0)
            self.assertEqual(summary["usage"]["total_tokens"], 12)
            sample = next((run_dir / "samples").glob("*/00000000_task-0"))
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {"trace.jsonl", "trace_ACTF.json", "trace_SFT.json", "info.json"},
            )
            actf = json.loads((sample / "trace_ACTF.json").read_text())
            self.assertEqual(actf["schema_version"], "ACTF_v1.0")
            sft = json.loads((sample / "trace_SFT.json").read_text())
            self.assertEqual(set(sft), {"messages", "tools"})
            self.assertEqual(sft["messages"][1]["content"], "hello")
            dataset = [
                json.loads(line)
                for line in (run_dir / "sft.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(dataset), 4)
            self.assertEqual(dataset[0], sft)

    def test_failed_sample_keeps_only_attempt_logs_in_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            result = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FailingHarnessWithLogs(),
            ).collect(make_requests()[:1])[0]

            sample = next((run_dir / "samples").glob("*/00000000_task-0"))
            rollout = sample / "rollout"
            self.assertEqual(result["status"], "error")
            self.assertEqual(
                {path.name for path in rollout.iterdir()},
                {"gateway.attempt-1.log", "agent.attempt-1.log"},
            )
            self.assertEqual(
                (rollout / "gateway.attempt-1.log").read_text(),
                "gateway startup detail",
            )

    def test_crashed_attempt_logs_survive_retries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            result = Collector(
                CollectionConfig(run_dir=run_dir, retries=1),
                lambda slot: FailingHarnessWithLogs(crash=True),
            ).collect(make_requests()[:1])[0]

            sample = next((run_dir / "samples").glob("*/00000000_task-0"))
            self.assertEqual(result["status"], "error")
            self.assertEqual(
                {path.name for path in (sample / "rollout").iterdir()},
                {
                    "gateway.attempt-1.log",
                    "agent.attempt-1.log",
                    "gateway.attempt-2.log",
                    "agent.attempt-2.log",
                },
            )

    def test_rollout_log_pruning_unlinks_symlinks_without_following_them(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            external = root / "external"
            external.mkdir()
            external_log = external / "external.log"
            external_log.write_text("keep this file")

            sample = root / "sample"
            rollout = sample / "rollout"
            rollout.mkdir(parents=True)
            (rollout / "linked-dir").symlink_to(external, target_is_directory=True)
            Collector._prune_sample(sample, keep_rollout_logs=True)

            self.assertFalse(rollout.exists())
            self.assertEqual(external_log.read_text(), "keep this file")

            linked_sample = root / "linked-sample"
            linked_sample.mkdir()
            (linked_sample / "rollout").symlink_to(external, target_is_directory=True)
            Collector._prune_sample(linked_sample, keep_rollout_logs=True)

            self.assertFalse((linked_sample / "rollout").exists())
            self.assertEqual(external_log.read_text(), "keep this file")

    def test_audits_visible_reasoning_without_rewriting_it(self) -> None:
        cases = (
            ("off", "unexpected chain", True, "mismatch", True),
            ("off", None, True, "no_visible_reasoning", False),
            ("high", "expected chain", True, "visible_reasoning_observed", False),
            ("off", "filtered chain", False, "not_observable", False),
        )
        for effort, reasoning, keep, status, warned in cases:
            with self.subTest(effort=effort, reasoning=reasoning, keep=keep):
                with tempfile.TemporaryDirectory() as temporary:
                    run_dir = Path(temporary) / "run"
                    state = self._state()
                    state.update(
                        reasoning_effort=effort,
                        reasoning_text=reasoning,
                        keep_thinking=keep,
                    )
                    collector = Collector(
                        CollectionConfig(run_dir=run_dir),
                        lambda slot: FakeHarness(state, slot),
                    )
                    if warned:
                        with self.assertLogs(
                            "roller.trajectory_audit", level="WARNING"
                        ):
                            result = collector.collect(make_requests()[:1])[0]
                    else:
                        result = collector.collect(make_requests()[:1])[0]

                    audit = result["runtime"]["thinking_audit"]
                    self.assertEqual(audit["requested_effort"], effort)
                    self.assertEqual(audit["status"], status)
                    self.assertEqual(audit["retained_in_actf"], keep)
                    warnings = result["runtime"].get("warnings", [])
                    self.assertEqual(bool(warnings), warned)
                    actf = json.loads(
                        next(
                            (run_dir / "samples").glob("*/*/trace_ACTF.json")
                        ).read_text()
                    )
                    retained = actf["steps"][0]["assistant_content"][
                        "reasoning_content"
                    ]
                    self.assertEqual(retained, reasoning or "")
                    self.assertEqual(result["status"], "ok")
                    self.assertEqual(
                        bool((run_dir / "sft.jsonl").read_text()), not warned
                    )
                    self.assertTrue(list(run_dir.glob("samples/*/*/trace_SFT.json")))
                    if warned:
                        self.assertFalse(
                            result["runtime"]["sft_eligibility"]["eligible"]
                        )
                        # Older samples carry only the audit, not eligibility.
                        info_path = next(run_dir.glob("samples/*/*/info.json"))
                        legacy = json.loads(info_path.read_text())
                        legacy["runtime"].pop("sft_eligibility")
                        info_path.write_text(json.dumps(legacy), encoding="utf-8")
                    resumed = Collector(
                        CollectionConfig(run_dir=run_dir, resume=True),
                        lambda slot: FakeHarness(state, slot),
                    ).collect(make_requests()[:1])[0]
                    self.assertEqual(resumed["status"], "skipped")
                    self.assertEqual(
                        bool((run_dir / "sft.jsonl").read_text()), not warned
                    )

    def test_failed_partial_trace_has_no_training_export(self) -> None:
        for status in ("error", "timeout"):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as temporary,
            ):
                run_dir = Path(temporary) / "run"
                state = self._state()
                state["final_status"] = status
                collector = Collector(
                    CollectionConfig(run_dir=run_dir),
                    lambda slot: FakeHarness(state, slot),
                )
                result = collector.collect(make_requests()[:1])[0]
                self.assertEqual(result["status"], status)
                self.assertIsNotNone(result["trajectory"]["raw"])
                self.assertIsNotNone(result["trajectory"]["actf"])
                self.assertIsNone(result["trajectory"]["sft"])
                self.assertFalse(list(run_dir.glob("samples/*/*/trace_SFT.json")))
                self.assertEqual((run_dir / "sft.jsonl").read_text(), "")

    def test_collects_multimodal_sft_dataset_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["image_result"] = True
            requests = make_requests()[:1]
            Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)

            sample = next((run_dir / "samples").glob("*/*"))
            sft = json.loads((sample / "trace_SFT.json").read_text())
            self.assertEqual(set(sft), {"messages", "tools"})
            expected_content = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                }
            ]
            self.assertEqual(sft["messages"][3]["content"], expected_content)
            dataset = [
                json.loads(line)
                for line in (run_dir / "sft.jsonl").read_text().splitlines()
            ]
            self.assertEqual(dataset, [sft])

            resumed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(resumed[0]["status"], "skipped")

            sft["messages"][3]["content"] = [
                {"type": "image_url", "image_url": {"url": "not-a-uri"}}
            ]
            (sample / "trace_SFT.json").write_text(
                json.dumps(sft) + "\n", encoding="utf-8"
            )
            repaired = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            # The SFT record is rebuilt from the trace; the agent does not run again.
            self.assertEqual(repaired[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 1)
            self.assertEqual(
                json.loads((sample / "trace_SFT.json").read_text())["messages"][3][
                    "content"
                ],
                expected_content,
            )
            self.assertEqual(
                [
                    json.loads(line)
                    for line in (run_dir / "sft.jsonl").read_text().splitlines()
                ],
                dataset,
            )

    def test_normalized_image_base64_aggregates_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state.update(image_result=True, image_data="AB==")
            requests = make_requests()[:1]
            results = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(results[0]["status"], "ok")
            run_info = json.loads((run_dir / "info.json").read_text())
            self.assertEqual(run_info["state"], "finished")
            sample = next((run_dir / "samples").glob("*/*"))
            sft = json.loads((sample / "trace_SFT.json").read_text())
            self.assertEqual(
                sft["messages"][3]["content"],
                [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    }
                ],
            )
            self.assertEqual(json.loads((run_dir / "sft.jsonl").read_text()), sft)
            self.assertIn("AB==", (sample / "trace.jsonl").read_text())
            self.assertIn("AB==", (sample / "trace_ACTF.json").read_text())
            before = {
                p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                for p in sample.iterdir()
                if p.is_file()
            }
            resumed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(resumed[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 1)
            after = {
                p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                for p in sample.iterdir()
                if p.is_file()
            }
            self.assertEqual(before, after)

    def test_image_decode_errors_do_not_interrupt_batch_aggregation(self) -> None:
        # Include both version-dependent excess padding and an always-invalid
        # payload, so the rejection path runs even on permissive Python builds.
        for payload in ("AAAA====", "not*base64"):
            with (
                self.subTest(payload=payload),
                tempfile.TemporaryDirectory() as temporary,
            ):
                try:
                    base64.b64decode(payload, validate=True)
                except ValueError:
                    accepted = False
                else:
                    accepted = True
                states = [self._state(), self._state()]
                for state, image_data in zip(states, (payload, "AA==")):
                    state.update(image_result=True, image_data=image_data)

                def factory(slot: int, request: RunRequest) -> FakeHarness:
                    return FakeHarness(states[request.index], slot)

                run_dir = Path(temporary) / "run"
                requests = make_requests()[:2]
                results = Collector(
                    CollectionConfig(run_dir=run_dir),
                    factory,
                ).collect(requests)
                self.assertEqual(
                    [result["status"] for result in results],
                    ["ok", "ok"],
                )
                if not accepted:
                    conversion = results[0]["runtime"]["trajectory_conversion"]
                    self.assertEqual(conversion["status"], "unavailable")
                    self.assertEqual(conversion["target"], "sft")
                    self.assertIn("base64", conversion["error"])
                    self.assertIsNone(results[0]["trajectory"]["sft"])
                else:
                    self.assertNotIn("trajectory_conversion", results[0]["runtime"])
                self.assertEqual(
                    json.loads((run_dir / "info.json").read_text())["state"],
                    "finished",
                )
                dataset = (run_dir / "sft.jsonl").read_bytes()
                rows = [json.loads(line) for line in dataset.splitlines()]
                self.assertEqual(
                    [
                        [
                            part["image_url"]["url"]
                            for part in row["messages"][3]["content"]
                            if part.get("type") == "image_url"
                        ]
                        for row in rows
                    ],
                    ([["data:image/png;base64,AAAA"]] if accepted else [])
                    + [["data:image/png;base64,AA=="]],
                )
                sample = next((run_dir / "samples").glob("*/00000000_task-0"))
                self.assertEqual((sample / "trace_SFT.json").exists(), accepted)
                self.assertIn(payload, (sample / "trace.jsonl").read_text())
                self.assertIn(payload, (sample / "trace_ACTF.json").read_text())

                resumed = Collector(
                    CollectionConfig(run_dir=run_dir, resume=True),
                    factory,
                ).collect(requests)
                self.assertEqual(
                    [result["status"] for result in resumed],
                    ["skipped", "skipped"],
                )
                self.assertEqual(
                    states[0]["calls"][("task-0", "provider/model")],
                    1,
                )
                self.assertEqual(states[1]["calls"][("task-1", "provider/model")], 1)
                self.assertEqual((run_dir / "sft.jsonl").read_bytes(), dataset)
                self.assertEqual(
                    json.loads((run_dir / "info.json").read_text())["state"],
                    "finished",
                )

    def test_repeated_samples_use_distinct_directories(self) -> None:
        task = Task(id="repeat", prompts=("hello",), source_index=0)
        requests = [
            RunRequest(
                index=index,
                task=task,
                model="provider/model",
                timeout_seconds=30,
                sample_index=index,
                sample_count=2,
            )
            for index in range(2)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            collector = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            )
            collector.collect(requests)
            model_dir = next((run_dir / "samples").iterdir())
            sample_dirs = sorted(model_dir.iterdir())
            infos = [
                json.loads((path / "info.json").read_text()) for path in sample_dirs
            ]

            self.assertEqual(
                [path.name for path in sample_dirs],
                ["00000000_repeat__sample_001", "00000000_repeat__sample_002"],
            )
            self.assertEqual([info["sample_index"] for info in infos], [0, 1])
            self.assertTrue(all(info["sample_count"] == 2 for info in infos))

    def test_model_label_changes_paths_but_preserves_served_model(self) -> None:
        task = Task(id="alias", prompts=("hello",), source_index=0)
        request = RunRequest(
            index=0,
            task=task,
            model="provider/external-served-id",
            timeout_seconds=30,
            model_label="display-model",
        )
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            result = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect([request])[0]

            sample = run_dir / "samples" / "display-model" / "00000000_alias"
            self.assertTrue((sample / "info.json").is_file())
            self.assertEqual(result["model"], "provider/external-served-id")
            self.assertEqual(result["model_label"], "display-model")
            info = json.loads((run_dir / "info.json").read_text())
            self.assertEqual(
                info["samples"][0]["path"],
                "samples/display-model/00000000_alias",
            )

    def test_retries_then_resumes_completed_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state(fail_first=True)
            requests = make_requests()[:1]
            collector = Collector(
                CollectionConfig(run_dir=run_dir, retries=1),
                lambda slot: FakeHarness(state, slot),
            )
            first = collector.collect(requests)
            self.assertEqual(first[0]["status"], "ok")
            self.assertEqual(len(first[0]["attempts"]), 2)
            self.assertEqual(state["calls"][("task-0", "provider/model")], 2)

            resumed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(resumed[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 2)

    def test_raw_only_conversion_failure_stays_ok_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["raw_only"] = True
            state["harness_name"] = "opencode"
            requests = make_requests()[:1]

            first = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)

            self.assertEqual(first[0]["status"], "ok")
            self.assertIsNone(first[0]["trajectory"]["actf"])
            self.assertIsNone(first[0]["trajectory"]["sft"])
            self.assertEqual((run_dir / "sft.jsonl").read_text(), "")
            sample = next((run_dir / "samples").glob("*/*"))
            self.assertTrue((sample / "trace.jsonl").is_file())
            self.assertFalse((sample / "trace_ACTF.json").exists())

            resumed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(resumed[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 1)

    def test_missing_actf_without_structured_conversion_error_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["raw_only"] = True
            state["harness_name"] = "opencode"
            state["structured_conversion_error"] = False

            result = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(make_requests()[:1])[0]

            self.assertEqual(result["status"], "error")
            self.assertEqual(
                result["error"],
                "harness finished but no canonical ACTF trajectory was found",
            )

    def test_non_text_actf_stays_ok_without_sft_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["non_text_observation"] = True
            requests = make_requests()[:1]

            first = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)

            self.assertEqual(first[0]["status"], "ok")
            self.assertEqual(
                first[0]["runtime"]["trajectory_conversion"]["target"], "sft"
            )
            self.assertEqual(first[0]["trajectory"]["actf"], "trace_ACTF.json")
            self.assertIsNone(first[0]["trajectory"]["sft"])
            self.assertEqual((run_dir / "sft.jsonl").read_text(), "")

            resumed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            self.assertEqual(resumed[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 1)

    def test_resume_rebuilds_a_corrupt_canonical_sft_without_rerunning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            requests = make_requests()[:1]
            Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            sample = next((run_dir / "samples").glob("*/*"))
            original = (sample / "trace_SFT.json").read_bytes()
            raw = (sample / "trace.jsonl").stat().st_mtime_ns
            (sample / "trace_SFT.json").write_text("{}\n", encoding="utf-8")

            with self.assertLogs("roller.collector", "INFO") as logs:
                result = Collector(
                    CollectionConfig(run_dir=run_dir, resume=True),
                    lambda slot: FakeHarness(state, slot),
                ).collect(requests)

            self.assertEqual(result[0]["status"], "skipped")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 1)
            self.assertEqual((sample / "trace_SFT.json").read_bytes(), original)
            self.assertEqual((sample / "trace.jsonl").stat().st_mtime_ns, raw)
            self.assertEqual(
                [line for line in logs.output if "rebuilt" in line],
                [
                    "INFO:roller.collector:[task-0 | provider/model] rebuilt "
                    "trace_SFT.json from the trace; it differed from the SFT "
                    "this Roller version derives"
                ],
            )

    def test_retired_cot_outputs_are_not_overwritten(self) -> None:
        modes = (
            ("external_thinking", "external"),
            ("external_thinking", "external_always"),
            ("signature_recovery", "fill"),
            ("signature_recovery", "prefer"),
        )
        for key, mode in modes:
            for participant in ("", "user_simulator"):
                with (
                    self.subTest(key=key, mode=mode, participant=participant),
                    tempfile.TemporaryDirectory() as temporary,
                ):
                    run_dir = Path(temporary) / "run"
                    state = self._state()
                    requests = make_requests()[:1]
                    collector = Collector(
                        CollectionConfig(run_dir=run_dir),
                        lambda slot: FakeHarness(state, slot),
                    )
                    collector.collect(requests)
                    base = collector._sample_dir(requests[0]) / participant
                    base.mkdir(exist_ok=True)
                    info_path = base / "info.json"
                    info = (
                        json.loads(info_path.read_text()) if info_path.exists() else {}
                    )
                    info.setdefault("runtime", {})[key] = {"mode": mode}
                    info_path.write_text(json.dumps(info))
                    before = {
                        p.relative_to(run_dir): p.read_bytes()
                        for p in run_dir.rglob("*")
                        if p.is_file()
                    }
                    for resume in (False, True):
                        with self.assertRaisesRegex(
                            ValueError, "is retired; use a new run directory"
                        ):
                            Collector(
                                CollectionConfig(run_dir=run_dir, resume=resume),
                                lambda slot: self.fail("must not start a harness"),
                            ).collect(requests)
                    self.assertEqual(
                        before,
                        {
                            p.relative_to(run_dir): p.read_bytes()
                            for p in run_dir.rglob("*")
                            if p.is_file()
                        },
                    )

    def test_resume_reruns_sample_when_a_recorded_output_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["record_output"] = True
            requests = make_requests()[:1]
            Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)
            sample = next((run_dir / "samples").glob("*/*"))
            artifact = sample / "results" / "artifact.txt"
            artifact.unlink()

            result = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)

            self.assertEqual(result[0]["status"], "ok")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 2)
            self.assertEqual(artifact.read_text(encoding="utf-8"), "artifact")

    def test_training_files_only_keeps_the_evidence_when_sft_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            with patch(
                "roller.collector.write_sft",
                side_effect=SFTConversionError("no SFT for this one"),
            ):
                results = Collector(
                    CollectionConfig(run_dir=run_dir, training_files_only=True),
                    lambda slot: FakeHarness(state, slot),
                ).collect(make_requests()[:1])
            sample = next((run_dir / "samples").glob("*/*"))
            kept = sorted(path.name for path in sample.iterdir())

        result = results[0]
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual(result["runtime"]["trajectory_conversion"]["target"], "sft")
        # Nothing to train on, so the sample keeps what explains the failure.
        self.assertNotIn("training_files_only", result["runtime"])
        self.assertNotIn("trace_SFT.json", kept)
        self.assertIn("trace.jsonl", kept)
        self.assertIn("trace_ACTF.json", kept)

    def test_resume_reruns_full_mode_sample_when_wire_trace_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["auxiliary_traces"] = True
            requests = make_requests()[:1]
            config = CollectionConfig(run_dir=run_dir, keep_aux_traces=True)
            Collector(config, lambda slot: FakeHarness(state, slot)).collect(requests)
            sample = next((run_dir / "samples").glob("*/*"))
            wire_trace = sample / "wire_trace.jsonl"
            wire_trace.unlink()

            result = Collector(
                CollectionConfig(
                    run_dir=run_dir,
                    resume=True,
                    keep_aux_traces=True,
                ),
                lambda slot: FakeHarness(state, slot),
            ).collect(requests)

            self.assertEqual(result[0]["status"], "ok")
            self.assertEqual(state["calls"][("task-0", "provider/model")], 2)
            self.assertTrue(wire_trace.is_file())

    def test_interruption_checkpoints_completed_samples_and_partial_sft(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state["interrupt_task"] = "task-1"
            collector = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            )

            with self.assertRaises(KeyboardInterrupt):
                collector.collect(make_requests()[:2])

            info = json.loads((run_dir / "info.json").read_text())
            self.assertEqual(info["state"], "interrupted")
            self.assertEqual(info["summary"]["total"], 2)
            self.assertEqual(info["summary"]["processed"], 1)
            self.assertEqual(info["summary"]["pending"], 1)
            rows = (run_dir / "sft.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)

    def test_interruption_cancels_queued_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            state.update(interrupt_task="task-1", delay=0.3)
            requests = [
                RunRequest(
                    index,
                    Task(id=f"task-{index}", prompts=("hello",), source_index=index),
                    "provider/model",
                    30,
                )
                for index in range(8)
            ]
            collector = Collector(
                CollectionConfig(run_dir=run_dir, parallel=2),
                lambda slot: FakeHarness(state, slot),
            )

            with self.assertRaises(KeyboardInterrupt):
                collector.collect(requests)

            # Each worker may pick up one more request before the interrupt is
            # seen; everything behind them stays queued and is cancelled.
            self.assertLessEqual(len(state["calls"]), 4)
            info = json.loads((run_dir / "info.json").read_text())
            self.assertEqual(info["state"], "interrupted")
            self.assertGreaterEqual(info["summary"]["pending"], 4)

    def test_resume_is_bound_to_bundle_digest_and_privacy_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "run"
            state = self._state()
            task = Task(id="task", prompts=("hello",), source_index=0)

            def bundle(digest: str, resume_safe: bool = True) -> TaskBundle:
                bundle_root = run_dir / "tasks" / digest
                bundle_root.mkdir(parents=True, exist_ok=True)
                return TaskBundle(
                    inputs_root=bundle_root,
                    context_root=bundle_root,
                    manifest_digest=digest,
                    input_tree_digest="inputs",
                    input_manifest_digest="input-manifest",
                    context_manifest_digest="context",
                    resume_safe=resume_safe,
                )

            first_request = RunRequest(
                0, task, "provider/model", 30, bundle("digest-a")
            )
            Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: FakeHarness(state, slot),
            ).collect([first_request])
            skipped = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect([first_request])
            self.assertEqual(skipped[0]["status"], "skipped")

            changed_request = RunRequest(
                0, task, "provider/model", 30, bundle("digest-b")
            )
            changed = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect([changed_request])
            self.assertEqual(changed[0]["status"], "ok")

            private_request = RunRequest(
                0, task, "provider/model", 30, bundle("digest-b", resume_safe=False)
            )
            private = Collector(
                CollectionConfig(run_dir=run_dir, resume=True),
                lambda slot: FakeHarness(state, slot),
            ).collect([private_request])
            self.assertEqual(private[0]["status"], "ok")
            self.assertEqual(state["calls"][("task", "provider/model")], 3)


class TimedHarness(FakeHarness):
    def run(self, request: RunRequest, output_dir: Path, attempt: int) -> HarnessResult:
        with self.state["lock"]:
            self.state.setdefault("starts", []).append((time.monotonic(), attempt))
        time.sleep(self.state.get("extra_delay", {}).get(request.task.id, 0))
        return super().run(request, output_dir, attempt)


class LaunchIntervalTests(unittest.TestCase):
    def _state(self, **extra) -> dict:
        return {
            "lock": threading.Lock(),
            "calls": {},
            "active": 0,
            "max_active": 0,
            "fail_first": False,
            **extra,
        }

    def _collect(self, run_dir: Path, state: dict, requests, **config) -> list[dict]:
        return Collector(
            CollectionConfig(run_dir=run_dir, **config),
            lambda slot: TimedHarness(state, slot),
        ).collect(requests)

    def test_launches_are_spaced_across_workers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(delay=0.6)
            began = time.monotonic()
            results = self._collect(
                Path(temporary) / "run",
                state,
                make_requests(),
                parallel=4,
                launch_interval=0.15,
            )

        self.assertEqual([result["status"] for result in results], ["ok"] * 4)
        # The gate schedules launch k no earlier than k intervals after the
        # first. A worker that wakes late starts later, never earlier, so the
        # offsets hold on a loaded machine where the gaps between starts do not.
        offsets = [
            start - began for start in sorted(start for start, _ in state["starts"])
        ]
        self.assertTrue(
            all(offset >= index * 0.15 - 0.02 for index, offset in enumerate(offsets)),
            offsets,
        )
        # Spacing delays launches; it does not cap concurrency.
        self.assertEqual(state["max_active"], 4)

    def test_without_an_interval_workers_start_together(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(delay=0.3)
            self._collect(Path(temporary) / "run", state, make_requests(), parallel=4)

        starts = sorted(start for start, _ in state["starts"])
        self.assertLess(starts[-1] - starts[0], 0.1)

    def test_retry_waits_for_its_own_launch_turn(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(fail_first=True)
            results = self._collect(
                Path(temporary) / "run",
                state,
                make_requests()[:1],
                retries=1,
                launch_interval=0.3,
            )

        self.assertEqual(results[0]["status"], "ok")
        (first, _), (second, attempt) = state["starts"]
        self.assertEqual(attempt, 2)
        self.assertGreaterEqual(second - first, 0.28)

    def test_resumed_samples_do_not_take_launch_turns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state()
            self._collect(run_dir, state, make_requests(), parallel=4)
            started = time.monotonic()
            resumed = self._collect(
                run_dir,
                state,
                make_requests(),
                parallel=4,
                resume=True,
                launch_interval=30,
            )

        self.assertEqual([result["status"] for result in resumed], ["skipped"] * 4)
        self.assertLess(time.monotonic() - started, 5)

    def test_interrupt_releases_workers_waiting_for_their_turn(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            state = self._state(interrupt_task="task-0", delay=0.2)
            started = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                self._collect(
                    run_dir,
                    state,
                    make_requests(),
                    parallel=4,
                    launch_interval=30,
                )
            elapsed = time.monotonic() - started

            # The other three were waiting 30-90 s for their turn; none launched
            # and none left a sample directory behind.
            self.assertLess(elapsed, 10)
            self.assertEqual(list(state["calls"]), [("task-0", "provider/model")])
            sample_dirs = sorted(
                path.name for path in (run_dir / "samples").glob("*/*")
            )
            self.assertEqual(sample_dirs, ["00000000_task-0"])
            info = json.loads((run_dir / "info.json").read_text())
            self.assertEqual(info["state"], "interrupted")

    def test_interrupt_between_attempts_keeps_the_last_failure(self) -> None:
        for interval in (0.0, 0.1):
            with (
                self.subTest(interval=interval),
                tempfile.TemporaryDirectory() as temporary,
            ):
                run_dir = Path(temporary) / "run"
                # task-0 interrupts at 0.2 s while task-1 (launched by 0.1 s) is
                # still in its failing first attempt; its retry must not start.
                state = self._state(
                    interrupt_task="task-0",
                    delay=0.2,
                    fail_first=True,
                    extra_delay={"task-1": 0.3},
                )
                with self.assertLogs("roller.collector", "WARNING") as logs:
                    with self.assertRaises(KeyboardInterrupt):
                        self._collect(
                            run_dir,
                            state,
                            make_requests()[:2],
                            parallel=2,
                            retries=2,
                            launch_interval=interval,
                        )

                self.assertEqual(state["calls"][("task-1", "provider/model")], 1)
                info = json.loads(
                    next(
                        run_dir.glob("samples/*/00000001_task-1/info.json")
                    ).read_text()
                )
                self.assertEqual([row["attempt"] for row in info["attempts"]], [1])
                self.assertEqual(info["status"], "error")
                output = "\n".join(logs.output)
                self.assertIn("not retrying after attempt 1", output)
                self.assertNotIn("failed; retrying", output)

    def test_collect_launches_again_after_an_interrupted_collect(self) -> None:
        # An interrupt cancels the launch gate for good, so each collect() needs its own.
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(interrupt_task="task-0")
            collector = Collector(
                CollectionConfig(run_dir=Path(temporary) / "run"),
                lambda slot: TimedHarness(state, slot),
            )
            with self.assertRaises(KeyboardInterrupt):
                collector.collect(make_requests()[:1])
            del state["interrupt_task"]
            results = collector.collect(make_requests()[:1])

        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(state["calls"][("task-0", "provider/model")], 2)

    def test_rejects_negative_or_non_finite_intervals(self) -> None:
        for interval in (-1.0, float("inf"), float("nan")):
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    CollectionConfig(run_dir=Path("run"), launch_interval=interval)


class FailingHarness(TimedHarness):
    def run(self, request: RunRequest, output_dir: Path, attempt: int) -> HarnessResult:
        if attempt <= self.state["failures"]:
            with self.state["lock"]:
                self.state.setdefault("starts", []).append((time.monotonic(), attempt))
                self.state.setdefault("timeouts", []).append(request.timeout_seconds)
            return HarnessResult.error_result("transient")
        self.state.setdefault("timeouts", []).append(request.timeout_seconds)
        return super().run(request, output_dir, attempt)


class RetryBackoffTests(unittest.TestCase):
    def _state(self, **extra) -> dict:
        return {
            "lock": threading.Lock(),
            "calls": {},
            "active": 0,
            "max_active": 0,
            **extra,
        }

    def _collect(self, run_dir: Path, state: dict, requests, **config) -> list[dict]:
        return Collector(
            CollectionConfig(run_dir=run_dir, **config),
            lambda slot: FailingHarness(state, slot),
        ).collect(requests)

    def test_wait_doubles_with_each_retry_and_leaves_the_timeout_alone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(failures=2)
            results = self._collect(
                Path(temporary) / "run",
                state,
                make_requests()[:1],
                retries=2,
                retry_backoff=0.15,
            )

        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual([row["attempt"] for row in results[0]["attempts"]], [1, 2, 3])
        starts = [start for start, _ in state["starts"]]
        gaps = [later - earlier for earlier, later in zip(starts, starts[1:])]
        self.assertGreaterEqual(gaps[0], 0.14)
        self.assertGreaterEqual(gaps[1], 0.29)
        self.assertEqual(state["timeouts"], [30, 30, 30])

    def test_without_backoff_retries_start_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = self._state(failures=2)
            started = time.monotonic()
            self._collect(
                Path(temporary) / "run", state, make_requests()[:1], retries=2
            )

        self.assertLess(time.monotonic() - started, 2)

    def test_interrupt_ends_the_wait_and_keeps_the_last_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            # task-1 fails at once and waits 30 s; task-0 interrupts at 0.2 s.
            state = self._state(failures=1, interrupt_task="task-0", delay=0.2)
            requests = make_requests()[:2]
            started = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                Collector(
                    CollectionConfig(
                        run_dir=run_dir, parallel=2, retries=1, retry_backoff=30
                    ),
                    lambda slot, request: (
                        TimedHarness if request.task.id == "task-0" else FailingHarness
                    )(state, slot),
                ).collect(requests)

            self.assertLess(time.monotonic() - started, 10)
            info = json.loads(
                next(run_dir.glob("samples/*/00000001_task-1/info.json")).read_text()
            )
            self.assertEqual([row["attempt"] for row in info["attempts"]], [1])
            self.assertEqual(info["status"], "error")

    def test_rejects_negative_or_non_finite_backoff(self) -> None:
        for backoff in (-1.0, float("inf"), float("nan")):
            with self.subTest(backoff=backoff):
                with self.assertRaises(ValueError):
                    CollectionConfig(run_dir=Path("run"), retry_backoff=backoff)


# The Harness, converter and registry entry in CONTRIBUTING.md, kept next to
# the test that runs them.


@dataclass(frozen=True)
class MyAgentConfig:
    docker_image: str = "roller-myagent:1.0.0"
    keep_thinking: bool = True


class MyAgentHarness(Harness):
    name = "myagent"

    def __init__(self, config, worker_slot):
        self.config, self.worker_slot = config, worker_slot

    def run(self, request, output_dir, attempt):
        started = time.monotonic()
        trace = output_dir / "rollout" / f"myagent.attempt-{attempt}.jsonl"
        trajectory = output_dir / "rollout" / f"actf.attempt-{attempt}.json"
        trace.parent.mkdir(parents=True, exist_ok=True)
        status, error = "ok", None
        try:
            self.launch(request, trace)
        except subprocess.TimeoutExpired:
            status, error = "timeout", f"task exceeded {request.timeout_seconds}s"
        if not trace.is_file():
            return HarnessResult.error_result(
                error or "no native trace", time.monotonic() - started
            )
        keep_thinking = self.config.keep_thinking
        convert_native_trace(self.name, trace, trajectory, keep_thinking=keep_thinking)
        return HarnessResult(
            status=status,
            error=error,
            elapsed_seconds=time.monotonic() - started,
            usage=extract_native_usage(self.name, trace),
            trace_path=str(trace),
            trajectory_path=str(trajectory),
            metadata={
                "raw_trace_schema": "myagent-events/v1",
                "settings": {"keep_thinking": keep_thinking},
            },
        )

    def launch(self, request, trace):
        """Start the agent on request.task.prompts with request.model, stop it
        after request.timeout_seconds, and write its journal to trace."""
        raise NotImplementedError


def read_myagent_events(source):
    lines = source.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def convert_myagent_trace(source, destination, *, keep_thinking=True):
    rows = []
    for event in read_myagent_events(source):
        message = {"role": event["role"], "content": event["content"]}
        if event["role"] == "assistant":
            usage = event.get("usage", {})
            message["content"] = [{"type": "text", "text": event["content"]}]
            message["usage"] = {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
            }
            message["stopReason"] = event.get("finish_reason", "stop")
        rows.append(
            {"type": "message", "timestamp": event["timestamp"], "message": message}
        )
    trajectory = openclaw_events_to_actf(rows, keep_thinking=keep_thinking)
    atomic_write_json(destination, trajectory)
    return trajectory


def extract_myagent_usage(source):
    totals = dict(ZERO_USAGE)
    for event in read_myagent_events(source):
        if event["role"] == "assistant":
            usage = event.get("usage", {})
            totals["request_count"] += 1
            totals["input_tokens"] += usage.get("prompt_tokens", 0)
            totals["output_tokens"] += usage.get("completion_tokens", 0)
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


MYAGENT = HarnessCapabilities(
    "My Agent",
    trace_converter=f"{__name__}:convert_myagent_trace",
    usage_extractor=f"{__name__}:extract_myagent_usage",
)


class ScriptedAgent(MyAgentHarness):
    """Stands in for the agent process: answers each prompt from a script."""

    def launch(self, request, trace):
        events = []
        for turn, prompt in enumerate(request.task.prompts):
            events.append({"role": "user", "content": prompt, "timestamp": 1000 + turn})
            if request.task.id == "slow" and turn:
                trace.write_text(
                    "".join(json.dumps(event) + "\n" for event in events),
                    encoding="utf-8",
                )
                raise subprocess.TimeoutExpired("myagent", request.timeout_seconds)
            events.append(
                {
                    "role": "assistant",
                    "content": f"answer {turn}",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                    "timestamp": 1000 + turn,
                }
            )
        trace.write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )


class ContributorHarnessTests(unittest.TestCase):
    def test_documented_harness_produces_a_complete_sample(self) -> None:
        requests = [
            RunRequest(
                index=index,
                task=Task(id=task_id, prompts=("first", "second"), source_index=index),
                model="provider/model",
                timeout_seconds=30,
            )
            for index, task_id in enumerate(("done", "slow"))
        ]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(HARNESSES, {"myagent": MYAGENT}),
        ):
            run_dir = Path(temporary)
            done, slow = Collector(
                CollectionConfig(run_dir=run_dir),
                lambda slot: ScriptedAgent(MyAgentConfig(), slot),
            ).collect(requests)

            self.assertEqual(done["status"], "ok")
            self.assertEqual(done["harness"], "myagent")
            self.assertEqual(done["trajectory"]["raw_schema"], "myagent-events/v1")
            self.assertEqual(
                done["usage"],
                {**ZERO_USAGE, "input_tokens": 20, "output_tokens": 4}
                | {"total_tokens": 24, "request_count": 2},
            )
            sample = next(run_dir.glob("samples/*/00000000_done"))
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {"trace.jsonl", "trace_ACTF.json", "trace_SFT.json", "info.json"},
            )
            sft = json.loads((sample / "trace_SFT.json").read_text())
            self.assertEqual(
                [(m["role"], m["content"]) for m in sft["messages"][1:]],
                [
                    ("user", "first"),
                    ("assistant", "answer 0"),
                    ("user", "second"),
                    ("assistant", "answer 1"),
                ],
            )

            # A timeout keeps its partial trace and has no training export.
            self.assertEqual(slow["status"], "timeout")
            self.assertEqual(slow["usage"]["request_count"], 1)
            self.assertEqual(slow["trajectory"]["actf"], "trace_ACTF.json")
            self.assertIsNone(slow["trajectory"]["sft"])
            summary = json.loads((run_dir / "info.json").read_text())["summary"]
            self.assertEqual(summary["ok"], 1)
            self.assertEqual(summary["usage"]["total_tokens"], 36)


if __name__ == "__main__":
    unittest.main()
