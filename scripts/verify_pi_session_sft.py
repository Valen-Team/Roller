"""Compare Roller CLI SFT exports to the Pi fixture's loopback HTTP inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from roller.viewer.app import RollerRun


def _json(path: Path):
    return json.loads(path.read_bytes())


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _visible_steps(run: Path) -> tuple[dict, list[dict]]:
    viewer = RollerRun(run)
    (task,) = viewer.list_tasks()["items"]
    (rollout,) = task["rollouts"]
    detail = viewer.rollout_detail(rollout["id"])["trajectory"]
    steps = [
        viewer.step_detail(rollout["id"], index)
        for index in range(detail["step_count"])
    ]
    return detail, steps


def verify(root: Path, runs: Path, exports: Path) -> None:
    evidence = _json(root / "reference.json")
    native = Path(evidence["native"])
    assistants = [
        entry["message"]
        for entry in evidence["branch"]
        if entry.get("message", {}).get("role") == "assistant"
    ]
    by_response = {call["output"]["id"]: call for call in evidence["captured"]}
    selected = [by_response[message["responseId"]] for message in assistants]
    assert [call["request_seq"] for call in selected] == [1, 2, 3, 4, 6]
    records = _rows(exports / "positive" / "sft_segments.jsonl")
    assert len(records) == len(selected) == 5
    for record, call in zip(records, selected):
        context = call["context"]
        target = call["output"]["choices"][0]["message"]
        assert record["target_start_index"] == len(context["messages"])
        assert record["messages"] == [*context["messages"], target]
        assert record["tools"] == context["tools"]
    assert [
        row["window_index"]
        for row in _rows(exports / "positive" / "sft_segments_index.jsonl")
    ] == list(range(5))
    assert "sibling" not in json.dumps(records)
    assert records[2]["messages"][-2]["tool_call_id"] == "call_pi_fixture_read"
    assert (
        records[2]["messages"][-2]["content"]
        == "Native tool result from the Pi fixture.\n"
    )
    assert [r["tools"][0]["function"]["name"] for r in records] == ["read"] * 3 + [
        "ls"
    ] * 2
    assert records[0]["messages"][0] != records[3]["messages"][0]
    (compaction,) = [
        entry for entry in evidence["branch"] if entry["type"] == "compaction"
    ]
    summary = records[4]["messages"][1]["content"][0]["text"]
    assert summary.endswith(f"<summary>\n{compaction['summary']}\n</summary>")
    assert "A note was read." in summary
    assert all(
        record["messages"][-1]["content"] != "A note was read." for record in records
    )
    assert records[4]["messages"][2] == {
        "role": "user",
        "content": "kept prompt after edit",
    }
    assert "first prompt before compaction" not in json.dumps(records[4])

    for name, source in [
        ("positive", native),
        ("negative", root / "negative" / "missing-checkpoint.jsonl"),
    ]:
        (sample,) = (runs / name).glob("samples/*/*")
        assert source.read_bytes() == (sample / "trace.jsonl").read_bytes()
        assert not (sample / "trace_SFT.json").exists()
        detail, steps = _visible_steps(runs / name)
        assert [step["assistant"]["content"]["text"] for step in steps] == [
            "first reply",
            "reading note.txt",
            "finished reading note.txt",
            "reply to the original kept prompt",
            "post-compaction reply",
        ]
        assert any(step["user"]["text"] == "kept prompt before edit" for step in steps)
        assert not any(
            step["user"]["text"] == "kept prompt after edit" for step in steps
        )
        if name == "negative":
            assert (
                "missing Pi compaction system prompt and tool checkpoint"
                in detail["sft_unavailable_reason"]
            )
            assert not (sample / "sft_segments").exists()
            assert not (exports / name / "sft_segments.jsonl").exists()
            assert not _rows(exports / name / "sft.jsonl")
        else:
            assert detail["sft_unavailable_reason"] is None
    print("5 selected request inputs and targets match the loopback endpoint in order.")
    print(
        "Both source JSONLs match byte for byte, and both raw histories remain viewable."
    )
    print("Removing the native compaction checkpoint yielded no SFT records.")


if __name__ == "__main__":
    verify(*(Path(arg) for arg in sys.argv[1:]))
