from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from roller.importer import PI, discover, import_sessions
from roller.pi_session_sft import pi_calls_path
from roller.sft_dataset import export_run
from roller.storage import write_jsonl

WHEN = "2026-11-01T10:00:00.000Z"


def _entry(entry_id, parent, kind, **extra):
    return {
        "type": kind,
        "id": entry_id,
        "parentId": parent,
        "timestamp": WHEN,
        **extra,
    }


def _message(entry_id, parent, role, content, **extra):
    return _entry(
        entry_id,
        parent,
        "message",
        message={"role": role, "content": content, **extra},
    )


def _assistant(entry_id, parent, response, text):
    return _message(
        entry_id,
        parent,
        "assistant",
        [{"type": "text", "text": text}],
        responseId=response,
        stopReason="stop",
        api="openai-completions",
        model="model",
    )


def _call(seq, messages, reply, *, tools=None):
    return {
        "schema_version": "roller.call/v1",
        "protocol": "openai-chat-completions",
        "call_id": f"call-{seq}",
        "request_seq": seq,
        "http_status": 200,
        "output_source": "model",
        "response_capture_status": "complete",
        "execution_status": "completed",
        "context": {
            "model": "model",
            "messages": messages,
            **({"tools": tools} if tools else {}),
        },
        "output": {
            "id": f"res-{seq}",
            "model": "model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
        },
    }


@pytest.fixture
def sample_inputs():
    tool = {"name": "demo", "description": "Tool", "parameters": {"type": "object"}}
    wire_tool = {"type": "function", "function": {**tool, "strict": False}}
    system = {
        "role": "system",
        "content": "",
        "sections": {"base": "Initial policy", "obsolete": "Old"},
        "toolsAdded": [tool],
    }
    records = [
        {
            "type": "session",
            "version": 3,
            "id": "pi-review",
            "timestamp": WHEN,
            "cwd": "/work/demo",
        },
        _entry("s", None, "message", message=system),
        _message("u1", "s", "user", "first prompt"),
        _assistant("a1", "u1", "res-1", "first reply"),
        _entry(
            "s2",
            "a1",
            "message",
            message={
                "role": "system",
                "content": "",
                "sections": {"base": "New policy", "obsolete": None},
                "toolsRemoved": [{"name": "demo"}],
            },
        ),
        _entry("edit", "s2", "context_edit", targetId="u1", replacement=None),
        _message("u2", "edit", "user", "second prompt"),
        _assistant("a2", "u2", "res-2", "second reply"),
        _assistant("side", "u1", "res-3", "sibling"),
        _entry("last", "a2", "session_info", name="Selected"),
    ]
    calls = [
        _call(
            1,
            [
                {"role": "system", "content": "Initial policy\n\nOld"},
                {"role": "user", "content": "first prompt"},
            ],
            "first reply",
            tools=[wire_tool],
        ),
        _call(
            2,
            [
                {"role": "system", "content": "New policy"},
                {"role": "assistant", "content": "first reply"},
                {"role": "user", "content": "second prompt"},
            ],
            "second reply",
        ),
        _call(
            3,
            [
                {"role": "system", "content": "Initial policy\n\nOld"},
                {"role": "user", "content": "first prompt"},
            ],
            "sibling",
            tools=[wire_tool],
        ),
    ]
    return records, calls


def _import(tmp_path: Path, records, calls):
    path, run = tmp_path / "session.jsonl", tmp_path / "run"
    write_jsonl(path, records)
    write_jsonl(pi_calls_path(path), calls)
    sessions, _ = discover([tmp_path])
    assert len(sessions) == 1 and sessions[0].harness == PI
    summary = import_sessions(run, sessions, parallel=1)
    assert summary.failed == [] and summary.new == 1
    (info_path,) = run.glob("samples/*/*/info.json")
    return path, run, info_path.parent, json.loads(info_path.read_bytes()), summary


def test_pi_export_uses_selected_verified_calls_with_per_call_target_masks(
    tmp_path, sample_inputs
):
    records, calls = sample_inputs
    path, run, sample, info, summary = _import(tmp_path, records, calls)
    assert summary.sft == 1
    assert path.read_bytes() == (sample / "trace.jsonl").read_bytes()
    assert not (sample / "trace_SFT.json").exists()
    trajectory = info["trajectory"]
    assert (
        trajectory["tools_source"] == trajectory["system_prompt_source"] == "captured"
    )
    assert "trajectory_conversion" not in info["runtime"]
    segments = trajectory["sft_segments"]
    assert [segment["first_call_id"] for segment in segments] == ["call-1", "call-2"]
    assert segments[1]["boundary_event_id"] == "edit"
    written = export_run(run, tmp_path / "training")
    assert written.records == {"sft.jsonl": 0, "sft_segments.jsonl": 2}
    rows = [
        json.loads(line)
        for line in (tmp_path / "training" / "sft_segments.jsonl")
        .read_bytes()
        .splitlines()
    ]
    assert rows == [
        {
            "messages": [
                *call["context"]["messages"],
                call["output"]["choices"][0]["message"],
            ],
            "tools": call["context"].get("tools", []),
            "target_start_index": len(call["context"]["messages"]),
        }
        for call in calls[:2]
    ]


def test_pi_import_rechecks_evidence_and_removes_stale_sft(tmp_path, sample_inputs):
    records, calls = sample_inputs
    path, run, sample, info, _ = _import(tmp_path, records, calls)
    assert import_sessions(run, discover([path])[0], parallel=1).unchanged == 1

    pi_calls_path(path).unlink()
    summary = import_sessions(run, discover([path])[0], parallel=1)
    assert (summary.updated, summary.sft, summary.failed) == (1, 0, [])
    assert not (sample / "sft_segments").exists()
    assert not (run / "sft_segments.jsonl").exists()
    updated = json.loads((sample / "info.json").read_bytes())
    assert updated["source_index"] == info["source_index"]
    assert (
        "missing captured Pi model Calls"
        in updated["runtime"]["trajectory_conversion"]["error"]
    )

    write_jsonl(pi_calls_path(path), calls)
    summary = import_sessions(run, discover([path])[0], parallel=1)
    assert (summary.updated, summary.sft, summary.failed) == (1, 1, [])
    assert (sample / "sft_segments/0002.json").is_file()


def test_pi_only_discovery_does_not_treat_corrupt_call_evidence_as_a_session(
    tmp_path, sample_inputs
):
    path, run = tmp_path / "session.jsonl", tmp_path / "run"
    records, _ = sample_inputs
    write_jsonl(path, records)
    pi_calls_path(path).write_bytes(b'{"schema_version":"roller.call/v1"')

    sessions, _ = discover([tmp_path], harness=PI)
    assert [session.path for session in sessions] == [path]
    summary = import_sessions(run, sessions, parallel=1)
    assert (summary.new, summary.sft, summary.failed) == (1, 0, [])
    (info_path,) = run.glob("samples/*/*/info.json")
    status = json.loads(info_path.read_bytes())["runtime"]["trajectory_conversion"]
    assert "invalid or unreadable captured Pi model Calls" in status["error"]


@pytest.mark.parametrize(
    "change, reason",
    [
        ("missing-call", "missing or ambiguous captured Call"),
        ("duplicate-call", "missing or ambiguous captured Call"),
        ("another-session", "belongs to another Pi session"),
        ("wire-rewrite", "differs from native Pi replay at message 1 (system)"),
        ("different-target", "differs from the saved Pi assistant reply"),
        ("incomplete", "complete Chat Completions Call is required"),
        ("out-of-order", "captured Call order differs"),
        ("unknown-control", "unsupported request fields: chat_template"),
        ("no-checkpoint", "missing Pi compaction system prompt and tool checkpoint"),
        ("bad-kept-range", "missing Pi compaction first-kept entry"),
        ("unsupported-transform", "unsupported Pi context entry 'branch_summary'"),
        ("ambiguous-native-id", "ambiguous Pi response ID in the saved session tree"),
    ],
)
def test_pi_sft_fails_closed_without_hiding_trace(
    tmp_path, sample_inputs, change, reason
):
    records, calls = deepcopy(sample_inputs)
    second = calls[1]
    if change == "missing-call":
        del calls[1]
    elif change == "duplicate-call":
        calls.append(deepcopy(second))
    elif change == "another-session":
        second["native_identity"] = {"session_id": "wrong"}
    elif change == "wire-rewrite":
        second["context"]["messages"][0]["content"] = "Unrecorded prompt override"
    elif change == "different-target":
        second["output"]["choices"][0]["message"]["content"] = "Not the saved target"
    elif change == "incomplete":
        second["response_capture_status"] = "partial"
    elif change == "out-of-order":
        second["request_seq"] = 1
    elif change == "unknown-control":
        second["context"]["chat_template"] = "Unknown"
    elif change == "no-checkpoint":
        records[5] = _entry(
            "edit", "s2", "compaction", firstKeptEntryId="edit", summary="Summary"
        )
    elif change == "bad-kept-range":
        records[5] = _entry(
            "edit", "s2", "compaction", firstKeptEntryId="side", summary="Summary"
        )
    elif change == "unsupported-transform":
        records[5] = _entry("edit", "s2", "branch_summary", summary="Summary")
    else:
        records[-2]["message"]["responseId"] = "res-2"

    path, run, sample, info, summary = _import(tmp_path, records, calls)
    assert summary.sft == 0
    assert path.read_bytes() == (sample / "trace.jsonl").read_bytes()
    assert info["status"] == "ok" and info["trajectory"]["sft"] is None
    status = info["runtime"]["trajectory_conversion"]
    assert status["status"] == "unavailable" and status["target"] == "sft"
    assert reason in status["error"]
    visible = json.loads((sample / "trace_ACTF.json").read_bytes())
    assert visible["sft_unavailable_reason"] == status["error"]
    assert [step["assistant_content"]["content"] for step in visible["steps"]] == [
        "first reply",
        "second reply",
    ]
    assert (
        not (sample / "sft_segments").exists()
        and not (sample / "trace_SFT.json").exists()
    )
    assert export_run(run, tmp_path / "training").dropped == {
        "conversion_unavailable": 1
    }
