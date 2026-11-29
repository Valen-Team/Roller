"""Compaction windows must follow captured requests, including mid-turn resets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roller.collector import CollectionConfig, Collector
from roller.compaction_parsers import _anthropic_message, _responses_item
from roller.compaction_sft import (
    _assistant_signature,
    _signature_matches,
    build_compaction_segments,
    export_compaction_segments,
    has_main_compaction,
)
from roller.integrity import validate_resumable_sample
from roller.models import HarnessResult, RunRequest, Task
from roller.sft import SFTConversionError, validate_sft_record


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _capture(tmp_path: Path, root: str, calls: list[dict]) -> str:
    relative = "capture/attempt-0001/manifest.json"
    capture = tmp_path / "capture/attempt-0001"
    _write(capture / "calls.jsonl", calls)
    (capture / "manifest.json").write_text(
        json.dumps({"participants": [{"participant_id": root, "role": "root"}]}),
        encoding="utf-8",
    )
    return relative


def _call(
    index: int,
    root: str | None,
    protocol: str,
    context: dict,
    output: dict | None,
    *,
    status: str = "available",
) -> dict:
    return {
        "call_id": f"call-{index}",
        "request_seq": index,
        "participant_id": root,
        "protocol": protocol,
        "context": context,
        "output": output,
        "export_status": status,
        "started_at": f"2026-10-15T00:00:{index:02d}Z",
    }


def _actf(path: Path, *assistants: str | dict) -> None:
    (path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "assistant_content": {"content": answer, "tool_calls": []}
                        if isinstance(answer, str)
                        else answer
                    }
                    for answer in assistants
                ]
            }
        ),
        encoding="utf-8",
    )


def test_empty_responses_reasoning_is_not_prompt_content() -> None:
    assert (
        _responses_item(
            {
                "type": "reasoning",
                "summary": [],
                "content": None,
                "encrypted_content": None,
            }
        )
        == []
    )
    with pytest.raises(SFTConversionError, match="reasoning item"):
        _responses_item({"type": "reasoning", "encrypted_content": "opaque"})


def test_codex_custom_tool_signatures_match_exact_input() -> None:
    native = {
        "content": "",
        "tool_calls": [
            {
                "native_type": "custom_tool_call",
                "name": "exec",
                "input": "echo hi",
                "arguments": {"input": "echo hi"},
            }
        ],
    }
    normalized = {
        "content": "",
        "tool_calls": [
            {"type": "custom", "custom": {"name": "exec", "input": "echo hi"}}
        ],
    }
    assert _assistant_signature(native) == _assistant_signature(normalized)
    normalized["tool_calls"][0]["custom"]["input"] = "echo bye"
    assert _assistant_signature(native) != _assistant_signature(normalized)


def test_harness_filled_tool_default_still_binds_to_its_step() -> None:
    """Claude Code records Edit with replace_all=false the model never sent."""
    sent = {
        "content": "edit",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "Edit",
                    "arguments": {"file_path": "a.py", "new_string": "b"},
                },
            }
        ],
    }
    native = {
        "content": "edit",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "Edit",
                    "arguments": {
                        "file_path": "a.py",
                        "new_string": "b",
                        "replace_all": False,
                    },
                },
            }
        ],
    }
    assert _signature_matches(_assistant_signature(sent), _assistant_signature(native))
    # A value the model did send still has to agree.
    sent["tool_calls"][0]["function"]["arguments"]["replace_all"] = True
    assert not _signature_matches(
        _assistant_signature(sent), _assistant_signature(native)
    )
    # An argument only the Call carries is still an unbound Call.
    sent["tool_calls"][0]["function"]["arguments"] = {
        "file_path": "a.py",
        "new_string": "b",
        "extra": 1,
    }
    assert not _signature_matches(
        _assistant_signature(sent), _assistant_signature(native)
    )
    # Text, tool name and tool count keep comparing exactly.
    other = {
        "content": "edit",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "Write",
                    "arguments": {"file_path": "a.py", "new_string": "b"},
                },
            }
        ],
    }
    assert not _signature_matches(
        _assistant_signature(other), _assistant_signature(native)
    )
    assert not _signature_matches(
        _assistant_signature({"content": "other", "tool_calls": []}),
        _assistant_signature({"content": "edit", "tool_calls": []}),
    )


def test_claude_tool_default_does_not_block_compaction_export(tmp_path: Path) -> None:
    root = "root:session"
    native_edit = {
        "content": "edit",
        "tool_calls": [
            {
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "Edit",
                    "arguments": {"path": "a.py", "replace_all": False},
                },
            }
        ],
    }
    _actf(tmp_path, native_edit, "ANSWER")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:03Z",
                "isSidechain": False,
            },
        ],
    )
    before = {
        "model": "claude",
        "system": "before",
        "tools": [],
        "messages": [{"role": "user", "content": "task"}],
    }
    after = {
        "model": "claude",
        "system": "after",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "user", "content": "go on"},
        ],
    }
    calls = [
        # The wire response omits replace_all; the native step records it.
        _call(
            1,
            root,
            "anthropic-messages",
            before,
            {
                "content": [
                    {"type": "text", "text": "edit"},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "Edit",
                        "input": {"path": "a.py"},
                    },
                ]
            },
        ),
        _call(
            4,
            root,
            "anthropic-messages",
            after,
            {"content": [{"type": "text", "text": "ANSWER"}]},
        ),
    ]
    manifest = _capture(tmp_path, root, calls)
    segments = export_compaction_segments(tmp_path, "claude-code", manifest)
    assert len(segments) == 2
    record = json.loads((tmp_path / segments[0]["path"]).read_text())
    validate_sft_record(record)
    # The exported target keeps what the model actually sent, not the default.
    arguments = json.loads(
        record["messages"][-1]["tool_calls"][0]["function"]["arguments"]
    )
    assert arguments == {"path": "a.py"}


def _replay_window(tmp_path: Path, replayed_input: dict) -> list[dict]:
    """One window after a boundary whose first target is replayed in the next prompt."""
    root = "root:session"
    native_edit = {
        "content": "edit",
        "tool_calls": [
            {
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "Edit",
                    "arguments": {"replace_all": False, "path": "a.py"},
                },
            }
        ],
    }
    _actf(tmp_path, "ACK", native_edit, "ANSWER")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:03Z",
                "isSidechain": False,
            },
        ],
    )
    before = {
        "model": "claude",
        "system": "s",
        "tools": [],
        "messages": [{"role": "user", "content": "task"}],
    }
    after = {
        "model": "claude",
        "system": "s",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "user", "content": "go on"},
        ],
    }
    later = {
        "model": "claude",
        "system": "s",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "user", "content": "go on"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "edit"},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "Edit",
                        "input": replayed_input,
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}
                ],
            },
        ],
    }
    calls = [
        _call(
            1,
            root,
            "anthropic-messages",
            before,
            {"content": [{"type": "text", "text": "ACK"}]},
        ),
        # The model sent neither replace_all nor the Harness's key order.
        _call(
            4,
            root,
            "anthropic-messages",
            after,
            {
                "content": [
                    {"type": "text", "text": "edit"},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "Edit",
                        "input": {"path": "a.py"},
                    },
                ]
            },
        ),
        _call(
            5,
            root,
            "anthropic-messages",
            later,
            {"content": [{"type": "text", "text": "ANSWER"}]},
        ),
    ]
    manifest = _capture(tmp_path, root, calls)
    return [
        record
        for _, record in build_compaction_segments(tmp_path, "claude-code", manifest)
    ]


def test_replayed_tool_arguments_do_not_split_a_window(tmp_path: Path) -> None:
    records = _replay_window(tmp_path, {"replace_all": False, "path": "a.py"})
    assert len(records) == 2
    window = records[1]
    targets = [
        item
        for item in window["messages"][window["target_start_index"] :]
        if item["role"] == "assistant"
    ]
    assert [item["content"] for item in targets] == ["edit", "ANSWER"]
    # A continued window keeps the newest prompt, so an earlier target carries
    # the replayed arguments, as it already did for replayed tool-call IDs.
    assert json.loads(targets[0]["tool_calls"][0]["function"]["arguments"]) == {
        "replace_all": False,
        "path": "a.py",
    }


def test_rewritten_tool_argument_still_splits_a_window(tmp_path: Path) -> None:
    records = _replay_window(tmp_path, {"replace_all": False, "path": "other.py"})
    assert len(records) == 3


def test_terminal_openclaw_compaction_keeps_linear_export(tmp_path: Path) -> None:
    _actf(tmp_path, "DONE")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compaction",
                "id": "terminal",
                "summary": "",
                "timestamp": "2026-10-15T00:00:05Z",
            }
        ],
    )
    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(
                1,
                "root",
                "openai-chat-completions",
                {"messages": [{"role": "user", "content": "task"}], "tools": []},
                {"choices": [{"message": {"role": "assistant", "content": "DONE"}}]},
            ),
            _call(
                4,
                "root",
                "openai-chat-completions",
                {"messages": [{"role": "user", "content": "summarize"}], "tools": []},
                {"choices": [{"message": {"role": "assistant", "content": ""}}]},
            ),
        ],
    )
    assert build_compaction_segments(tmp_path, "openclaw", manifest) == []


def test_linear_sample_does_not_require_root_capture_identity(tmp_path: Path) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(
                1,
                "root",
                "openai-chat-completions",
                {"messages": [{"role": "user", "content": "task"}], "tools": []},
                {"choices": [{"message": {"role": "assistant", "content": "DONE"}}]},
            ),
        ],
    )
    (tmp_path / manifest).write_text(json.dumps({"participants": []}), encoding="utf-8")
    assert build_compaction_segments(tmp_path, "openclaw", manifest) == []


def test_opencode_untagged_task_request_is_not_exported_as_main(tmp_path: Path) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "session_export",
                "data": {
                    "info": {"id": "root"},
                    "messages": [{"parts": [{"type": "tool", "tool": "task"}]}],
                },
            },
            {
                "type": "request",
                "native_session_id": None,
                "body": {"messages": [{"role": "user", "content": "task"}]},
            },
        ],
    )
    manifest = _capture(tmp_path, "root", [])
    with pytest.raises(SFTConversionError, match="unique main-session identity"):
        build_compaction_segments(tmp_path, "opencode", manifest)


def test_claude_preserved_assistant_is_prompt_not_target(tmp_path: Path) -> None:
    root = "root:session"
    _actf(tmp_path, "EARLIER_ACK", "ANSWER")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:03Z",
                "isSidechain": False,
            },
        ],
    )
    old = {
        "model": "claude",
        "system": "before",
        "tools": [],
        "messages": [{"role": "user", "content": "task"}],
    }
    resumed = {
        "model": "claude",
        "system": "after",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "EARLIER_ACK"},
            {"role": "user", "content": "final question"},
        ],
    }
    calls = [
        _call(
            1,
            root,
            "anthropic-messages",
            old,
            {"content": [{"type": "text", "text": "EARLIER_ACK"}]},
        ),
        _call(
            2,
            None,
            "anthropic-messages",
            old,
            {"content": [{"type": "text", "text": "summary"}]},
            status="unavailable",
        ),
        _call(
            4,
            root,
            "anthropic-messages",
            resumed,
            {"content": [{"type": "text", "text": "ANSWER"}]},
        ),
    ]
    manifest = _capture(tmp_path, root, calls)
    segments = export_compaction_segments(tmp_path, "claude-code", manifest)
    assert len(segments) == 2
    assert [item["path"] for item in segments] == [
        "sft_segments/0001.json",
        "sft_segments/0002.json",
    ]
    record = json.loads((tmp_path / segments[1]["path"]).read_text())
    validate_sft_record(record)
    assert record["target_start_index"] == 4
    assert record["messages"][2]["content"] == "EARLIER_ACK"
    assert record["messages"][4]["content"] == "ANSWER"
    assert segments[1]["boundary_event_id"] == "boundary-1"
    trajectory = json.loads((tmp_path / "trace_ACTF.json").read_text())
    trajectory["sft_unavailable_reason"] = "unrelated ACTF data loss"
    (tmp_path / "trace_ACTF.json").write_text(json.dumps(trajectory), encoding="utf-8")
    with pytest.raises(SFTConversionError, match="unrelated ACTF data loss"):
        build_compaction_segments(tmp_path, "claude-code", manifest)


def test_claude_compacts_during_one_user_tool_turn(tmp_path: Path) -> None:
    root = "root:session"
    _actf(
        tmp_path,
        {"content": "", "tool_calls": [{"name": "Read", "arguments": {"path": "a"}}]},
        "done",
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:02Z",
                "isSidechain": False,
                "compactMetadata": {"trigger": "manual"},
            },
        ],
    )
    tool = {"name": "Read", "input_schema": {"type": "object"}}
    first = {
        "system": "system",
        "tools": [tool],
        "messages": [{"role": "user", "content": "read the file"}],
    }
    last = {
        "system": "system",
        "tools": [tool],
        "messages": [
            {"role": "user", "content": "compacted task summary"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tool-1",
                        "name": "Read",
                        "input": {"path": "a"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tool-1",
                        "content": "file contents",
                    }
                ],
            },
        ],
    }
    manifest = _capture(
        tmp_path,
        root,
        [
            _call(
                1,
                root,
                "anthropic-messages",
                first,
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tool-1",
                            "name": "Read",
                            "input": {"path": "a"},
                        }
                    ]
                },
            ),
            _call(
                3,
                root,
                "anthropic-messages",
                last,
                {"content": [{"type": "text", "text": "done"}]},
            ),
        ],
    )
    _, resumed = build_compaction_segments(tmp_path, "claude-code", manifest)
    metadata, record = resumed
    assert metadata["first_call_id"] == "call-3"
    assert [m["role"] for m in record["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert record["target_start_index"] == 4
    assert record["messages"][3]["tool_call_id"] == "tool-1"


def test_claude_manual_compaction_preserves_injected_system_messages(
    tmp_path: Path,
) -> None:
    _actf(tmp_path, "recent answer", "done")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "manual-boundary",
                "timestamp": "2026-10-15T00:00:03Z",
            }
        ],
    )
    before = {
        "system": [{"type": "text", "text": "base instructions"}],
        "tools": [],
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "system", "content": "injected instructions"},
        ],
    }
    after = {
        "system": before["system"],
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "recent answer"},
            {"role": "user", "content": "continue"},
            {"role": "system", "content": "post-compaction instructions"},
        ],
    }
    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(
                1,
                "root",
                "anthropic-messages",
                before,
                {"content": [{"type": "text", "text": "recent answer"}]},
            ),
            _call(
                4,
                "root",
                "anthropic-messages",
                after,
                {"content": [{"type": "text", "text": "done"}]},
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "claude-code", manifest)
    assert len(segments) == 2
    record = segments[1][1]
    assert [message["role"] for message in record["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
        "system",
        "assistant",
    ]
    assert record["target_start_index"] == 5
    assert record["messages"][4]["content"] == "post-compaction instructions"


def test_codex_summary_call_is_not_a_training_target(tmp_path: Path) -> None:
    root = "thread:root"
    _actf(tmp_path, "ack", "done")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:03Z",
                "payload": {"window_id": "window-2", "message": "Prefix:\nsummary"},
            },
        ],
    )

    def response(value: str) -> dict:
        return {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": value}],
                }
            ]
        }

    before = {
        "instructions": "system",
        "tools": [],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "task"}],
            }
        ],
    }
    compact_request = {
        **before,
        "input": [
            *before["input"],
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "CONTEXT CHECKPOINT COMPACTION"}
                ],
            },
        ],
    }
    after = {
        **before,
        "input": [
            *before["input"],
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Prefix:\nsummary"}],
            },
        ],
    }
    calls = [
        _call(1, root, "openai-responses", before, response("ack")),
        _call(2, root, "openai-responses", compact_request, response("summary")),
        _call(4, root, "openai-responses", after, response("done")),
    ]
    manifest = _capture(tmp_path, root, calls)
    segments = build_compaction_segments(tmp_path, "codex", manifest)
    assert [(item["first_call_id"], item["last_call_id"]) for item, _ in segments] == [
        ("call-1", "call-1"),
        ("call-4", "call-4"),
    ]
    assert "summary" not in [
        message["content"]
        for _, record in segments
        for message in record["messages"]
        if message["role"] == "assistant"
    ]

    # A summary Call is skipped only on native evidence: its exact text.
    calls[1]["output"] = response("a different summary")
    manifest = _capture(tmp_path, root, calls)
    with pytest.raises(SFTConversionError, match="matches neither"):
        build_compaction_segments(tmp_path, "codex", manifest)
    calls[1]["export_status"] = "unavailable"
    manifest = _capture(tmp_path, root, calls)
    with pytest.raises(SFTConversionError, match="incomplete"):
        build_compaction_segments(tmp_path, "codex", manifest)


def test_main_reply_quoted_by_summary_still_binds_to_its_step(tmp_path: Path) -> None:
    """OpenClaw summaries often quote the final answer that preceded them."""
    _actf(tmp_path, "CEDAR-2093", "DONE")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compaction",
                "id": "boundary",
                "timestamp": "2026-10-15T00:00:04Z",
                "summary": "## Goal\nfound CEDAR-2093",
            }
        ],
    )

    def call(index: int, prompt: str, answer: str) -> dict:
        return _call(
            index,
            "session:roller",
            "openai-chat-completions",
            {"messages": [{"role": "user", "content": prompt}], "tools": []},
            {"choices": [{"message": {"role": "assistant", "content": answer}}]},
        )

    manifest = _capture(
        tmp_path,
        "session:roller",
        [
            call(1, "task", "CEDAR-2093"),
            call(2, "summarize history", "## Goal"),
            call(3, "summarize turn prefix", "found CEDAR-2093"),
            call(5, "summary then continue", "DONE"),
        ],
    )
    segments = build_compaction_segments(tmp_path, "openclaw", manifest)
    assert [(item["first_call_id"], item["last_call_id"]) for item, _ in segments] == [
        ("call-1", "call-1"),
        ("call-5", "call-5"),
    ]


def test_codex_unattributed_summary_does_not_require_text_matching(
    tmp_path: Path,
) -> None:
    _actf(tmp_path, "ACK", "DONE")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:03Z",
                "payload": {"window_id": "window-2", "message": "summary"},
            }
        ],
    )

    def call(
        index: int, owner: str | None, answer: str, status: str = "available"
    ) -> dict:
        return _call(
            index,
            owner,
            "openai-responses",
            {
                "instructions": "s",
                "tools": [],
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "summary" if index > 1 else "task",
                            }
                        ],
                    }
                ],
            },
            {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": answer}],
                    }
                ]
            },
            status=status,
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(1, "root", "ACK"),
            call(2, None, "summary", "unavailable"),
            call(4, "root", "DONE"),
        ],
    )
    segments = build_compaction_segments(tmp_path, "codex", manifest)
    assert len(segments) == 2
    assert segments[1][1]["messages"][-1]["content"] == "DONE"


def test_codex_text_and_tool_items_are_one_assistant_target(tmp_path: Path) -> None:
    _actf(
        tmp_path,
        "ACK",
        {
            "content": "Reading now",
            "tool_calls": [{"name": "read", "arguments": {"path": "a"}}],
        },
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:03Z",
                "payload": {"window_id": "w"},
            }
        ],
    )

    def response(text: str, *, tool: bool = False) -> dict:
        blocks = (
            [
                {"type": "output_text", "text": "Reading "},
                {"type": "output_text", "text": "now"},
            ]
            if tool
            else [{"type": "output_text", "text": text}]
        )
        output = [{"type": "message", "role": "assistant", "content": blocks}]
        if tool:
            output.append(
                {
                    "type": "function_call",
                    "call_id": "tool-1",
                    "name": "read",
                    "arguments": '{"path":"a"}',
                }
            )
        return {"output": output}

    def prompt(text: str) -> dict:
        return {
            "instructions": "s",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }
            ],
            "tools": [],
        }

    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(1, "root", "openai-responses", prompt("task"), response("ACK")),
            _call(
                4,
                "root",
                "openai-responses",
                prompt("summary"),
                response("Reading now", tool=True),
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "codex", manifest)
    assert len(segments) == 2
    target = segments[1][1]["messages"][-1]
    assert target["role"] == "assistant"
    assert target["content"] == "Reading now"
    assert len(target["tool_calls"]) == 1
    assert target["tool_calls"][0]["id"] == "tool-1"

    _actf(
        tmp_path,
        "ACK",
        {
            "content": "Reading now",
            "tool_calls": [{"name": "read", "arguments": {"path": "wrong"}}],
        },
    )
    with pytest.raises(SFTConversionError, match="matches neither"):
        build_compaction_segments(tmp_path, "codex", manifest)


def test_codex_replayed_response_items_continue_one_window(tmp_path: Path) -> None:
    _actf(
        tmp_path,
        {
            "content": "Reading",
            "tool_calls": [{"name": "read", "arguments": {"path": "a"}}],
        },
        "DONE",
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:01Z",
                "payload": {"window_id": "w"},
            }
        ],
    )
    user = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "summary"}],
    }
    text = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Reading"}],
    }
    tool = {
        "type": "function_call",
        "call_id": "tool-1",
        "name": "read",
        "arguments": '{"path":"a"}',
    }
    reasoning = {
        "type": "reasoning",
        "summary": [],
        "content": None,
        "encrypted_content": None,
    }

    def call(index: int, items: list[dict], output: list[dict]) -> dict:
        return _call(
            index,
            "root",
            "openai-responses",
            {"instructions": "s", "tools": [], "input": items},
            {"output": output},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(2, [user], [reasoning, text, tool]),
            call(
                3,
                [
                    user,
                    reasoning,
                    text,
                    tool,
                    {
                        "type": "function_call_output",
                        "call_id": "tool-1",
                        "output": "data",
                    },
                ],
                [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "DONE"}],
                    }
                ],
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "codex", manifest)
    assert [(item["first_call_id"], item["last_call_id"]) for item, _ in segments] == [
        ("call-2", "call-3")
    ]
    assert [message["role"] for message in segments[0][1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_replayed_tool_call_ids_do_not_split_a_window(tmp_path: Path) -> None:
    """OpenClaw may rewrite tool-call IDs when it replays history."""
    _actf(
        tmp_path,
        {"content": "", "tool_calls": [{"name": "read", "arguments": {"path": "a"}}]},
        "DONE",
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compaction",
                "id": "boundary",
                "timestamp": "2026-10-15T00:00:01Z",
                "summary": "summary",
            }
        ],
    )

    def tool_call(identifier: str) -> dict:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": identifier,
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "a"}'},
                }
            ],
        }

    def call(index: int, messages: list[dict], output: dict) -> dict:
        return _call(
            index,
            "root",
            "openai-chat-completions",
            {"messages": messages, "tools": []},
            {"choices": [{"message": output}]},
        )

    prompt = [{"role": "user", "content": "summary"}]
    manifest = _capture(
        tmp_path,
        "root",
        [
            call(2, prompt, tool_call("toolu_01")),
            call(
                3,
                [
                    *prompt,
                    tool_call("toolu01"),
                    {"role": "tool", "tool_call_id": "toolu01", "content": "data"},
                ],
                {"role": "assistant", "content": "DONE"},
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "openclaw", manifest)
    assert len(segments) == 1
    messages = segments[0][1]["messages"]
    assert (
        messages[1]["tool_calls"][0]["id"] == messages[2]["tool_call_id"] == "toolu01"
    )


def test_no_keep_thinking_clears_replayed_prompt_reasoning(tmp_path: Path) -> None:
    _actf(
        tmp_path,
        {
            "content": "",
            "reasoning_content": "",
            "tool_calls": [{"name": "Read", "arguments": {"p": "a"}}],
        },
        "DONE",
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "b",
                "timestamp": "2026-10-15T00:00:01Z",
            }
        ],
    )
    use = [
        {"type": "thinking", "thinking": "private"},
        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"p": "a"}},
    ]

    def call(index: int, messages: list[dict], output: list[dict]) -> dict:
        return _call(
            index,
            "root",
            "anthropic-messages",
            {"system": "s", "messages": messages, "tools": []},
            {"content": output},
        )

    prompt = [{"role": "user", "content": "summary"}]
    manifest = _capture(
        tmp_path,
        "root",
        [
            call(2, prompt, use),
            call(
                3,
                [
                    *prompt,
                    {"role": "assistant", "content": use},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": "data",
                            }
                        ],
                    },
                ],
                [{"type": "text", "text": "DONE"}],
            ),
        ],
    )
    segments = build_compaction_segments(
        tmp_path, "claude-code", manifest, keep_thinking=False
    )
    assert len(segments) == 1
    assert "private" not in json.dumps(segments)


@pytest.mark.parametrize("retained_reasoning", ["Inspect file.", ""])
def test_codex_segment_preserves_actf_reasoning_retention(
    tmp_path: Path,
    retained_reasoning: str,
) -> None:
    _actf(
        tmp_path,
        "ACK",
        {"content": "DONE", "reasoning_content": retained_reasoning, "tool_calls": []},
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:03Z",
                "payload": {"window_id": "w"},
            }
        ],
    )

    def call(index: int, prompt: str, answer: str, *, reasoning: bool = False) -> dict:
        output = (
            [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Inspect file."}],
                }
            ]
            if reasoning
            else []
        )
        output.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": answer}],
            }
        )
        return _call(
            index,
            "root",
            "openai-responses",
            {
                "instructions": "s",
                "tools": [],
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
            },
            {"output": output},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [call(1, "task", "ACK"), call(4, "summary", "DONE", reasoning=True)],
    )
    segments = build_compaction_segments(tmp_path, "codex", manifest)
    assert segments[1][1]["messages"][-1]["reasoning_content"] == retained_reasoning


def test_incomplete_main_call_blocks_export(tmp_path: Path) -> None:
    root = "root:session"
    _actf(tmp_path, "answer")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "b",
                "timestamp": "2026-10-15T00:00:02Z",
            }
        ],
    )
    manifest = _capture(
        tmp_path,
        root,
        [
            _call(
                3,
                root,
                "anthropic-messages",
                {
                    "system": "s",
                    "messages": [{"role": "user", "content": "summary"}],
                    "tools": [],
                },
                None,
                status="unavailable",
            )
        ],
    )
    with pytest.raises(SFTConversionError, match="incomplete"):
        build_compaction_segments(tmp_path, "claude-code", manifest)


@pytest.mark.parametrize("root_ids", [[], ["root-a", "root-b"]])
def test_compaction_rejects_ambiguous_root_participants(
    tmp_path: Path,
    root_ids: list[str],
) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary",
                "timestamp": "2026-10-15T00:00:02Z",
            }
        ],
    )
    manifest = _capture(
        tmp_path,
        "root-a",
        [
            _call(
                3,
                "root-a",
                "anthropic-messages",
                {
                    "system": "s",
                    "messages": [{"role": "user", "content": "summary"}],
                    "tools": [],
                },
                {"content": [{"type": "text", "text": "answer"}]},
            )
        ],
    )
    manifest_path = tmp_path / manifest
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["participants"] = [
        {"participant_id": root, "role": "root"} for root in root_ids
    ]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SFTConversionError, match="one observed root participant"):
        build_compaction_segments(tmp_path, "claude-code", manifest)


def test_unverified_assistant_in_later_request_is_not_trained(tmp_path: Path) -> None:
    root = "root:session"
    _actf(tmp_path, "one", "two")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "b",
                "timestamp": "2026-10-15T00:00:03Z",
            }
        ],
    )
    first = {
        "system": "s",
        "tools": [],
        "messages": [{"role": "user", "content": "summary"}],
    }
    next_request = {
        **first,
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": "one"},
            {"role": "assistant", "content": "injected without Call"},
            {"role": "user", "content": "continue"},
        ],
    }
    manifest = _capture(
        tmp_path,
        root,
        [
            _call(
                4,
                root,
                "anthropic-messages",
                first,
                {"content": [{"type": "text", "text": "one"}]},
            ),
            _call(
                5,
                root,
                "anthropic-messages",
                next_request,
                {"content": [{"type": "text", "text": "two"}]},
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "claude-code", manifest)
    assert len(segments) == 2
    assert segments[1][1]["target_start_index"] == 5
    assert segments[1][1]["messages"][3]["content"] == "injected without Call"


@pytest.mark.parametrize(
    "harness", ["openclaw", "opencode", "hermes", "deepseek", "pi"]
)
def test_chat_harness_context_rewrite_exports_actual_windows(
    tmp_path: Path, harness: str
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "assistant_content": {
                            "content": "",
                            "tool_calls": [
                                {"name": "read", "arguments": {"path": "a"}}
                            ],
                        }
                    },
                    {
                        "assistant_content": {
                            "content": "intermediate",
                            "tool_calls": [],
                        }
                    },
                    {
                        "assistant_content": {
                            "content": "final answer",
                            "tool_calls": [],
                        }
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    tool = {
        "type": "function",
        "function": {"name": "read", "parameters": {"type": "object"}},
    }
    first = {
        "messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "read the file"},
        ],
        "tools": [tool],
    }
    second = {
        "messages": [
            *first["messages"],
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"a"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tool-1", "content": "old file"},
        ],
        "tools": [tool],
    }
    resumed = {
        "messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "compacted summary"},
            {"role": "user", "content": "finish the task"},
        ],
        "tools": [tool],
    }

    def answer(content: str, tool_calls: list[dict] | None = None) -> dict:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls or [],
                    }
                }
            ]
        }

    calls = [
        _call(
            1,
            "root",
            "openai-chat-completions",
            first,
            answer("", second["messages"][2]["tool_calls"]),
        ),
        _call(2, "root", "openai-chat-completions", second, answer("intermediate")),
        _call(3, "child", "openai-chat-completions", first, answer("child result")),
        _call(4, "root", "openai-chat-completions", resumed, answer("final answer")),
    ]
    manifest = _capture(tmp_path, "root", calls)
    segments = build_compaction_segments(tmp_path, harness, manifest)
    assert len(segments) == 2
    assert segments[0][1]["messages"][2]["tool_calls"][0]["id"] == "tool-1"
    assert segments[1][1]["target_start_index"] == 3
    assert [message["content"] for message in segments[1][1]["messages"]] == [
        "instructions",
        "compacted summary",
        "finish the task",
        "final answer",
    ]
    assert segments[1][0]["boundary_event_id"] is None


def test_tool_schema_change_starts_a_new_window(tmp_path: Path) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    _actf(tmp_path, "ACK", "DONE")
    before = {"messages": [{"role": "user", "content": "task"}], "tools": []}
    after = {
        "messages": [
            *before["messages"],
            {"role": "assistant", "content": "ACK"},
            {"role": "user", "content": "continue"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "read", "parameters": {"type": "object"}},
            }
        ],
    }

    def output(answer: str) -> dict:
        return {"choices": [{"message": {"role": "assistant", "content": answer}}]}

    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(1, "root", "openai-chat-completions", before, output("ACK")),
            _call(2, "root", "openai-chat-completions", after, output("DONE")),
        ],
    )
    segments = build_compaction_segments(tmp_path, "hermes", manifest)
    assert len(segments) == 2
    assert segments[1][0]["boundary_source"] == "observed_context_change"
    assert segments[1][0]["window_break"] == {"reason": "tools_changed"}
    assert segments[1][1]["tools"] == after["tools"]


@pytest.mark.parametrize(
    "extra,following",
    [
        ("internal summary", "internal summary and next question"),
        ("a", "take next action"),
    ],
)
def test_chat_unbound_root_call_is_rejected_even_if_text_reappears(
    tmp_path: Path,
    extra: str,
    following: str,
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "compaction"}])
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"assistant_content": {"content": "ACK", "tool_calls": []}},
                    {
                        "assistant_content": {
                            "content": "final answer",
                            "tool_calls": [],
                        }
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    def call(index: int, prompt: str, output: str) -> dict:
        return _call(
            index,
            "root",
            "openai-chat-completions",
            {"messages": [{"role": "user", "content": prompt}], "tools": []},
            {"choices": [{"message": {"role": "assistant", "content": output}}]},
        )

    calls = [
        call(1, "original task", "ACK"),
        call(2, "Summarize the original task", extra),
        call(3, following, "final answer"),
    ]
    manifest = _capture(tmp_path, "root", calls)
    with pytest.raises(SFTConversionError, match="one-to-one"):
        build_compaction_segments(tmp_path, "openclaw", manifest)


def test_openclaw_unbound_synthetic_reply_is_rejected(tmp_path: Path) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compaction",
                "id": "boundary",
                "timestamp": "2026-10-15T00:00:03Z",
                "summary": "saved summary",
            },
            {
                "type": "message",
                "parentId": "boundary",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Context overflow"}],
                },
            },
        ],
    )
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"assistant_content": {"content": "ACK", "tool_calls": []}},
                    {
                        "assistant_content": {
                            "content": "Context overflow",
                            "tool_calls": [],
                        }
                    },
                    {"assistant_content": {"content": "DONE", "tool_calls": []}},
                ]
            }
        ),
        encoding="utf-8",
    )

    def answer(identifier: str, content: str) -> dict:
        return {
            "id": identifier,
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }

    calls = [
        _call(
            1,
            "root",
            "openai-chat-completions",
            {"messages": [{"role": "user", "content": "task"}], "tools": []},
            answer("first", "ACK"),
        ),
        _call(
            2,
            None,
            "openai-chat-completions",
            {"messages": [{"role": "user", "content": "summarize"}], "tools": []},
            answer("summary", "saved summary"),
            status="unavailable",
        ),
        _call(
            4,
            "root",
            "openai-chat-completions",
            {
                "messages": [
                    {"role": "user", "content": "saved summary"},
                    {"role": "assistant", "content": "ACKContext overflow"},
                    {"role": "user", "content": "continue"},
                ],
                "tools": [],
            },
            answer("last", "DONE"),
        ),
    ]
    calls[1].update(response_capture_status="complete", execution_status="completed")
    manifest = _capture(tmp_path, "root", calls)
    with pytest.raises(SFTConversionError, match="one-to-one"):
        build_compaction_segments(tmp_path, "openclaw", manifest)


def test_openclaw_unattributed_summary_without_synthetic_reply_exports(
    tmp_path: Path,
) -> None:
    _actf(tmp_path, "ACK", "DONE")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "compaction",
                "id": "boundary",
                "timestamp": "2026-10-15T00:00:03Z",
                "summary": "saved summary",
            }
        ],
    )

    def call(
        index: int,
        owner: str | None,
        prompt: str,
        answer: str,
        status: str = "available",
    ) -> dict:
        return _call(
            index,
            owner,
            "openai-chat-completions",
            {"messages": [{"role": "user", "content": prompt}], "tools": []},
            {"choices": [{"message": {"role": "assistant", "content": answer}}]},
            status=status,
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(1, "root", "task", "ACK"),
            call(2, None, "summarize", "saved summary", "unavailable"),
            call(4, "root", "saved summary then continue", "DONE"),
        ],
    )
    segments = build_compaction_segments(tmp_path, "openclaw", manifest)
    assert len(segments) == 2
    assert segments[1][0]["boundary_source"] == "native_boundary"


def test_unmatched_main_reply_in_assistant_history_is_not_called_a_summary(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "compaction"}])
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"assistant_content": {"content": "ACK", "tool_calls": []}},
                    {"assistant_content": {"content": "DONE", "tool_calls": []}},
                ]
            }
        ),
        encoding="utf-8",
    )

    def call(index: int, messages: list[dict], answer: str) -> dict:
        return _call(
            index,
            "root",
            "openai-chat-completions",
            {"messages": messages, "tools": []},
            {"choices": [{"message": {"role": "assistant", "content": answer}}]},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(1, [{"role": "user", "content": "task"}], "ACK"),
            call(
                2,
                [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "ACK"},
                ],
                "omitted main reply",
            ),
            call(
                3,
                [
                    {"role": "user", "content": "summary"},
                    {"role": "assistant", "content": "omitted main reply"},
                    {"role": "user", "content": "continue"},
                ],
                "DONE",
            ),
        ],
    )
    with pytest.raises(SFTConversionError, match="one-to-one"):
        build_compaction_segments(tmp_path, "openclaw", manifest)


def test_unbound_auxiliary_call_cannot_be_ignored_without_a_native_boundary(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"assistant_content": {"content": "ACK", "tool_calls": []}},
                    {"assistant_content": {"content": "DONE", "tool_calls": []}},
                ]
            }
        ),
        encoding="utf-8",
    )

    def call(index: int, messages: list[dict], answer: str) -> dict:
        return _call(
            index,
            "root",
            "openai-chat-completions",
            {"messages": messages, "tools": []},
            {"choices": [{"message": {"role": "assistant", "content": answer}}]},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(1, [{"role": "user", "content": "task"}], "ACK"),
            call(2, [{"role": "user", "content": "summarize task"}], "summary"),
            call(
                3,
                [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "ACK"},
                    {"role": "user", "content": "summary and continue"},
                ],
                "DONE",
            ),
        ],
    )
    with pytest.raises(SFTConversionError, match="one-to-one"):
        build_compaction_segments(tmp_path, "hermes", manifest)


def test_chat_harness_keeps_linear_export_when_requests_only_append(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    first = {
        "messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "task"},
        ],
        "tools": [],
    }
    second = {
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "continue"},
        ],
        "tools": [],
    }

    def answer(value: str) -> dict:
        return {"choices": [{"message": {"role": "assistant", "content": value}}]}

    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(1, "root", "openai-chat-completions", first, answer("answer")),
            _call(2, "root", "openai-chat-completions", second, answer("done")),
        ],
    )
    assert build_compaction_segments(tmp_path, "hermes", manifest) == []


def test_linear_image_and_mixed_native_shapes_do_not_trigger_compaction(
    tmp_path: Path,
) -> None:
    first = [{"role": "system", "content": "s"}, {"role": "user", "content": "look"}]
    second = [
        *first,
        {"role": "assistant", "content": "seen"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "again"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,cG5n"},
                },
            ],
        },
    ]
    _write(
        tmp_path / "trace.jsonl",
        [
            {"type": "request", "body": {"messages": first}},
            {"type": "request", "body": {"messages": second}},
        ],
    )
    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(
                1,
                "root",
                "openai-chat-completions",
                {"messages": first, "tools": []},
                {"choices": [{"message": {"role": "assistant", "content": "seen"}}]},
            ),
            _call(
                2,
                "root",
                "openai-chat-completions",
                {"messages": second, "tools": []},
                {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
            ),
        ],
    )
    assert not has_main_compaction(tmp_path / "trace.jsonl", "hermes")
    assert build_compaction_segments(tmp_path, "hermes", manifest) == []


def test_anthropic_null_context_lists_raise_conversion_error() -> None:
    from roller.compaction_sft import _prompt_from_call

    for field in ("messages", "tools"):
        context = {"messages": [], "tools": []}
        context[field] = None
        with pytest.raises(SFTConversionError, match=field):
            _prompt_from_call({"protocol": "anthropic-messages", "context": context})


def test_collector_respects_explicit_sft_unavailability(tmp_path: Path) -> None:
    request = RunRequest(
        index=0,
        task=Task(id="unavailable", prompts=("task",), source_index=0),
        model="model",
        timeout_seconds=30,
    )
    collector = Collector(CollectionConfig(run_dir=tmp_path), lambda slot: None)
    sample = collector._sample_dir(request)
    sample.mkdir(parents=True)
    _write(sample / "trace.jsonl", [{"type": "session"}])
    (sample / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "schema_version": "ACTF_v1.0",
                "steps": [
                    {
                        "step_id": 1,
                        "user_content": "task",
                        "assistant_content": {"content": "answer", "tool_calls": []},
                        "observation": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = collector._finalize_sample(
        request,
        sample,
        "hermes",
        HarnessResult(
            status="ok",
            elapsed_seconds=0.1,
            trace_path=str(sample / "trace.jsonl"),
            trajectory_path=str(sample / "trace_ACTF.json"),
            metadata={
                "trajectory_conversion": {
                    "status": "unavailable",
                    "target": "sft",
                    "error": "source redacted",
                }
            },
        ),
        [],
        "2026-10-15T00:00:00Z",
    )
    assert result["runtime"]["trajectory_conversion"] == {
        "status": "unavailable",
        "target": "sft",
        "error": "source redacted",
    }
    assert result["trajectory"].get("sft_segments", []) == []
    assert not (sample / "trace_SFT.json").exists()


def test_missing_function_arguments_follow_linear_normalization() -> None:
    from roller.compaction_parsers import _chat_message

    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call", "function": {"name": "read"}}],
    }
    assert _chat_message(message)["tool_calls"][0]["function"]["arguments"] == "{}"


def test_codex_opaque_reasoning_is_rejected_only_after_a_boundary(
    tmp_path: Path,
) -> None:
    _actf(tmp_path, "ACK", "DONE")
    first = _call(
        1,
        "root",
        "openai-responses",
        {
            "instructions": "s",
            "tools": [],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "task"}],
                }
            ],
        },
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ACK"}],
                }
            ]
        },
    )
    second = _call(
        4,
        "root",
        "openai-responses",
        {
            "instructions": "s",
            "tools": [],
            "input": [
                {"type": "reasoning", "encrypted_content": "opaque"},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "continue"}],
                },
            ],
        },
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "DONE"}],
                }
            ]
        },
    )
    summary = _call(
        2,
        None,
        "openai-responses",
        {
            "instructions": "s",
            "tools": [],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "summarize"}],
                }
            ],
        },
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "summary-id",
                    "content": [{"type": "output_text", "text": "summary"}],
                }
            ]
        },
        status="unavailable",
    )
    manifest = _capture(tmp_path, "root", [first, summary, second])
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    assert build_compaction_segments(tmp_path, "codex", manifest) == []
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "id": "summary-id",
                    "content": [{"type": "output_text", "text": "summary"}],
                },
            },
            {
                "type": "compacted",
                "timestamp": "2026-10-15T00:00:03Z",
                "payload": {"window_id": "w", "message": "summary"},
            },
        ],
    )
    with pytest.raises(
        SFTConversionError, match="reasoning item cannot be represented"
    ):
        build_compaction_segments(tmp_path, "codex", manifest)


def test_claude_root_attributed_summary_is_rejected_without_a_native_link(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "b",
                "timestamp": "2026-10-15T00:00:03Z",
            }
        ],
    )
    (tmp_path / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"assistant_content": {"content": "ACK", "tool_calls": []}},
                    {"assistant_content": {"content": "DONE", "tool_calls": []}},
                ]
            }
        ),
        encoding="utf-8",
    )

    def call(index: int, prompt: str, answer: str) -> dict:
        return _call(
            index,
            "root",
            "anthropic-messages",
            {
                "system": "s",
                "messages": [{"role": "user", "content": prompt}],
                "tools": [],
            },
            {"content": [{"type": "text", "text": answer}]},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(1, "task", "ACK"),
            call(2, "summarize task", "summary"),
            call(4, "summary then continue", "DONE"),
        ],
    )
    with pytest.raises(SFTConversionError, match="one-to-one"):
        build_compaction_segments(tmp_path, "claude-code", manifest)


def test_native_window_splits_when_thinking_is_not_replayed(tmp_path: Path) -> None:
    _actf(tmp_path, "ACK", "NEXT", "DONE")
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "b",
                "timestamp": "2026-10-15T00:00:03Z",
            }
        ],
    )

    def call(index: int, messages: list[dict], output: list[dict]) -> dict:
        return _call(
            index,
            "root",
            "anthropic-messages",
            {"system": "s", "messages": messages, "tools": []},
            {"content": output},
        )

    manifest = _capture(
        tmp_path,
        "root",
        [
            call(
                1,
                [{"role": "user", "content": "task"}],
                [{"type": "text", "text": "ACK"}],
            ),
            call(
                4,
                [{"role": "user", "content": "summary"}],
                [
                    {"type": "thinking", "thinking": "private"},
                    {"type": "text", "text": "NEXT"},
                ],
            ),
            call(
                5,
                [
                    {"role": "user", "content": "summary"},
                    {"role": "assistant", "content": "NEXT"},
                    {"role": "user", "content": "finish"},
                ],
                [{"type": "text", "text": "DONE"}],
            ),
        ],
    )
    segments = build_compaction_segments(tmp_path, "claude-code", manifest)
    assert [item[0]["boundary_source"] for item in segments] == [
        "initial",
        "native_boundary",
        "observed_context_change",
    ]
    assert segments[2][0]["window_break"] == {
        "reason": "message_differs",
        "message_index": 2,
        "role": "assistant",
        "difference": "reasoning",
    }
    assert segments[2][1]["messages"][-1]["content"] == "DONE"


@pytest.mark.parametrize("harness", ["opencode", "hermes", "deepseek", "pi"])
def test_native_request_rewrite_blocks_linear_sft_without_capture(
    tmp_path: Path, harness: str
) -> None:
    first = [{"role": "user", "content": "original task"}]
    resumed = [{"role": "user", "content": "compacted summary"}]
    _write(
        tmp_path / "trace.jsonl",
        [
            {"type": "request", "body": {"messages": first}, "messages": first},
            {"type": "request", "body": {"messages": resumed}, "messages": resumed},
        ],
    )
    assert has_main_compaction(tmp_path / "trace.jsonl", harness)


def test_opencode_subagent_requests_do_not_look_like_main_compaction(
    tmp_path: Path,
) -> None:
    root = [
        {"role": "user", "content": "root task", "cache_control": {"type": "ephemeral"}}
    ]
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "session_export",
                "data": {"info": {"id": "root"}, "messages": []},
            },
            {
                "type": "session_export",
                "data": {"info": {"id": "child", "parentID": "root"}, "messages": []},
            },
            {
                "type": "request",
                "native_session_id": "root",
                "body": {"messages": root},
            },
            {
                "type": "request",
                "native_session_id": "child",
                "body": {"messages": [{"role": "user", "content": "child task"}]},
            },
            {
                "type": "request",
                "native_session_id": "root",
                "body": {
                    "messages": [
                        {"role": "user", "content": "root task"},
                        {"role": "assistant", "content": "tool call"},
                    ]
                },
            },
        ],
    )
    assert not has_main_compaction(tmp_path / "trace.jsonl", "opencode")


def test_opencode_untagged_single_root_requests_keep_linear_sft(tmp_path: Path) -> None:
    first = [{"role": "user", "content": "read a file"}]
    rows = [
        {"type": "session_export", "data": {"info": {"id": "root"}, "messages": []}},
        {"type": "request", "body": {"messages": first}},
        {
            "type": "request",
            "body": {
                "messages": first
                + [
                    {"role": "assistant", "content": "reading"},
                    {"role": "tool", "content": "file contents"},
                ]
            },
        },
    ]
    _write(tmp_path / "trace.jsonl", rows)
    assert not has_main_compaction(tmp_path / "trace.jsonl", "opencode")

    rows.append(
        {
            "type": "session_export",
            "data": {"info": {"id": "child", "parentID": "root"}, "messages": []},
        }
    )
    _write(tmp_path / "trace.jsonl", rows)
    assert has_main_compaction(tmp_path / "trace.jsonl", "opencode")


def test_opencode_child_request_can_precede_root_request(tmp_path: Path) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "session_export",
                "data": {"info": {"id": "root"}, "messages": []},
            },
            {
                "type": "session_export",
                "data": {"info": {"id": "child", "parentID": "root"}, "messages": []},
            },
            {
                "type": "request",
                "native_session_id": "child",
                "body": {"messages": [{"role": "user", "content": "child task"}]},
            },
            {
                "type": "request",
                "native_session_id": "root",
                "body": {"messages": [{"role": "user", "content": "old task"}]},
            },
            {
                "type": "request",
                "native_session_id": "root",
                "body": {"messages": [{"role": "user", "content": "summary"}]},
            },
        ],
    )
    assert has_main_compaction(tmp_path / "trace.jsonl", "opencode")


def test_openclaw_native_compaction_blocks_linear_sft_without_capture(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "trace.jsonl", [{"type": "compaction"}])
    assert has_main_compaction(tmp_path / "trace.jsonl", "openclaw")
    manifest = _capture(tmp_path, "root", [])
    with pytest.raises(SFTConversionError, match="lacks usable root Calls"):
        build_compaction_segments(tmp_path, "openclaw", manifest)


def test_pi_native_compaction_boundary_blocks_linear_sft(tmp_path: Path) -> None:
    _write(
        tmp_path / "trace.jsonl",
        [{"type": "event", "event": {"type": "compaction_end"}}],
    )
    assert has_main_compaction(tmp_path / "trace.jsonl", "pi")


def test_collector_uses_chat_call_rewrite_instead_of_linear_actf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = RunRequest(
        index=0,
        task=Task(id="chat-reset", prompts=("task",), source_index=0),
        model="model",
        timeout_seconds=30,
    )
    collector = Collector(CollectionConfig(run_dir=tmp_path), lambda slot: None)
    sample = collector._sample_dir(request)
    sample.mkdir(parents=True)
    _write(sample / "trace.jsonl", [{"type": "session"}])
    (sample / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "schema_version": "ACTF_v1.0",
                "steps": [
                    {
                        "step_id": 1,
                        "assistant_content": {
                            "content": "old answer",
                            "tool_calls": [],
                        },
                    },
                    {
                        "step_id": 2,
                        "assistant_content": {
                            "content": "new answer",
                            "tool_calls": [],
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    def answer(value: str) -> dict:
        return {"choices": [{"message": {"role": "assistant", "content": value}}]}

    def context(value: str) -> dict:
        return {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": value},
            ],
            "tools": [],
        }

    calls = [
        _call(
            1, "root", "openai-chat-completions", context("task"), answer("old answer")
        ),
        _call(
            2,
            "root",
            "openai-chat-completions",
            context("summary"),
            answer("new answer"),
        ),
    ]
    manifest = _capture(sample, "root", calls)
    result = collector._finalize_sample(
        request,
        sample,
        "hermes",
        HarnessResult(
            status="ok",
            elapsed_seconds=0.1,
            trace_path=str(sample / "trace.jsonl"),
            trajectory_path=str(sample / "trace_ACTF.json"),
            metadata={"capture": {"manifest": manifest}},
        ),
        [],
        "2026-10-15T00:00:00Z",
    )
    assert result["trajectory"]["sft"] is None
    assert len(result["trajectory"]["sft_segments"]) == 2
    assert not (sample / "trace_SFT.json").exists()
    monkeypatch.setattr("roller.run_outputs.validate_capture", lambda *_: None)
    monkeypatch.setattr("roller.integrity.validate_capture", lambda *_: None)
    validate_resumable_sample(sample, request, result)
    collector._write_sft_dataset([result])
    assert (tmp_path / "sft.jsonl").read_text() == ""
    assert len((tmp_path / "sft_segments.jsonl").read_text().splitlines()) == 2

    calls[1]["output"] = answer("unmatched output")
    _capture(sample, "root", calls)
    unavailable = collector._finalize_sample(
        request,
        sample,
        "hermes",
        HarnessResult(
            status="ok",
            elapsed_seconds=0.1,
            trace_path=str(sample / "trace.jsonl"),
            trajectory_path=str(sample / "trace_ACTF.json"),
            metadata={"capture": {"manifest": manifest}},
        ),
        [],
        "2026-10-15T00:00:00Z",
    )
    assert unavailable["runtime"]["trajectory_conversion"]["target"] == "sft"
    assert unavailable["trajectory"].get("sft_segments", []) == []
    validate_resumable_sample(sample, request, unavailable)


def test_collector_exports_aggregates_and_validates_compaction_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = RunRequest(
        index=0,
        task=Task(id="compact", prompts=("task",), source_index=0),
        model="model",
        timeout_seconds=30,
    )
    collector = Collector(CollectionConfig(run_dir=tmp_path), lambda slot: None)
    sample = collector._sample_dir(request)
    sample.mkdir(parents=True)
    _write(
        sample / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:03Z",
            }
        ],
    )
    (sample / "trace_ACTF.json").write_text(
        json.dumps(
            {
                "schema_version": "ACTF_v1.0",
                "steps": [
                    {
                        "step_id": 1,
                        "assistant_content": {"content": "ACK", "tool_calls": []},
                    },
                    {
                        "step_id": 2,
                        "assistant_content": {"content": "ANSWER", "tool_calls": []},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    before = {
        "system": "system",
        "tools": [],
        "messages": [{"role": "user", "content": "task"}],
    }
    after = {
        "system": "system",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "user", "content": "question"},
        ],
    }
    manifest = _capture(
        sample,
        "root",
        [
            _call(
                1,
                "root",
                "anthropic-messages",
                before,
                {"content": [{"type": "text", "text": "ACK"}]},
            ),
            _call(
                4,
                "root",
                "anthropic-messages",
                after,
                {"content": [{"type": "text", "text": "ANSWER"}]},
            ),
        ],
    )
    result = collector._finalize_sample(
        request,
        sample,
        "claude-code",
        HarnessResult(
            status="ok",
            elapsed_seconds=0.1,
            trace_path=str(sample / "trace.jsonl"),
            trajectory_path=str(sample / "trace_ACTF.json"),
            metadata={"capture": {"manifest": manifest}},
        ),
        [],
        "2026-10-15T00:00:00Z",
    )
    assert result["status"] == "ok"
    assert result["trajectory"]["sft"] is None
    assert len(result["trajectory"]["sft_segments"]) == 2
    assert sorted(path.name for path in (sample / "sft_segments").iterdir()) == [
        "0001.json",
        "0002.json",
    ]
    assert "trajectory_conversion" not in result["runtime"]
    # Capture schema validation is tested separately; this fixture contains
    # only the Calls and root attribution needed for compaction export.
    monkeypatch.setattr("roller.run_outputs.validate_capture", lambda *_: None)
    monkeypatch.setattr("roller.integrity.validate_capture", lambda *_: None)
    collector._write_sft_dataset([result])
    assert (tmp_path / "sft.jsonl").read_text() == ""
    assert [
        json.loads(line)
        for line in (tmp_path / "sft_segments.jsonl").read_text().splitlines()
    ] == [
        json.loads((sample / item["path"]).read_text())
        for item in result["trajectory"]["sft_segments"]
    ]

    validate_resumable_sample(sample, request, result)
    segment = sample / result["trajectory"]["sft_segments"][1]["path"]
    changed = json.loads(segment.read_text())
    changed["messages"][-1]["content"] = "wrong answer"
    segment.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match captured Call context"):
        validate_resumable_sample(sample, request, result)


# A 1x1 PNG, the smallest thing Read can hand back as an image.
PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
IMAGE_BLOCK = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": PIXEL},
}
DATA_URI = "data:image/png;base64," + PIXEL
IMAGE_PART = {"type": "image_url", "image_url": {"url": DATA_URI}}
READ_RESULT = {
    "role": "user",
    "content": [
        {
            "type": "tool_result",
            "tool_use_id": "call-1",
            "content": [{"type": "text", "text": "Read image.png"}, IMAGE_BLOCK],
        }
    ],
}


def test_an_images_tool_result_is_carried_inline() -> None:
    assert _anthropic_message(READ_RESULT, images_inline=True) == [
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": [{"type": "text", "text": "Read image.png"}, IMAGE_PART],
        }
    ]


def test_a_split_collection_exports_the_image_after_the_tool_message() -> None:
    assert _anthropic_message(READ_RESULT, images_inline=False) == [
        {"role": "tool", "tool_call_id": "call-1", "content": "Read image.png"},
        {"role": "user", "content": [IMAGE_PART]},
    ]


def test_a_text_only_tool_result_stays_a_plain_string() -> None:
    message = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call-1", "content": "42\n"}
        ],
    }
    for inline in (True, False):
        assert _anthropic_message(message, images_inline=inline) == [
            {"role": "tool", "tool_call_id": "call-1", "content": "42\n"}
        ]


def test_an_image_attached_to_a_user_turn_is_carried() -> None:
    message = {
        "role": "user",
        "content": [{"type": "text", "text": "Look:"}, IMAGE_BLOCK],
    }
    assert _anthropic_message(message, images_inline=True) == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Look:"}, IMAGE_PART],
        }
    ]


def test_an_image_without_base64_bytes_still_fails_conversion() -> None:
    message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call-1",
                "content": [{"type": "image", "source": {"type": "url", "url": "x"}}],
            }
        ],
    }
    with pytest.raises(SFTConversionError, match="base64"):
        _anthropic_message(message, images_inline=True)


def test_an_unknown_tool_result_block_is_still_refused() -> None:
    message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call-1",
                "content": [{"type": "document", "source": {}}],
            }
        ],
    }
    with pytest.raises(SFTConversionError, match="tool result block: document"):
        _anthropic_message(message, images_inline=True)


def test_text_blocks_are_concatenated_as_the_endpoint_joins_them() -> None:
    """A separator would put a character in the window the model never saw.

    Each block already carries its own trailing newline, so joining with one
    adds a byte that lands inside a token: the window keeps its length and only
    one token id differs, which a length comparison cannot see.
    """

    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "<system-reminder>ctx</system-reminder>\n"},
            {"type": "text", "text": "The image is at /task/image.jpg."},
        ],
    }
    assert _anthropic_message(message, images_inline=True) == [
        {
            "role": "user",
            "content": (
                "<system-reminder>ctx</system-reminder>\n"
                "The image is at /task/image.jpg."
            ),
        }
    ]
    assert (
        _anthropic_message(
            {"role": "system", "content": message["content"]}, images_inline=True
        )[0]["content"]
        == "<system-reminder>ctx</system-reminder>\nThe image is at /task/image.jpg."
    )


def _tool_image_window(tmp_path: Path, answer: str = "a pixel") -> list[dict]:
    """A Claude Code window whose Read result returned an image, then a boundary."""
    root = "root:session"
    _actf(
        tmp_path,
        {
            "content": "",
            "tool_calls": [{"name": "Read", "arguments": {"path": "image.png"}}],
        },
        "a pixel",
    )
    _write(
        tmp_path / "trace.jsonl",
        [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "uuid": "boundary-1",
                "timestamp": "2026-10-15T00:00:03Z",
                "isSidechain": False,
            },
        ],
    )
    read = {
        "content": [
            {
                "type": "tool_use",
                "id": "call-1",
                "name": "Read",
                "input": {"path": "image.png"},
            }
        ]
    }
    after = {
        "model": "claude",
        "system": "s",
        "tools": [],
        "messages": [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": read["content"]},
            READ_RESULT,
        ],
    }
    return [
        _call(
            1,
            root,
            "anthropic-messages",
            {**after, "messages": [{"role": "user", "content": "describe"}]},
            read,
        ),
        _call(
            4,
            root,
            "anthropic-messages",
            after,
            {"content": [{"type": "text", "text": answer}]},
        ),
    ]


def test_an_unmatched_tool_image_call_names_the_call_and_step(
    tmp_path: Path,
) -> None:
    calls = _tool_image_window(tmp_path, answer="a cat")
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="matches neither") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest, images_inline=True)
    assert (
        "Call call-4 matches neither the next step nor a native summary "
        "(request_seq 4, protocol anthropic-messages; expected ACTF main step 2 "
        "of 2, but the assistant text differs)"
    ) in str(error.value)

    calls[1]["output"] = {
        "content": [{"type": "text", "text": "a pixel"}, *calls[0]["output"]["content"]]
    }
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="tool calls differ") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest)
    assert "Call has ['Read'], step has []" in str(error.value)

    calls[1] = {**calls[0], "call_id": "call-5", "request_seq": 5}
    calls[1]["started_at"] = "2026-10-15T00:00:05Z"
    calls.insert(1, _tool_image_window(tmp_path)[1])
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="matches neither") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest)
    assert "Call call-5" in str(error.value)
    assert "all 2 ACTF main steps are already bound" in str(error.value)


def test_missing_and_incomplete_tool_image_calls_are_described(
    tmp_path: Path,
) -> None:
    calls = _tool_image_window(tmp_path)
    read = {
        "content": "",
        "tool_calls": [{"name": "Read", "arguments": {"path": "image.png"}}],
    }
    _actf(tmp_path, read, "a pixel", "and nothing else")
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="1 steps have no Call") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest)
    assert "2 of 3 ACTF main steps bound by 2 root Calls" in str(error.value)

    calls[1]["export_status"] = "unavailable"
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="call-4 is incomplete") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest)
    assert "protocol anthropic-messages) has export_status unavailable" in str(
        error.value
    )


def test_a_segment_without_input_names_its_call(tmp_path: Path) -> None:
    calls = _tool_image_window(tmp_path)
    calls[1]["context"] = {"model": "claude", "tools": [], "messages": []}
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="lacks its actual input") as error:
        build_compaction_segments(tmp_path, "claude-code", manifest, images_inline=True)
    assert "Call call-4 (request_seq 4, protocol anthropic-messages)" in str(
        error.value
    )


def test_a_native_context_change_names_the_unusable_root_call(
    tmp_path: Path,
) -> None:
    calls = _tool_image_window(tmp_path)
    _write(tmp_path / "trace.jsonl", [{"type": "compaction"}])
    manifest = _capture(tmp_path, "root:session", calls)
    with pytest.raises(SFTConversionError, match="lacks usable root Calls") as error:
        build_compaction_segments(tmp_path, "openclaw", manifest)
    assert (
        "Call call-1 (request_seq 1, protocol anthropic-messages) is not "
        "openai-chat-completions"
    ) in str(error.value)

    manifest = _capture(tmp_path, "someone-else", calls)
    with pytest.raises(SFTConversionError, match="lacks usable root Calls") as error:
        build_compaction_segments(tmp_path, "openclaw", manifest)
    assert "no usable root Call among 2 captured Calls" in str(error.value)


def _replayed_tool_image_windows(tmp_path: Path, replayed_tool: dict) -> list:
    """A Hermes run whose third request replays the image tool result as given."""
    _write(tmp_path / "trace.jsonl", [{"type": "session"}])
    read = {
        "id": "read-1",
        "type": "function",
        "function": {"name": "read", "arguments": '{"path": "chart.png"}'},
    }
    _actf(
        tmp_path,
        {
            "content": "",
            "tool_calls": [{"name": "read", "arguments": {"path": "chart.png"}}],
        },
        "a bar chart",
        "done",
    )
    tool = {
        "type": "function",
        "function": {"name": "read", "parameters": {"type": "object"}},
    }
    task = [{"role": "system", "content": "s"}, {"role": "user", "content": "look"}]
    history = [
        *task,
        {"role": "assistant", "content": "", "tool_calls": [read]},
        {
            "role": "tool",
            "tool_call_id": "read-1",
            "content": [{"type": "text", "text": "chart.png"}, IMAGE_PART],
        },
    ]
    replayed = [*history[:3], replayed_tool]

    def output(message: dict) -> dict:
        return {"choices": [{"message": {"role": "assistant", **message}}]}

    manifest = _capture(
        tmp_path,
        "root",
        [
            _call(
                1,
                "root",
                "openai-chat-completions",
                {"messages": task, "tools": [tool]},
                output({"content": "", "tool_calls": [read]}),
            ),
            _call(
                2,
                "root",
                "openai-chat-completions",
                {"messages": history, "tools": [tool]},
                output({"content": "a bar chart"}),
            ),
            _call(
                3,
                "root",
                "openai-chat-completions",
                {
                    "messages": [
                        *replayed,
                        {"role": "assistant", "content": "a bar chart"},
                        {"role": "user", "content": "finish"},
                    ],
                    "tools": [tool],
                },
                output({"content": "done"}),
            ),
        ],
    )
    return build_compaction_segments(tmp_path, "hermes", manifest)


def test_a_replayed_image_that_differs_is_named_in_the_window_break(
    tmp_path: Path,
) -> None:
    segments = _replayed_tool_image_windows(
        tmp_path,
        {
            "role": "tool",
            "tool_call_id": "read-1",
            "content": [
                {"type": "text", "text": "chart.png"},
                {"type": "text", "text": "[image]"},
            ],
        },
    )
    assert [meta["boundary_source"] for meta, _ in segments] == [
        "initial",
        "observed_context_change",
    ]
    assert segments[0][0]["last_call_id"] == "call-2"
    assert "window_break" not in segments[0][0]
    assert segments[1][0]["window_break"] == {
        "reason": "message_differs",
        "message_index": 3,
        "role": "tool",
        "difference": "image",
    }


def test_replayed_text_that_differs_is_named_in_the_window_break(
    tmp_path: Path,
) -> None:
    segments = _replayed_tool_image_windows(
        tmp_path,
        {
            "role": "tool",
            "tool_call_id": "read-1",
            "content": [{"type": "text", "text": "/work/chart.png"}, IMAGE_PART],
        },
    )
    assert segments[1][0]["window_break"] == {
        "reason": "message_differs",
        "message_index": 3,
        "role": "tool",
        "difference": "text",
    }
