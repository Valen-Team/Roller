"""Native Pi v3 sessions use the local importer, not the Pi capture converter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roller.cli import main
from roller.importer import CLAUDE_CODE, PI, default_roots, discover, import_sessions
from roller.viewer.app import RollerRun

WHEN = "2026-11-01T10:00:00.000Z"
LATER = "2026-11-01T10:00:05.000Z"
PI_SESSION_SFT_REASON = "missing captured Pi model Calls for per-call verification"


def _header(sid: str = "pi-id") -> dict:
    return {
        "type": "session",
        "version": 3,
        "id": sid,
        "timestamp": WHEN,
        "cwd": "/work/pi-demo",
    }


def _entry(
    entry_id: str, parent: str | None, *, kind: str = "message", **extra
) -> dict:
    return {
        "type": kind,
        "id": entry_id,
        "parentId": parent,
        "timestamp": WHEN,
        **extra,
    }


def _message(entry_id: str, parent: str | None, role: str, content, **extra) -> dict:
    return _entry(entry_id, parent, message={"role": role, "content": content, **extra})


def _assistant(entry_id: str, parent: str | None, text: str, **extra) -> dict:
    return _message(
        entry_id, parent, "assistant", [{"type": "text", "text": text}], **extra
    )


def _encode(*records: dict, sep: str = "\n") -> bytes:
    return sep.join(
        json.dumps(record, ensure_ascii=False) for record in records
    ).encode()


def _samples(run: Path) -> dict[str, tuple[Path, dict]]:
    return {
        info["harness"]: (path.parent, info)
        for path in run.glob("samples/*/*/info.json")
        if (info := json.loads(path.read_text()))
    }


def _cli(*args: str) -> int:
    with pytest.raises(SystemExit) as exit:
        main(list(args))
    return exit.value.code


def test_pi_default_roots_explicit_file_and_cli_filters(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".pi" / "agent" / "sessions"
    source = root / "encoded-project" / "unrelated-to-session-id.jsonl"
    source.parent.mkdir(parents=True)
    source.write_bytes(_encode(_header(), _assistant("a", None, "hi")))
    assert default_roots(PI) == [root]

    output = tmp_path / "runs"
    args = ["import", "--harness", PI, "--output", str(output), "--dry-run"]
    assert _cli(*args, "--since", "2026-11-01", "--project", "pi-*") == 0
    report = capsys.readouterr().out
    assert "pi-demo" in report and "1 sessions" in report
    assert not output.exists()
    assert _cli(*args, "--since", "2026-11-02") == 0
    assert "0 sessions" in capsys.readouterr().out
    assert _cli(*args, "--since", "2026-9-1") == 0
    assert "1 sessions" in capsys.readouterr().out
    for since in ("12/01/2026", "2026-11-31", "yesterday"):
        assert _cli(*args, "--since", since) == 2
        assert f"expected YYYY-MM-DD, got '{since}'" in capsys.readouterr().err
    assert _cli(*args, "--project", "no-match") == 0
    assert "0 sessions" in capsys.readouterr().out

    source = source.rename(tmp_path / "arbitrary-name")
    (session,), _ = discover([source])
    assert session.harness == PI
    assert (session.session_id, session.started_at, session.project) == (
        "pi-id",
        WHEN,
        "pi-demo",
    )
    assert discover([source], harness=CLAUDE_CODE)[0] == []


def test_pi_last_metadata_selects_viewer_branch_and_keeps_raw(tmp_path):
    source, run = tmp_path / "session.jsonl", tmp_path / "run"
    call = {
        "type": "toolCall",
        "id": "read-1",
        "name": "read",
        "arguments": {"path": "note.txt"},
    }
    root = _message("root", None, "user", "read café", timestamp=123)
    tool_turn = _message(
        "call",
        "root",
        "assistant",
        [
            {"type": "thinking", "thinking": "Need the note."},
            {"type": "text", "text": "Reading."},
            call,
        ],
        model="kept",
        usage={"input": 7, "output": 3},
    )
    result = _message(
        "result",
        "call",
        "toolResult",
        [{"type": "text", "text": "found it\n"}],
        toolCallId="read-1",
        toolName="read",
    )
    sibling = {
        **_assistant(
            "sibling", "root", "Not selected.", model="sibling", usage={"input": 99}
        ),
        "timestamp": LATER,
    }
    # The metadata points to the first branch, despite the most recent
    # timestamp and last conversational record both belonging to its sibling.
    original = _encode(
        _header(),
        root,
        tool_turn,
        result,
        _assistant("done", "result", "Done.", model="kept"),
        sibling,
        _entry("meta", "done", kind="session_info", name="Kept branch"),
        sep="\r\n",
    )
    source.write_bytes(original)
    sessions, _ = discover([source])
    summary = import_sessions(run, sessions)
    assert (summary.new, summary.failed, summary.sft) == (1, [], 0)

    sample, info = _samples(run)[PI]
    assert (sample / "trace.jsonl").read_bytes() == original
    assert info["task_id"] == "pi-id"
    assert (info["model"], info["title"], info["project"]) == (
        "kept",
        "Kept branch",
        "pi-demo",
    )
    assert info["trajectory"]["raw_schema"] == "pi-session-jsonl"
    assert info["usage"] == {"input_tokens": 7, "output_tokens": 3}
    assert info["trajectory"]["sft"] is None
    assert info["runtime"]["trajectory_conversion"] == {
        "status": "unavailable",
        "target": "sft",
        "error": PI_SESSION_SFT_REASON,
    }
    assert not (sample / "trace_SFT.json").exists()

    actf = json.loads((sample / "trace_ACTF.json").read_text())
    assert not actf["system_prompt"] and actf["tools"] is None
    first, _ = actf["steps"]
    assert first["assistant_content"]["tool_calls"] == [call]
    assert first["observation"] == [result["message"]]
    assert "isError" not in first["observation"][0]

    viewer = RollerRun(run)
    rollout_id = viewer.list_tasks()["items"][0]["rollouts"][0]["id"]
    detail = viewer.rollout_detail(rollout_id)["trajectory"]
    assert detail["sft_unavailable_reason"] == PI_SESSION_SFT_REASON
    assert [step["content_preview"] for step in detail["steps"]] == [
        "Reading.",
        "Done.",
    ]
    step = viewer.step_detail(rollout_id, 0)
    assert step["user"]["text"] == "read café"
    assert step["assistant"]["reasoning"]["text"] == "Need the note."
    assert step["assistant"]["tool_calls"][0]["id"] == "read-1"
    assert step["observations"][0]["tool_call_id"] == "read-1"
    assert step["observations"][0]["content"]["text"] == "found it\n"


def test_pi_reimport_and_bad_append_preserve_last_good_sample(tmp_path):
    source, run = tmp_path / "session.jsonl", tmp_path / "run"
    original = _encode(
        _header(), _message("u", None, "user", "first"), _assistant("a", "u", "reply")
    )
    source.write_bytes(original)
    assert import_sessions(run, discover([source])[0]).new == 1
    sample, info = _samples(run)[PI]
    assert import_sessions(run, discover([source])[0]).unchanged == 1

    appended = (
        original + b"\n" + _encode(_message("b", "a", "user", "trailing user prompt"))
    )
    source.write_bytes(appended)
    summary = import_sessions(run, discover([source])[0])
    assert (summary.new, summary.updated) == (0, 1)
    sample2, info2 = _samples(run)[PI]
    assert (sample2, info2["source_index"]) == (sample, info["source_index"])
    assert (sample / "trace.jsonl").read_bytes() == appended
    actf_path = sample / "trace_ACTF.json"
    saved_actf = actf_path.read_bytes()
    assert json.loads(saved_actf)["steps"][-1]["user_content"] == "trailing user prompt"

    source.write_bytes(appended + b'\n{"type":"message"')
    summary = import_sessions(run, discover([source])[0])
    assert (summary.new, summary.updated) == (0, 0)
    ((sid, error),) = summary.failed
    assert sid == "pi-id" and "invalid Pi JSONL at line 5" in error
    assert _samples(run)[PI] == (sample2, info2)
    assert (sample / "trace.jsonl").read_bytes() == appended
    assert actf_path.read_bytes() == saved_actf
    assert not (run / ".import").exists()


def test_pi_reimport_can_switch_to_a_branch_with_no_display_messages(tmp_path):
    source, run = tmp_path / "session.jsonl", tmp_path / "run"
    original = _encode(_header(), _assistant("a", None, "old branch", model="old"))
    source.write_bytes(original)
    assert import_sessions(run, discover([source])[0]).new == 1
    _, old_info = _samples(run)[PI]

    appended = original + b"\n" + _encode(_entry("meta", None, kind="session_info"))
    source.write_bytes(appended)
    assert import_sessions(run, discover([source])[0]).updated == 1
    new_sample, new_info = _samples(run)[PI]
    assert new_info["source_index"] == old_info["source_index"]
    assert (new_sample / "trace.jsonl").read_bytes() == appended
    assert json.loads((new_sample / "trace_ACTF.json").read_text())["steps"] == []


@pytest.mark.parametrize(
    "data, error",
    [
        (b'{"type":"session"', "invalid Pi JSONL at line 1"),
        (_encode({**_header(), "version": 2}), "expected a Pi v3 session header"),
        (
            _encode(
                _header(),
                _assistant("branch", "missing", "broken"),
                _assistant("good", None, "not broken"),
            ),
            "invalid Pi parentId at line 2",
        ),
        (
            _encode(
                _header(),
                _assistant("a", None, "ok"),
                _assistant("a", None, "duplicate"),
            ),
            "missing or duplicate Pi entry ID at line 3",
        ),
        (
            _encode(_header(), _entry("x", None, message=3)),
            "invalid Pi message at line 2",
        ),
    ],
)
def test_pi_corruption_is_a_session_failure(tmp_path, capsys, data, error):
    bad_file, good_file = tmp_path / "bad.jsonl", tmp_path / "good.jsonl"
    bad_file.write_bytes(data)
    good_file.write_bytes(_encode(_header("good"), _assistant("a", None, "good")))
    output = tmp_path / "runs"
    assert (
        _cli(
            "import",
            "--harness",
            PI,
            str(bad_file),
            str(good_file),
            "--output",
            str(output),
        )
        == 1
    )
    stdout = capsys.readouterr().out
    assert "Imported 1 new" in stdout and "failed 1" in stdout and error in stdout
    samples = _samples(output / "imported")
    assert samples[PI][1]["task_id"] == "good"
    assert len(list((output / "imported").glob("samples/*/*/info.json"))) == 1


def test_parallel_import_and_incremental_index_isolate_same_public_id(tmp_path):
    run, sources = tmp_path / "run", tmp_path / "sources"
    sources.mkdir()
    claude, pi = sources / "same-id.jsonl", sources / "pi.jsonl"
    claude.write_bytes(
        _encode(
            {
                "type": "user",
                "timestamp": WHEN,
                "cwd": "/work/demo",
                "message": {"role": "user", "content": "Hello Claude"},
            },
            {
                "type": "assistant",
                "timestamp": LATER,
                "message": {
                    "role": "assistant",
                    "model": "same-model",
                    "content": [{"type": "text", "text": "Hello"}],
                },
            },
        )
    )
    pi_raw = _encode(
        _header("same-id"), _assistant("a", None, "Hello Pi", model="same-model")
    )
    pi.write_bytes(pi_raw)
    summary = import_sessions(run, discover([sources])[0], parallel=2)
    assert (summary.new, summary.failed) == (2, [])
    samples = _samples(run)
    old_pi, pi_info = samples[PI]
    old_claude, claude_info = samples[CLAUDE_CODE]
    assert pi_info["task_id"] == claude_info["task_id"] == "same-id"
    assert pi_info["source_index"] != claude_info["source_index"]
    assert (old_pi / "trace.jsonl").read_bytes() == pi.read_bytes()
    assert (old_claude / "trace.jsonl").read_bytes() == claude.read_bytes()
    assert import_sessions(run, discover([sources])[0], parallel=2).unchanged == 2

    pi.write_bytes(
        pi_raw
        + b"\n"
        + _encode(
            _assistant("b", "a", "New reply", model="new-model"),
            _assistant("c", "b", "Another reply", model="new-model"),
        )
    )
    summary = import_sessions(run, discover([sources])[0], parallel=2)
    assert (summary.new, summary.updated, summary.unchanged, summary.failed) == (
        0,
        1,
        1,
        [],
    )
    updated = _samples(run)
    assert updated[CLAUDE_CODE] == (old_claude, claude_info)
    assert updated[PI][1]["source_index"] == pi_info["source_index"]
    assert not old_pi.exists()
    info = json.loads((run / "info.json").read_text())
    assert [sample["task_id"] for sample in info["samples"]] == ["same-id", "same-id"]
    assert len({sample["path"] for sample in info["samples"]}) == 2
