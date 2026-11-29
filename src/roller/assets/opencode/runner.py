"""Container-side bridge for the pinned OpenCode CLI; standard library only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

VERSION = "1.19.6"
TOOLS = ("bash", "read", "write", "edit", "apply_patch", "glob", "grep", "skill")
EXPLORE_TOOLS = ("bash", "read", "glob", "grep")


def tool_permissions(config):
    """Root permission rules; OpenCode applies the last matching rule."""
    capture = bool(config.get("capture_calls"))
    if not config.get("native_tools"):
        return {
            "*": "deny",
            **{name: "allow" for name in TOOLS},
            "external_directory": "allow",
            **({"task": "allow"} if capture else {}),
        }
    # Batch execution cannot answer approval prompts, so the native registry is
    # allowed as a whole. Sub-agents still run only when their calls are captured.
    return {
        "*": "allow",
        **({} if capture else {"task": "deny"}),
        **{name: "deny" for name in config["deny_tools"]},
    }


def agent_profiles(config):
    agents = {
        "build": {"steps": config["max_steps"]},
        "title": {"disable": True},
        "summary": {"disable": True},
    }
    if config.get("capture_calls"):
        # Global task permissions otherwise override Explore's native tool
        # restrictions. Retain a distinct child tool profile when delegating.
        if config.get("native_tools"):
            explore = {
                "*": "deny",
                **{name: "allow" for name in EXPLORE_TOOLS},
                "external_directory": "allow",
                **{name: "deny" for name in config["deny_tools"]},
            }
        else:
            explore = {
                "write": "deny",
                "edit": "deny",
                "apply_patch": "deny",
                "task": "deny",
                "skill": "deny",
            }
        agents["general"] = {"steps": config["max_steps"]}
        agents["explore"] = {"steps": config["max_steps"], "permission": explore}
    return agents


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def native_reply(export):
    messages = export.get("messages", [])
    users = [m for m in messages if m.get("info", {}).get("role") == "user"]
    if not users:
        raise ValueError("OpenCode export has no user message")
    user_id = users[-1]["info"]["id"]
    assistants = [
        m
        for m in messages
        if m.get("info", {}).get("role") == "assistant"
        and m["info"].get("parentID") == user_id
    ]
    if not assistants:
        raise ValueError("OpenCode turn has no assistant reply")
    last = assistants[-1]
    info = last["info"]
    if info.get("error") or not info.get("time", {}).get("completed"):
        raise ValueError(
            "OpenCode turn did not complete: "
            + json.dumps(info.get("error"), ensure_ascii=False)
        )
    if info.get("finish") not in {"stop", "end-turn"}:
        raise ValueError(
            "OpenCode turn ended without a final response: " + str(info.get("finish"))
        )
    content = "\n".join(
        p["text"]
        for p in last.get("parts", [])
        if p.get("type") == "text" and not p.get("synthetic")
    )
    if not content.strip():
        raise ValueError("OpenCode turn returned an empty reply")
    return content


def export_session(state, session_id, timeout):
    """Export a session without routing its potentially large JSON through a pipe."""
    export_path = state / "session-export.json"
    with export_path.open("w", encoding="utf-8") as output:
        completed = subprocess.run(
            ["opencode", "export", session_id],
            stdout=output,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    if completed.returncode:
        raise RuntimeError(
            "OpenCode session export failed: " + completed.stderr[-1000:]
        )
    return json.loads(export_path.read_text(encoding="utf-8"))


def run_turn(config, state):
    deadline = time.monotonic() + config["timeout_seconds"]

    def remaining():
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("OpenCode turn timed out")
        return value

    effort = config.get("thinking")
    options = (
        {}
        if effort is None
        else {"reasoningEffort": "none" if effort == "off" else effort}
    )
    model = config["model"]
    native_config = {
        "$schema": "https://opencode.ai/config.json",
        "model": "roller/" + model,
        "enabled_providers": ["roller"],
        "provider": {
            "roller": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Roller API",
                "options": {
                    "baseURL": os.environ["OPENAI_BASE_URL"],
                    "apiKey": "{env:OPENAI_API_KEY}",
                    "timeout": max(1, int(remaining() * 1000)),
                },
                "models": {
                    model: {
                        "id": model,
                        "name": model,
                        "tool_call": True,
                        "reasoning": True,
                        "interleaved": {"field": "reasoning_content"},
                        "limit": {
                            "context": config["context_length"],
                            "output": config["output_tokens"],
                        },
                        "modalities": {
                            "input": ["text", "image"]
                            if config.get("vision", True)
                            else ["text"],
                            "output": ["text"],
                        },
                        "options": options,
                    }
                },
            }
        },
        "plugin": ["file:///roller/opencode_journal.mjs"],
        "share": "disabled",
        "autoupdate": False,
        "snapshot": False,
        "compaction": {"auto": False, "prune": False},
        "lsp": False,
        "formatter": False,
        "permission": tool_permissions(config),
        "agent": agent_profiles(config),
    }
    atomic_json(state / "opencode.json", native_config)
    session_file = state / "session.json"
    session = json.loads(session_file.read_text()) if session_file.exists() else {}
    args = [
        "opencode",
        "run",
        "--format",
        "json",
        "--thinking",
        "--agent",
        "build",
        "--model",
        "roller/" + model,
        "--title",
        "Roller task",
    ]
    if session.get("id"):
        args += ["--session", session["id"]]
    for path in config.get("files", []):
        args += ["--file", path]
    stream_path = state / "cli.jsonl"
    with stream_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=output, stderr=None, text=True
        )
        try:
            process.communicate(config["message"], timeout=remaining())
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
            raise TimeoutError("OpenCode CLI timed out") from None
    events = []
    # JSONL is LF-delimited; str.splitlines() would corrupt records containing
    # legal U+2028/U+2029 characters in model or tool output.
    for line in stream_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # CLI diagnostics are separate from the authoritative journal.
        if isinstance(row, dict):
            events.append(row)
    ids = {e["sessionID"] for e in events if isinstance(e.get("sessionID"), str)}
    if len(ids) != 1 or (session.get("id") and ids != {session["id"]}):
        raise ValueError("OpenCode CLI did not return exactly the expected session")
    session_id = ids.pop()
    atomic_json(session_file, {"id": session_id})
    # OpenCode/Bun can truncate large exports when stdout is a pipe (the
    # failures cluster at pipe-buffer-sized boundaries).  Stream directly to
    # a regular file so tool-heavy sessions are exported in full.
    export = export_session(state, session_id, remaining())
    if export.get("info", {}).get("id") != session_id:
        raise ValueError("OpenCode exported a different session")
    with (state / "trace.jsonl").open("a", encoding="utf-8") as journal:
        journal.write(
            json.dumps({"type": "session_export", "data": export}, ensure_ascii=False)
            + "\n"
        )
    if config.get("capture_calls"):
        # Preserve child sessions too. Read exact native IDs from task metadata
        # and session events; never infer ownership from CLI output ordering.
        ids = set()
        for line in (state / "trace.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            event = row.get("event", {})
            if event.get("type") in {"session.created", "session.updated"}:
                info = event.get("properties", {}).get("info", {})
                if info.get("id"):
                    ids.add(info["id"])
            if event.get("type") == "message.part.updated":
                child = (
                    event.get("properties", {})
                    .get("part", {})
                    .get("state", {})
                    .get("metadata", {})
                    .get("sessionId")
                )
                if child:
                    ids.add(child)
        for child_id in sorted(ids - {session_id}):
            try:
                child_export = export_session(state, child_id, remaining())
                record = {"type": "session_export", "data": child_export}
            except Exception as exc:
                # Evidence failures do not change the completed root turn.
                record = {
                    "type": "capture_error",
                    "session_id": child_id,
                    "error": "child session export failed: " + type(exc).__name__,
                }
            with (state / "trace.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(record, ensure_ascii=False) + "\n")
    errors = [e.get("error") for e in events if e.get("type") == "error"]
    if process.returncode or errors:
        raise RuntimeError(
            "OpenCode CLI failed: " + json.dumps(errors, ensure_ascii=False)[:2000]
        )
    return {"ok": True, "content": native_reply(export), "session_id": session_id}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--state-dir", default="/roller/opencode-state")
    args = parser.parse_args()
    if args.check:
        version = subprocess.check_output(
            ["opencode", "--version"], text=True, timeout=30
        ).strip()
        if version != VERSION:
            raise ValueError(
                f"OpenCode version mismatch: expected {VERSION}, got {version}"
            )
        print(version)
        return
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    destination = state / "result.json"
    destination.unlink(missing_ok=True)
    try:
        result = run_turn(json.loads(Path(args.config).read_text()), state)
    except (TimeoutError, subprocess.TimeoutExpired):
        result = {"ok": False, "timeout": True}
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    atomic_json(destination, result)
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
