"""Viewer projection of Pi v3 session files, not the Roller Pi capture journal."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any

from roller.actf import append_user_content, user_content
from roller.storage import atomic_write_json


@dataclass
class PiSession:
    header: dict[str, Any]
    branch: list[dict[str, Any]]
    duplicate_response_ids: set[str]

    def messages(self) -> Iterator[dict[str, Any]]:
        for entry in self.branch:
            if entry["type"] == "message":
                yield entry["message"]


def is_pi_session_header(record: Any) -> bool:
    return isinstance(record, dict) and record.get("type") == "session"


def _invalid_constant(value: str) -> None:
    raise ValueError(f"{value} is not valid JSON")


def _record(line: bytes, number: int) -> dict[str, Any]:
    try:
        record = json.loads(line.decode("utf-8"), parse_constant=_invalid_constant)
    except ValueError as exc:
        raise ValueError(f"invalid Pi JSONL at line {number}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"expected a Pi object at line {number}")
    return record


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def read_pi_session(path: Path, *, session_id: str) -> PiSession:
    """Read one snapshot and follow the branch Pi v1.6.1 reopens from disk."""

    with path.open("rb") as stream:
        header = _record(stream.readline(), 1)
        if not is_pi_session_header(header) or header.get("version") != 3:
            raise ValueError("expected a Pi v3 session header on line 1")
        if header.get("id") != session_id or not isinstance(header.get("id"), str):
            raise ValueError("missing or changed Pi session ID on line 1")
        if not session_id or not _valid_timestamp(header.get("timestamp")):
            raise ValueError("invalid Pi session ID or timestamp on line 1")
        if not isinstance(header.get("cwd"), str) or not header["cwd"]:
            raise ValueError("missing Pi project directory on line 1")

        entries: dict[str, dict[str, Any]] = {}
        response_ids: Counter[str] = Counter()
        leaf = None
        for number, line in enumerate(stream, 2):
            if not line.strip():
                continue
            entry = _record(line, number)
            kind, entry_id, parent = (
                entry.get("type"),
                entry.get("id"),
                entry.get("parentId"),
            )
            if not isinstance(kind, str) or not kind or kind == "session":
                raise ValueError(f"invalid Pi entry type at line {number}")
            if not isinstance(entry_id, str) or not entry_id or entry_id in entries:
                raise ValueError(f"missing or duplicate Pi entry ID at line {number}")
            # Pi appends children after their parents. Validating that invariant
            # also prevents cycles and catches errors on unselected branches.
            if "parentId" not in entry or (
                parent is not None
                and (not isinstance(parent, str) or parent not in entries)
            ):
                raise ValueError(f"invalid Pi parentId at line {number}")
            if not _valid_timestamp(entry.get("timestamp")):
                raise ValueError(f"invalid Pi entry timestamp at line {number}")
            if kind == "message":
                message = entry.get("message")
                if not isinstance(message, dict) or not isinstance(
                    message.get("role"), str
                ):
                    raise ValueError(f"invalid Pi message at line {number}")
                content = message.get("content")
                if message["role"] in {"user", "assistant", "toolResult"} and not (
                    isinstance(content, str)
                    or (
                        isinstance(content, list)
                        and all(isinstance(block, dict) for block in content)
                    )
                ):
                    raise ValueError(f"invalid Pi message content at line {number}")
                response_id = message.get("responseId")
                if message["role"] == "assistant" and isinstance(response_id, str):
                    response_ids[response_id] += 1
            entries[entry_id] = entry
            leaf = entry_id

    branch = []
    while leaf is not None:
        entry = entries[leaf]
        branch.append(entry)
        leaf = entry["parentId"]
    branch.reverse()
    return PiSession(
        header, branch, {key for key, count in response_ids.items() if count > 1}
    )


def _assistant(content: Any) -> dict[str, Any]:
    if isinstance(content, str):
        return {"content": content, "reasoning_content": "", "tool_calls": []}
    text, reasoning, calls = [], [], []
    for block in content:
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            text.append(block["text"])
        elif kind == "thinking" and isinstance(block.get("thinking"), str):
            reasoning.append(block["thinking"])
        elif kind == "toolCall":
            calls.append(block)
    return {
        "content": "\n".join(text),
        "reasoning_content": "\n".join(reasoning),
        "tool_calls": calls,
    }


def convert_pi_session_trace(session: PiSession, destination: Path) -> dict[str, Any]:
    """Write only ACTF. Context changes are retained in the native file."""

    steps: list[dict[str, Any]] = []

    def step_at(timestamp: str) -> dict[str, Any]:
        step = {
            "step_id": len(steps) + 1,
            "user_content": "",
            "assistant_content": {},
            "tools": [],
            "observation": [],
            "metric": {},
            "started_at": timestamp,
            "finished_at": timestamp,
        }
        steps.append(step)
        return step

    current: dict[str, Any] | None = None
    for entry in session.branch:
        if entry["type"] != "message":
            continue
        message, timestamp = entry["message"], entry["timestamp"]
        role = message["role"]
        if role not in {"user", "assistant", "toolResult"}:
            continue
        if role == "toolResult":
            call_id = message.get("toolCallId")
            if current is None or not (
                isinstance(call_id, str)
                and call_id
                and any(call.get("id") == call_id for call in current["tools"])
            ):
                # A standalone result is still a saved record. Don't invent a
                # call, attach it to the wrong reply, or move it out of order.
                current = step_at(timestamp)
            current["observation"].append(message)
        else:
            if (
                current is None
                or current["assistant_content"]
                or current["observation"]
            ):
                current = step_at(timestamp)
            if role == "user":
                current["user_content"] = append_user_content(
                    current["user_content"], user_content(message["content"])
                )
            else:
                assistant = _assistant(message["content"])
                current["assistant_content"] = assistant
                current["tools"] = assistant["tool_calls"]
                if "stopReason" in message:
                    current["metric"]["stop_reason"] = message["stopReason"]
                if "durationMs" in message:
                    current["metric"]["llm_infer_ms"] = message["durationMs"]
        current["finished_at"] = timestamp

    trajectory = {
        "schema_version": "ACTF_v1.0",
        "system_prompt": "",
        "tools": None,
        "started_at": session.header["timestamp"],
        "finished_at": session.branch[-1]["timestamp"]
        if session.branch
        else session.header["timestamp"],
        "steps": steps,
    }
    atomic_write_json(destination, trajectory)
    return trajectory


def pi_session_usage(session: PiSession) -> dict[str, int | float]:
    """Sum only counters actually recorded on the selected assistant replies."""

    totals: dict[str, int | float] = {}
    for message in session.messages():
        if message["role"] != "assistant":
            continue
        usage = message.get("usage")
        if not isinstance(usage, dict):
            continue
        cost = usage.get("cost")
        for key, value in (
            ("input_tokens", usage.get("input")),
            ("output_tokens", usage.get("output")),
            ("cache_read_tokens", usage.get("cacheRead")),
            ("cache_write_tokens", usage.get("cacheWrite")),
            ("total_tokens", usage.get("totalTokens")),
            ("cost_usd", cost.get("total") if isinstance(cost, dict) else None),
        ):
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value >= 0
                and (not isinstance(value, float) or isfinite(value))
            ):
                totals[key] = totals.get(key, 0) + value
    return totals
