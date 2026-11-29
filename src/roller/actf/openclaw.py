from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from roller.openclaw_delivery import OpenClawDeliveryTracker
from roller.openclaw_usage import OpenClawUsage
from roller.wire_transforms import extract_wire_image_requests, wire_text_digest

OPENCLAW_ANNOUNCEMENT_SFT_REASON = "OpenClaw announcement input lacks native response binding; use captured per-call contexts"


def _event_time(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _timestamp(value: Any) -> str | None:
    parsed = _event_time(value)
    return parsed.strftime("%Y-%m-%d %H:%M:%S.%f") if parsed is not None else None


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"]
    return "" if value is None else str(value)


def user_content(value: Any, expected: str | None = None) -> str | list[Any]:
    """Keep native user media while replacing transport-decorated prompt text."""

    if not isinstance(value, list):
        return expected if expected is not None else _text(value)
    blocks: list[Any] = []
    has_non_text = False
    inserted_expected = False
    for item in value:
        if isinstance(item, str):
            if expected is not None:
                if not inserted_expected:
                    blocks.append({"type": "text", "text": expected})
                    inserted_expected = True
            else:
                blocks.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            blocks.append(deepcopy(item))
            has_non_text = True
            continue
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            if expected is not None:
                if not inserted_expected:
                    blocks.append({"type": "text", "text": expected})
                    inserted_expected = True
            else:
                blocks.append(deepcopy(item))
            continue
        blocks.append(deepcopy(item))
        has_non_text = True
    if expected is not None and not inserted_expected:
        blocks.insert(0, {"type": "text", "text": expected})
    if not has_non_text:
        return expected if expected is not None else _text(value)
    return blocks


def append_user_content(
    current: str | list[Any], value: str | list[Any]
) -> str | list[Any]:
    if not current:
        return deepcopy(value)
    if not value:
        return current
    if isinstance(current, str) and isinstance(value, str):
        return f"{current}\n\n{value}"

    def blocks(item: str | list[Any]) -> list[Any]:
        if isinstance(item, list):
            return deepcopy(item)
        return [{"type": "text", "text": item}]

    head, tail = blocks(current), blocks(value)
    last, first = head[-1], tail[0]
    if (
        isinstance(last, dict)
        and isinstance(first, dict)
        and last.get("type") == first.get("type") == "text"
    ):
        # Adjacent prompts keep the paragraph break that plain strings get.
        last["text"] = f"{last['text']}\n\n{first['text']}"
        tail = tail[1:]
    return [*head, *tail]


def _attach_wire_images(events: list[dict[str, Any]], wire_trace: Path | None) -> None:
    """Attach OpenClaw image-tool model inputs to their native tool results.

    The image tool sends its prompt and images in a separate request without
    tools. A request belongs to a call when it falls inside the call's time
    window; calls issued in parallel share one window, so they are told apart
    by prompt. Parallel calls that stay indistinguishable are only paired when
    their requests carry the same images.
    """

    if wire_trace is None:
        return
    requests = [
        request
        for request in extract_wire_image_requests(wire_trace)
        if not request["tool_count"]
    ]
    if not requests:
        return
    # call id -> (start, prompt digest, parallel calls, parallel calls with this prompt)
    calls: dict[str, tuple[datetime | None, str, int, int]] = {}
    used_requests: set[int] = set()
    for row in events:
        message = _message_event(row)
        if message is None:
            continue
        event_time = _event_time(row.get("timestamp") or message.get("timestamp"))
        if message.get("role") == "assistant":
            content = message.get("content")
            if not isinstance(content, list):
                continue
            prompts = {
                block["id"]: wire_text_digest(
                    _text(_tool_call(block)["arguments"].get("prompt"))
                )
                for block in content
                if isinstance(block, dict)
                and block.get("type") in {"toolCall", "tool_call"}
                and isinstance(block.get("id"), str)
                and block.get("name") == "image"
            }
            for call_id, prompt in prompts.items():
                calls[call_id] = (
                    event_time,
                    prompt,
                    len(prompts),
                    list(prompts.values()).count(prompt),
                )
            continue
        if message.get("role") != "toolResult":
            continue
        call_id = message.get("toolCallId")
        call = calls.get(call_id) if isinstance(call_id, str) else None
        if call is None:
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "image"
            for block in content
        ):
            continue
        start, prompt, parallel, same_prompt = call
        candidates: list[int] = []
        for index, request in enumerate(requests):
            if index in used_requests:
                continue
            request_time = _event_time(request.get("ts"))
            # Wire timestamps have one-second precision while native session
            # events include milliseconds. Allow that truncation at either
            # edge of the tool-call interval.
            if (
                start is not None
                and request_time is not None
                and (start - request_time).total_seconds() >= 1
            ):
                continue
            if (
                event_time is not None
                and request_time is not None
                and (request_time - event_time).total_seconds() >= 1
            ):
                continue
            candidates.append(index)
        matches = [
            index for index in candidates if prompt in requests[index]["text_digests"]
        ]
        # The requests of indistinguishable parallel calls are the next ones
        # in wire order; their order among themselves is not recorded.
        group = matches[:same_prompt] if matches else candidates[:parallel]
        if not group or any(
            requests[index]["images"] != requests[group[0]]["images"] for index in group
        ):
            continue
        selected = group[0]
        used_requests.add(selected)
        images = requests[selected]["images"]
        if isinstance(content, list):
            content.extend(deepcopy(images))
        else:
            text = _text(content)
            message["content"] = [
                *([{"type": "text", "text": text}] if text else []),
                *deepcopy(images),
            ]


def _tool_call(block: dict[str, Any]) -> dict[str, Any]:
    arguments = block.get("arguments", {})
    if not isinstance(arguments, dict):
        arguments = {"value": arguments}
    return {
        "type": "toolCall",
        "id": str(block.get("id", "")),
        "name": str(block.get("name", "")),
        "arguments": deepcopy(arguments),
    }


def _assistant_parts(
    content: Any, separator: str = "\n"
) -> tuple[str, str, list[dict[str, Any]]]:
    """Visible text, reasoning and tool calls of one assistant message.

    ``separator`` joins the text blocks and, separately, the reasoning blocks.
    """
    if isinstance(content, str):
        return content, "", []
    if not isinstance(content, list):
        return "", "", []
    visible: list[str] = []
    reasoning: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            visible.append(block)
            continue
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text" and isinstance(block.get("text"), str):
            visible.append(block["text"])
        elif block_type in {"thinking", "reasoning"}:
            value = block.get("thinking", block.get("text", block.get("reasoning", "")))
            if isinstance(value, str):
                reasoning.append(value)
        elif block_type in {"toolCall", "tool_call"}:
            calls.append(_tool_call(block))
    return separator.join(visible), separator.join(reasoning), calls


def _observation(
    message: dict[str, Any], tool_call_namespace: str | None = None
) -> dict[str, Any]:
    content = message.get("content", [])
    if not isinstance(content, list):
        content = [{"type": "text", "text": _text(content)}]
    row: dict[str, Any] = {
        "role": "toolResult",
        "toolCallId": _tool_call_id(message.get("toolCallId", ""), tool_call_namespace),
        "toolName": str(message.get("toolName", "")),
        "content": deepcopy(content),
        "isError": bool(message.get("isError", False)),
    }
    if message.get("timestamp") is not None:
        row["timestamp"] = message["timestamp"]
    if "details" in message:
        row["details"] = deepcopy(message["details"])
    return row


def _tool_call_id(value: Any, namespace: str | None) -> str:
    identifier = str(value)
    return f"{namespace}:{identifier}" if namespace else identifier


def _message_event(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("type") != "message":
        return None
    message = raw.get("message")
    return message if isinstance(message, dict) else None


def _read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                events.append(row)
    return events


def _cache_trace_system_prompts(path: Path) -> list[str]:
    """Extract the assembled system prompt of every LLM call from an OpenClaw cache-trace file.

    Prefers per-call ``stream:context.system`` entries; falls back to the
    session-level ``session:loaded.system`` snapshot (openclaw emits the
    assembled prompt there once per session).
    """
    per_call: list[str] = []
    session_level: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            system = row.get("system")
            if not isinstance(system, str):
                continue
            stage = row.get("stage")
            if stage == "stream:context":
                per_call.append(system)
            elif stage == "session:loaded":
                session_level.append(system)
    return per_call if per_call else session_level


def _provider_message_ids(message: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    # Chat Completions responses carry their id on the message; Responses
    # items also carry one per block signature.
    response_id = message.get("responseId")
    if isinstance(response_id, str) and response_id:
        ids.add(response_id)
    content = message.get("content", [])
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        signature = block.get("textSignature") or block.get("thinkingSignature")
        if isinstance(signature, str):
            try:
                value = json.loads(signature)
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and isinstance(value.get("id"), str):
                ids.add(value["id"])
    return ids


def _announcement_inputs(rows: list[dict[str, Any]]) -> tuple[dict[str, str], bool]:
    """Bind actual announcement input to the new native provider response IDs."""
    runs: dict[str, list[dict[str, Any]]] = {}
    unresolved = False
    for row in rows:
        run = row.get("runId", "")
        if not isinstance(run, str) or not run.startswith("announce:v1:"):
            continue
        session_key = row.get("sessionKey", "")
        if not isinstance(session_key, str):
            unresolved = True
            continue
        if ":subagent:" not in session_key:
            runs.setdefault(run, []).append(row)
    inputs: dict[str, str] = {}
    for events in runs.values():
        context = next((e for e in events if e.get("stage") == "stream:context"), None)
        after = next(
            (e for e in reversed(events) if e.get("stage") == "session:after"), None
        )
        if context is None or after is None:
            unresolved = True
            continue
        before = context.get("messages", [])
        old_ids = set().union(
            *(_provider_message_ids(m) for m in before if m.get("role") == "assistant")
        )
        new = next(
            (
                m
                for m in after.get("messages", [])
                if m.get("role") == "assistant" and _provider_message_ids(m) - old_ids
            ),
            None,
        )
        last_assistant = max(
            (i for i, m in enumerate(before) if m.get("role") == "assistant"),
            default=-1,
        )
        texts = [
            _text(m.get("content"))
            for m in before[last_assistant + 1 :]
            if m.get("role") == "user"
        ]
        if new is None or not texts:
            unresolved = True
            continue
        for mid in _provider_message_ids(new) - old_ids:
            inputs[mid] = "\n\n".join(texts)
    return inputs, unresolved


def openclaw_events_to_actf(
    events: Iterable[dict[str, Any]],
    user_messages: Iterable[str] | None = None,
    system_prompts: Iterable[str] | None = None,
    tools: list[Any] | None = None,
    keep_thinking: bool = True,
    notification_inputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Project raw OpenClaw session events into the ACTF_v1.0 step shape.

    The system prompt and tools schema are stored once at the top level (they
    are session-level constants for a rollout); steps never repeat them.
    ``keep_thinking=False`` blanks ``reasoning_content`` in every step.
    """

    rows = list(events)
    multiple_sessions = sum(row.get("type") == "session" for row in rows) > 1
    session_index = 0
    delivery_tracker = OpenClawDeliveryTracker()
    system_prompt_list = list(system_prompts) if system_prompts is not None else []
    system_prompt = system_prompt_list[0] if system_prompt_list else ""
    first_time = next(
        (
            _timestamp(row.get("timestamp"))
            for row in rows
            if _timestamp(row.get("timestamp"))
        ),
        None,
    )
    pending_user: str | list[Any] = ""
    pending_user_attachments: list[dict[str, Any]] = []
    pending_user_time: str | None = None
    expected_users = tuple(user_messages) if user_messages is not None else ()
    user_index = 0
    retry_after_empty_error = False
    steps: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    last_message_was_dropped_empty_attempt = False

    def finish_current(fallback: str | None = None) -> None:
        nonlocal current
        if current is None:
            return
        if not current.get("finished_at"):
            current["finished_at"] = fallback or current["started_at"]
        steps.append(current)
        current = None

    for row in rows:
        if row.get("type") == "session":
            session_index += 1
        delivery = delivery_tracker.observe(row) if isinstance(row, dict) else None
        message = _message_event(row)
        if message is None:
            continue
        last_message_was_dropped_empty_attempt = False
        role = message.get("role")
        message_time = _timestamp(row.get("timestamp") or message.get("timestamp"))
        if role == "user":
            expected = (
                expected_users[user_index] if user_index < len(expected_users) else None
            )
            attachments = message.get("user_attachments")
            value = (
                message["content"]
                if attachments
                else user_content(message.get("content"), expected)
            )
            if retry_after_empty_error and pending_user and value == pending_user:
                # OpenClaw records its internal provider retry as the same user
                # message again. Keep that transport detail in the raw trace,
                # but do not turn it into duplicate training context.
                retry_after_empty_error = False
                continue
            retry_after_empty_error = False
            finish_current(message_time)
            user_index += 1
            pending_user = append_user_content(pending_user, value)
            if attachments:
                pending_user_attachments.extend(attachments)
            pending_user_time = pending_user_time or message_time
            continue
        if role == "assistant":
            if delivery is not None and delivery.skip_message:
                # Same-content CLI delivery duplicate of the provider reply;
                # skipping it before finish_current keeps the real step's
                # finished_at derived from genuine conversation events only.
                continue
            # A Chat Completions reply has one content string and one reasoning
            # string. When their deltas interleave, OpenClaw stores each run as
            # its own block, so the blocks are fragments and join without a gap.
            content, reasoning, tool_calls = _assistant_parts(
                message.get("content"),
                "" if message.get("api") == "openai-completions" else "\n",
            )
            stop_reason = message.get("stopReason", message.get("stop_reason", ""))
            tool_call_namespace = (
                f"session-{session_index}" if multiple_sessions else None
            )
            for tool_call in tool_calls:
                tool_call["id"] = _tool_call_id(
                    tool_call.get("id", ""), tool_call_namespace
                )
            if not content.strip() and not reasoning.strip() and not tool_calls:
                # OpenClaw can emit an empty assistant event while finalizing a
                # tool turn (and also before retrying a provider error). Keep the
                # event in the native trace for auditability, but do not turn it
                # into an invalid empty ACTF/SFT assistant message.
                retry_after_empty_error = bool(message.get("errorMessage"))
                last_message_was_dropped_empty_attempt = stop_reason in {
                    "aborted",
                    "error",
                    "length",
                }
                continue
            retry_after_empty_error = False
            finish_current(message_time)
            notifications = {
                notification_inputs[mid]
                for mid in _provider_message_ids(message)
                if notification_inputs and mid in notification_inputs
            }
            if len(notifications) == 1:
                pending_user = notifications.pop()
                pending_user_time = message_time
            # Malformed counters are sanitized by OpenClawUsage so they can
            # neither crash (NaN/Infinity int() conversion) nor contaminate
            # step metrics with negative values. skip_usage stays the only
            # deduplication decision; a retained gap-fill reply keeps its
            # text without duplicating the recorded step token metrics.
            parsed = (
                None
                if delivery is not None and delivery.skip_usage
                else OpenClawUsage.parse(message.get("usage"))
            )
            input_tokens, output_tokens, cache_read, cache_write = (
                parsed.counts[:4] if parsed else (0, 0, 0, 0)
            )
            started_at = (
                first_time or pending_user_time or message_time
                if not steps
                else pending_user_time or steps[-1]["finished_at"]
            )
            finished_at = None if tool_calls else message_time or started_at
            current = {
                "step_id": len(steps) + 1,
                "assistant_content": {
                    "content": content,
                    "reasoning_content": reasoning if keep_thinking else "",
                    "tool_calls": deepcopy(tool_calls),
                },
                "metric": {
                    # The native input count excludes cache reads and writes;
                    # the prompt length covers all three.
                    "prompt_tokens_len": int(input_tokens + cache_read + cache_write),
                    "completion_tokens_len": int(output_tokens),
                    "llm_infer_ms": None,
                    "env_action_ms": None,
                    "stop_reason": stop_reason,
                    "cache_read_tokens": int(cache_read),
                    "cache_write_tokens": int(cache_write),
                },
                "user_content": deepcopy(pending_user),
                "tools": deepcopy(tool_calls),
                "observation": [],
                "started_at": started_at or "",
                "finished_at": finished_at,
            }
            if pending_user_attachments:
                current["extra"] = {"user_attachments": pending_user_attachments}
                pending_user_attachments = []
            pending_user = ""
            pending_user_time = None
            continue
        if role == "toolResult" and current is not None:
            tool_call_namespace = (
                f"session-{session_index}" if multiple_sessions else None
            )
            current["observation"].append(_observation(message, tool_call_namespace))
            current["finished_at"] = message_time or current.get("finished_at")

    last_time = next(
        (
            _timestamp(row.get("timestamp"))
            for row in reversed(rows)
            if _timestamp(row.get("timestamp"))
        ),
        None,
    )
    finish_current(last_time)
    started_at = steps[0]["started_at"] if steps else first_time or ""
    finished_at = (
        last_time
        if last_message_was_dropped_empty_attempt and last_time
        else steps[-1]["finished_at"]
        if steps
        else last_time or started_at
    )
    return {
        "schema_version": "ACTF_v1.0",
        "system_prompt": system_prompt,
        "tools": deepcopy(tools) if tools is not None else None,
        "steps": steps,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def convert_openclaw_trace(
    source: Path,
    destination: Path,
    *,
    user_messages: Iterable[str] | None = None,
    cache_trace: Path | None = None,
    wire_trace: Path | None = None,
    tools: list[Any] | None = None,
    keep_thinking: bool = True,
) -> dict[str, Any]:
    system_prompts = (
        _cache_trace_system_prompts(cache_trace) if cache_trace is not None else []
    )
    notification_inputs, unresolved = (
        _announcement_inputs(_read_events(cache_trace))
        if cache_trace is not None
        else ({}, False)
    )
    native_events = _read_events(source)
    native_ids = set().union(
        *(
            _provider_message_ids(message)
            for event in native_events
            if isinstance(message := event.get("message"), dict)
        )
    )
    matched_inputs = {
        text for mid, text in notification_inputs.items() if mid in native_ids
    }
    unresolved = unresolved or bool(set(notification_inputs.values()) - matched_inputs)
    _attach_wire_images(native_events, wire_trace)
    trajectory = openclaw_events_to_actf(
        native_events,
        user_messages=user_messages,
        system_prompts=system_prompts,
        tools=tools,
        keep_thinking=keep_thinking,
        notification_inputs=notification_inputs,
    )
    if unresolved:
        trajectory["sft_unavailable_reason"] = OPENCLAW_ANNOUNCEMENT_SFT_REASON
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    return trajectory
