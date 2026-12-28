"""Embedded grader for Claw-Eval. Upstream code runs only inside the sample."""

import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_NATIVE_TOOLS = {
    "exec": "Bash",
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "image": "ReadMedia",
    "pdf": "ReadMedia",
}


def _trace(transcript, trace_id, dispatches):
    from claw_eval.models.content import TextBlock, ToolResultBlock, ToolUseBlock
    from claw_eval.models.message import Message
    from claw_eval.models.trace import MediaLoad, ToolDispatch, TraceMessage

    messages, media = [], []
    calls = {}
    for entry in transcript:
        event = entry.get("message", entry)
        if not isinstance(event, dict):
            continue
        role = event.get("role")
        content = event.get("content", [])
        items = content if isinstance(content, list) else [content]
        blocks = []
        for block in items:
            if isinstance(block, str):
                blocks.append(TextBlock(text=block))
            elif isinstance(block, dict):
                kind = block.get("type")
                if kind == "text":
                    blocks.append(TextBlock(text=block["text"]))
                elif kind in ("toolCall", "tool_use"):
                    name = block["name"].removeprefix("claweval__")
                    name = _NATIVE_TOOLS.get(name, name)
                    args = block.get("arguments", block.get("input", {}))
                    tool = ToolUseBlock(id=block["id"], name=name, input=args)
                    calls[tool.id] = tool
                    blocks.append(tool)
                elif kind == "image" and block.get("data"):
                    raw = base64.b64decode(block["data"])
                    media.append(
                        MediaLoad(
                            trace_id=trace_id,
                            modality="image",
                            source_path="openclaw",
                            mime_type=block.get("mimeType", "image/png"),
                            size_bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest(),
                        )
                    )
        if role in ("toolResult", "tool"):
            call_id = event.get("toolCallId") or event.get("tool_call_id", "")
            tool = calls.get(call_id)
            failed = event.get("isError", False)
            if tool and tool.name in _NATIVE_TOOLS.values():
                dispatches.append(
                    ToolDispatch(
                        trace_id=trace_id,
                        tool_use_id=call_id,
                        tool_name=tool.name,
                        endpoint_url="",
                        request_body=tool.input,
                        response_status=500 if failed else 200,
                        response_body={
                            "stdout": "\n".join(
                                b.text for b in blocks if b.type == "text"
                            )
                        },
                    )
                )
            blocks = [
                ToolResultBlock(tool_use_id=call_id, content=blocks, is_error=failed)
            ]
            role = "user"
        if role in ("assistant", "user", "system"):
            messages.append(
                TraceMessage(
                    trace_id=trace_id, message=Message(role=role, content=blocks)
                )
            )
    if not any(m.message.role == "assistant" for m in messages):
        raise RuntimeError("Claw-Eval requires an OpenClaw assistant transcript")
    return messages, media


def _snapshot(task, folder):
    # Use the same sandbox operations as _collect_env_snapshot, in-process so
    # no HTTP shell or arbitrary file reader has to be exposed to the agent.
    from claw_eval.sandbox import server

    snapshot = {}
    for command in task.env_snapshot_commands:
        req = server.ExecRequest(
            command=command, timeout_seconds=task.environment.env_snapshot_timeout
        )
        snapshot[f"cmd:{command}"] = server.exec_command(req)
    for pattern in task.env_snapshot_files:
        if "*" in pattern or "?" in pattern:
            found = server.glob_files(server.GlobRequest(pattern=pattern, max_files=50))
            paths = [item["path"] for item in found["files"]]
        else:
            paths = [pattern]
        for path in paths:
            result = server.read_file(server.FileReadRequest(path=path))
            if result.get("frames") and not result.get("encoding"):
                result = {
                    "encoding": "base64",
                    "content": result["frames"][0]["image_b64"],
                    "mime_type": result.get("mime_type", "image/png"),
                }
            snapshot[f"file:{path}"] = result
    for name in task.local_grader_files:
        snapshot[f"local_file:{name}"] = {
            "encoding": "base64",
            "content": base64.b64encode((folder / name).read_bytes()).decode(),
        }
    return snapshot


def grade(workspace_path, transcript, task_id, judged):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(shutil.move(Path(workspace_path) / ".roller-claw-eval", tmp))
        sys.path.insert(0, str(root / "src"))
        from claw_eval.cli import _grade_with_optional_params
        from claw_eval.graders.registry import get_grader
        from claw_eval.models.scoring import compute_task_score, is_pass
        from claw_eval.models.task import TaskDefinition
        from claw_eval.models.trace import ToolDispatch

        folder = root / "tasks" / task_id
        task = TaskDefinition.from_yaml(folder / "task.yaml")
        grader = get_grader(task_id, root / "tasks", folder)
        evidence = {}
        if task.services:
            evidence = json.loads(Path("/tmp/claw-eval-evidence.json").read_text())
        dispatches = [
            ToolDispatch.model_validate(d) for d in evidence.get("dispatches", [])
        ]
        messages, media = _trace(transcript, task_id, dispatches)
        judge = None
        if judged:
            from claw_eval.graders.llm_judge import LLMJudge

            judge = LLMJudge(
                model_id=os.environ.pop("CLAW_EVAL_JUDGE_MODEL"),
                api_key=os.environ.pop("CLAW_EVAL_JUDGE_API_KEY"),
                base_url=os.environ.pop("CLAW_EVAL_JUDGE_BASE_URL"),
            )
        scores, _ = _grade_with_optional_params(
            grader,
            messages,
            dispatches,
            task,
            audit_data=evidence.get("audit", {}),
            judge=judge,
            media_events=media,
            env_snapshot=_snapshot(task, folder),
        )
        score = compute_task_score(scores)
        return {
            **scores.model_dump(),
            "overall_score": score,
            "passed": is_pass(score),
            "tool_calls": len(dispatches),
        }
