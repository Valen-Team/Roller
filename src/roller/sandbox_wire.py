"""Run Roller’s existing wire recorder inside a remote sandbox."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from roller import messages_bridge, responses_bridge
from roller.capture import CallRecorder
from roller.storage import atomic_write_json
from roller.token_ids import TOKEN_IDS_FILE
from roller.wire_trace import WireTraceProxy


def main(directory: Path) -> None:
    settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    recorder = CallRecorder(directory / "capture") if settings["calls"] else None
    codex = settings.get("codex")
    proxy_options = (
        {
            "responses_tools_path": directory / "tools_capture.jsonl",
            "encrypted_content_retries": codex["encrypted_content_retries"],
            "responses_image_detail": codex["responses_image_detail"],
            "responses_tool_images_as_user": codex["responses_tool_images_as_user"],
            "chat_bridge": responses_bridge if codex["chat_completions"] else None,
        }
        if codex is not None
        else {}
    )
    if settings.get("messages_bridge"):
        proxy_options["chat_bridge"] = messages_bridge
    identity = "thread-id" if codex is not None else "x-roller-native-session-id"
    proxy = WireTraceProxy(
        settings["api_base"],
        directory / "wire_trace.jsonl",
        mode=codex["mode"] if codex is not None else "full",
        capture_recorder=recorder,
        capture_identity_header=identity if recorder else None,
        token_ids_path=directory / TOKEN_IDS_FILE
        if settings.get("token_ids")
        else None,
        **proxy_options,
    )
    proxy.start()
    try:
        atomic_write_json(directory / "ready.json", {"url": proxy.proxy_base_url})
        while not (directory / "stop").is_file():
            time.sleep(0.1)
    finally:
        proxy.stop()
        if codex is not None:
            if proxy.recording_error:
                proxy.write_tools(
                    {"kind": "codex_tools_error", "error": proxy.recording_error}
                )
            else:
                proxy.write_tools(
                    {
                        "kind": "codex_tools_complete",
                        "request_count": proxy.responses_request_count,
                    }
                )
        if recorder:
            recorder.seal()
        atomic_write_json(
            directory / "finished.json", {"error": recorder.error if recorder else None}
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
