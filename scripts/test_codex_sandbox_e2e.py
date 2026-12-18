#!/usr/bin/env python3
"""Run the pinned Codex CLI in E2B or ROCK against a deterministic model fixture.

For E2B, set E2B_API_KEY on the collector. Pass --wheel to build and remove a private
template from docker/codex/Dockerfile and the checkout's Roller wheel, or pass
--template to use one that already includes them.

For ROCK, install providers/rock, configure ROCK_BASE_URL and pass
--provider rock --template IMAGE@sha256:DIGEST with a prepared Codex image.
"""

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KEY = "controlled-codex-fixture-key"
SEED = "seed-file-read-by-native-codex"
CONTEXT = "context-file-staged-by-roller"
SETUP = "setup-command-ran-in-workspace"
REPLY = "The files were copied."
PROMPT = "Copy seed.txt, note.txt and setup.txt together to the task output."
COMMAND = (
    "cat /roller/task/inputs/seed.txt /roller/task/context/note.txt setup.txt"
    " > /roller/task/outputs/result.txt && cat /roller/task/outputs/result.txt"
)


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if (
            self.path != "/v1/chat/completions"
            or self.headers.get("Authorization") != f"Bearer {KEY}"
        ):
            self.send_error(400)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["return_token_ids"] and body["logprobs"]
        choice = {"index": 0, "logprobs": {"content": [{"logprob": -0.25}]}}
        if not body.get("stream"):
            # The collector's logprobs-mode preflight uses two nonstreaming calls.
            choice["logprobs"]["content"][0]["top_logprobs"] = [
                {"logprob": -0.25},
                {"logprob": -1.25},
            ]
            payload = json.dumps(
                {"prompt_token_ids": [101], "choices": [choice]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
            return
        tool_results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if tool_results:
            assert all(marker in str(tool_results) for marker in (SEED, CONTEXT, SETUP))
            delta, reason, token_ids = {"content": REPLY}, "stop", [303]
        else:
            names = [tool["function"]["name"] for tool in body.get("tools", [])]
            name = next(
                (name for name in names if name.split("__")[-1] == "exec_command"), None
            )
            if name is None:
                self.send_error(400, "fixture expected an inline exec_command tool")
                return
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_copy",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps({"cmd": COMMAND}),
                        },
                    }
                ]
            }
            reason, token_ids = "tool_calls", [202]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if tool_results and "TIMEOUT_FIXTURE" in str(body["messages"]):
            self.wfile.flush()
            time.sleep(120)
            return
        usage = {"prompt_tokens": 3 if tool_results else 1, "completion_tokens": 1}
        self.wfile.write(
            b"data: "
            + json.dumps(
                {
                    "model": body["model"],
                    "prompt_token_ids": [101, 202, 102] if tool_results else [101],
                    "choices": [
                        {
                            **choice,
                            "delta": delta,
                            "finish_reason": reason,
                            "token_ids": token_ids,
                        }
                    ],
                    "usage": {**usage, "total_tokens": sum(usage.values())},
                }
            ).encode()
            + b"\n\ndata: [DONE]\n\n"
        )


def start_model(port):
    server = subprocess.Popen(
        [sys.executable, __file__, "--serve", str(port)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(50):
        if server.poll() is not None:
            raise RuntimeError("sandbox model fixture exited during startup")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("sandbox model fixture did not start")


def verify_removal(provider, instance_id):
    if provider == "rock":
        from roller.sandbox import load_sandbox_provider

        assert load_sandbox_provider("rock").is_removed(instance_id), (
            "ROCK still reports an allocated sandbox"
        )
        return
    from e2b import Sandbox, SandboxNotFoundException

    try:
        Sandbox.get_info(instance_id, request_timeout=20)
    except SandboxNotFoundException:
        return
    raise AssertionError("E2B still reports an allocated sandbox")


def run_case(directory, template, port, *, provider, timeout_case):
    from roller.capture import read_jsonl

    label = "timeout" if timeout_case else "success"
    task_dir = directory / label
    task_dir.mkdir()
    (task_dir / "seed.txt").write_text(SEED + "\n")
    (task_dir / "note.txt").write_text(CONTEXT + "\n")
    # The Chat Completions fixture consumes inline function declarations.
    (task_dir / "config.toml").write_text(
        'model_verbosity = "low"\n[features]\nincremental_tools = false\n'
    )
    shutil.copyfile(__file__, task_dir / "fixture.py")
    task_file = task_dir / "tasks.jsonl"
    task_file.write_text(
        json.dumps(
            {
                "id": label,
                "prompt": PROMPT + (" TIMEOUT_FIXTURE" if timeout_case else ""),
                "files": {
                    "inputs": ["seed.txt", "fixture.py"],
                    "input_mode": "copy",
                    "context": [
                        {"role": "custom", "source": "note.txt", "target": "note.txt"}
                    ],
                },
                "setup": [
                    f"printf '%s\\n' {shlex.quote(SETUP)} > setup.txt",
                    f"python3 fixture.py --start {port}",
                ],
            }
        )
        + "\n"
    )
    output = directory / "runs"
    run = output / label
    resources = run / ".sandbox-resources"
    sandbox_ids = set()
    command = [
        sys.executable,
        "-m",
        "roller",
        "collect",
        "--harness",
        "codex",
        "--tasks",
        str(task_file),
        "--model",
        "roller-fixture-model",
        "--output",
        str(output),
        "--run-name",
        label,
        "--parallel",
        "1",
        "--timeout",
        "50" if timeout_case else "90",
        "--sandbox-provider",
        provider,
        "--sandbox-template",
        template,
        "--codex-api-base",
        f"http://127.0.0.1:{port}/v1",
        "--codex-api-key-env",
        "ROLLER_CODEX_FIXTURE_KEY",
        "--codex-config",
        str(task_dir / "config.toml"),
        "--network",
        "none",
        "--codex-chat-completions",
        "--capture-calls",
        "--wire-trace",
        "full",
        "--capture-debug",
        "full",
        "--token-ids",
    ]
    env = {**os.environ, "ROLLER_CODEX_FIXTURE_KEY": KEY}
    with subprocess.Popen(command, env=env) as process:
        while process.poll() is None:
            for receipt in resources.glob("*.json"):
                try:
                    sandbox_ids.add(json.loads(receipt.read_text())["instance_id"])
                except FileNotFoundError:
                    pass
            time.sleep(0.1)
    assert len(sandbox_ids) == 1
    assert not list(resources.glob("*.json"))
    verify_removal(provider, sandbox_ids.pop())
    print(
        f"{label}: {provider} confirmed the allocated sandbox was removed", flush=True
    )
    assert process.returncode == int(timeout_case)

    (trace,) = run.rglob("trace.jsonl")
    sample = trace.parent
    info = json.loads((sample / "info.json").read_text())
    assert info["status"] == ("timeout" if timeout_case else "ok"), info
    assert info["provenance"]["sandbox_provider"] == provider
    assert info["provenance"]["sandbox_template"] == template
    assert info["provenance"]["sandbox_version"]
    if provider == "rock":
        assert info["provenance"]["sandbox_version"] == template.rsplit("@", 1)[1]
    assert info["provenance"]["codex_version"] == "codex-cli 0.172.0"
    assert info["provenance"]["input_manifest_digest"]
    assert info["provenance"]["context_manifest_digest"]
    assert (
        sample / "results" / "result.txt"
    ).read_text() == f"{SEED}\n{CONTEXT}\n{SETUP}\n"
    assert any(row["type"] == "session_meta" for row in read_jsonl(trace))
    assert SEED in trace.read_text()
    actf = (sample / "trace_ACTF.json").read_text()
    assert PROMPT in actf and (timeout_case or REPLY in actf)
    requests = [
        row
        for row in read_jsonl(sample / "wire_trace.jsonl")
        if row["kind"] == "request"
    ]
    assert len(requests) == 2
    assert all(row["path"] == "/v1/responses" for row in requests)
    assert all(row["upstream_path"] == "/v1/chat/completions" for row in requests)
    manifest = sample / info["runtime"]["capture"]["manifest"]
    capture = json.loads(manifest.read_text())
    calls = read_jsonl(manifest.with_name("calls.jsonl"))
    assert len(calls) == 2 and all(
        call["protocol"] == "openai-responses" for call in calls
    )
    assert calls[0]["capture_status"] == "complete"
    assert capture["capture_status"] == ("partial" if timeout_case else "complete"), (
        capture
    )
    tokens = read_jsonl(sample / "token_ids.jsonl")
    assert tokens[0]["completion_token_ids"] == [202] and tokens[0]["complete"]
    if timeout_case:
        assert calls[1]["capture_status"] == "partial"
    else:
        assert len(tokens) == 2
        assert tokens[1]["completion_token_ids"] == [303] and tokens[1]["complete"]
    print(
        f"{label}: staged input/context, native tool output, trace/ACTF, {len(calls)} Calls and {len(tokens)} token rows verified",
        flush=True,
    )


@contextmanager
def acceptance_template(wheel):
    from e2b import Template, default_build_logger

    wheel = wheel.resolve()
    dockerfile = Path(__file__).resolve().parents[1] / "docker/codex/Dockerfile"
    template = (
        Template(file_context_path=wheel.parent)
        .from_dockerfile(dockerfile.read_text())
        .copy(wheel.name, f"/tmp/{wheel.name}")
        .run_cmd(
            f"python3 -m pip install --break-system-packages /tmp/{wheel.name}"
            f" && rm /tmp/{wheel.name}",
            user="root",
        )
    )
    name = f"roller-codex-acceptance-{uuid.uuid4().hex[:8]}"
    try:
        build = Template.build(
            template, name=name, on_build_logs=default_build_logger()
        )
        yield build.template_id
    finally:
        Template.delete(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("e2b", "rock"), default="e2b")
    templates = parser.add_mutually_exclusive_group()
    templates.add_argument("--template")
    templates.add_argument("--wheel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--start", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve is not None:
        ThreadingHTTPServer(("127.0.0.1", args.serve), Model).serve_forever()
    elif args.start is not None:
        start_model(args.start)
    elif args.provider == "rock" and not args.template:
        parser.error("ROCK requires --template IMAGE@sha256:DIGEST")
    elif not (args.template or args.wheel) or args.output is None:
        parser.error("pass --template or --wheel, and --output")
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        # This copy serves only the collector's logprobs probe. Each task
        # starts its own model fixture inside its sandbox at the same URL.
        template = (
            acceptance_template(args.wheel)
            if args.wheel
            else nullcontext(args.template)
        )
        with (
            template as name,
            ThreadingHTTPServer(("127.0.0.1", 0), Model) as host_model,
        ):
            thread = threading.Thread(target=host_model.serve_forever, daemon=True)
            thread.start()
            try:
                for timeout_case in (False, True):
                    run_case(
                        directory,
                        name,
                        host_model.server_port,
                        provider=args.provider,
                        timeout_case=timeout_case,
                    )
            finally:
                host_model.shutdown()


if __name__ == "__main__":
    main()
