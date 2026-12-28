"""Private Claw-Eval sidecar. Only the task-declared tools are exposed via MCP."""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from claw_eval.models.task import TaskDefinition

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "dispatches.jsonl"
os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"


def serve(task):
    import uvicorn
    from claw_eval.models.content import ToolUseBlock
    from claw_eval.runner.dispatcher import ToolDispatcher
    from claw_eval.runner.services import ServiceManager
    from mcp import types
    from mcp.server import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route

    endpoints = {t.tool_name: t for t in task.tool_endpoints}
    dispatcher = ToolDispatcher(endpoints)
    server = Server("claweval")
    LOG.touch()

    @server.list_tools()
    async def tools():
        return [
            types.Tool(
                name=t.name, description=t.description, inputSchema=t.input_schema
            )
            for t in task.tools
            if t.name in endpoints
        ]

    @server.call_tool()
    async def call(name, arguments):
        block = ToolUseBlock(id=uuid.uuid4().hex, name=name, input=arguments)
        result, event = await asyncio.to_thread(
            dispatcher.dispatch, block, task.task_id
        )
        with LOG.open("a") as output:
            output.write(event.model_dump_json() + "\n")
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=t.text) for t in result.content
            ],
            isError=result.is_error,
        )

    manager = StreamableHTTPSessionManager(server, stateless=True, json_response=True)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            yield
        dispatcher.close()

    async def health(_request):
        return JSONResponse({"task_id": task.task_id})

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health),
            Mount("/", app=manager.handle_request),
        ],
    )
    with ServiceManager(
        task.services, cwd=ROOT, mock_today=task.environment.mock_today
    ) as services:
        services.reset_all()
        uvicorn.run(app, host="127.0.0.1", port=9456)


def start(task):
    log = ROOT / "services.log"
    with log.open("w") as out:
        child = subprocess.Popen(
            [sys.executable, __file__, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 20 + sum(s.ready_timeout for s in task.services)
    while child.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:9456/health", timeout=1
            ) as response:
                if json.load(response)["task_id"] == task.task_id:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("Claw-Eval services failed to start: " + log.read_text()[-1200:])


def snapshot(task):
    import httpx

    audit = {}
    with httpx.Client(trust_env=False, timeout=5) as client:
        client.get("http://127.0.0.1:9456/health").raise_for_status()
        for svc in task.services:
            if svc.reset_endpoint:
                url = svc.reset_endpoint.rsplit("/reset", 1)[0] + "/audit"
                response = client.get(url)
                response.raise_for_status()
                audit[svc.name] = response.json()
    (ROOT / "evidence.json").write_text(
        json.dumps(
            {
                "audit": audit,
                "dispatches": [
                    json.loads(line) for line in LOG.read_text().splitlines()
                ],
            }
        )
    )


def user(task):
    from claw_eval.models.message import Message
    from claw_eval.runner.user_agent import UserAgent

    def setting(key):
        return (
            os.environ.get(f"CLAW_EVAL_USER_{key}")
            or os.environ[f"CLAW_EVAL_JUDGE_{key}"]
        )

    agent = UserAgent(
        model_id=setting("MODEL"),
        base_url=setting("BASE_URL"),
        api_key=setting("API_KEY"),
    )
    history = json.loads((ROOT / "conversation.json").read_text())
    reply = agent.generate_response(
        task.user_agent.persona, [Message(**turn) for turn in history]
    )
    print(json.dumps({"reply": reply}, ensure_ascii=False))


if __name__ == "__main__":
    os.chdir(ROOT)
    action = {"start": start, "serve": serve, "snapshot": snapshot, "user": user}[
        sys.argv[1]
    ]
    action(TaskDefinition.from_yaml(ROOT / "task.yaml"))
