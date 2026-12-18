"""Exercise the collector and ROCK provider over HTTP without a live cluster."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from test_rock_sandbox import DIGEST, IMAGE, Gateway

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def test_collect_rock_releases_failed_start(tmp_path):
    # The main test environment installs only roller-agent[test]. Expose the
    # checkout's entry point to a fresh CLI process without installing a wheel.
    plugin = Path(__file__).resolve().parents[1] / "providers" / "rock"
    project = tomllib.loads((plugin / "pyproject.toml").read_text())["project"]
    entry = project["entry-points"]["roller.sandbox_providers"]["rock"]
    metadata = tmp_path / f"roller_rock-{project['version']}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Name: {project['name']}\nVersion: {project['version']}\n"
    )
    (metadata / "entry_points.txt").write_text(
        f"[roller.sandbox_providers]\nrock = {entry}\n"
    )
    gateway = Gateway(tmp_path)
    gateway.state = "pending"
    gateway.phases = {"pull": {"status": "failed"}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Never expose Gateway's local command or upload helpers over HTTP.
            route = urlsplit(self.path).path.rsplit("/", 1)[-1]
            if route not in {"start_async", "get_status", "stop", "delete"}:
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            gateway.request(self.command, self.path, body, self.headers)
            reply = gateway.getresponse().read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        do_POST = do_GET

    (tmp_path / "tasks.jsonl").write_text('{"id":"sample","prompt":"Say hello"}\n')
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "roller",
                    "collect",
                    "--tasks",
                    "tasks.jsonl",
                    "--harness",
                    "codex",
                    "--model",
                    "test",
                    "--codex-api-base",
                    "https://model.example/v1",
                    "--sandbox-provider",
                    "rock",
                    "--sandbox-template",
                    IMAGE,
                    "--output",
                    "runs",
                    "--run-name",
                    "integration",
                    "--retries",
                    "0",
                ],
                cwd=tmp_path,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(
                        filter(
                            None,
                            [str(tmp_path), str(plugin), os.environ.get("PYTHONPATH")],
                        )
                    ),
                    "ROCK_BASE_URL": f"http://127.0.0.1:{server.server_port}/prefix",
                    "ROCK_DEFAULT_CLUSTER": "test",
                    "ROCK_API_KEY": "gateway-key",
                    "OPENAI_API_KEY": "fixture-model-key",
                },
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            server.shutdown()
            worker.join()
    assert result.returncode == 1, result.stderr
    assert "ROCK startup pull: failed" in result.stderr
    assert gateway.routes == [
        "start_async",
        "get_status",
        "get_status",
        "stop",
        "delete",
    ]
    assert len({data["sandbox_id"] for _, data in gateway.calls}) == 1
    run = tmp_path / "runs/integration"
    assert not list((run / ".sandbox-resources").glob("*.json"))
    info = (run / "info.json").read_text()
    config = json.loads(info)["configuration"]["codex"]
    assert config["sandbox_provider"] == "rock"
    assert config["sandbox_template"] == IMAGE
    assert config["sandbox_version"] == DIGEST
    assert "gateway-key" not in info
