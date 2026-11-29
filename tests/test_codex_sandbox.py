import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from roller.cli.collect import _collect
from roller.cli.parser import _build_parser
from roller.harnesses.codex_config import CODEX_HOME_CONTAINER_PATH


@pytest.mark.parametrize("timeout", [False, True])
def test_remote_codex_collects_and_releases_the_workspace(
    tmp_path, monkeypatch, timeout
):
    (tmp_path / "seed.txt").write_text("input data")
    (tmp_path / "notes.md").write_text("context data")
    settings = tmp_path / "custom.toml"
    settings.write_text('model_verbosity = "low"\n')
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "id": "task",
                "prompt": "Read seed.txt",
                "files": {
                    "inputs": ["seed.txt"],
                    "input_mode": "copy",
                    "context": [
                        {"role": "custom", "source": "notes.md", "target": "notes.md"}
                    ],
                },
                "setup": ["test -f seed.txt"],
            }
        )
        + "\n"
    )
    commands = []
    uploads = {}
    stops = []
    trace = f"{CODEX_HOME_CONTAINER_PATH}/sessions/rollout.jsonl"
    events = [
        {"type": "session_meta", "payload": {"id": "thread"}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Read seed.txt"}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done"}],
            },
        },
    ]

    def run(argv, *, cwd, env, timeout):
        commands.append((argv, cwd))
        stdout = ""
        if argv == ["codex", "--version"]:
            stdout = "codex-cli 0.172.0"
        elif argv[:2] == ["python3", "-c"]:
            stdout = trace
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    def upload(source, target, *, contents, timeout):
        uploads[target] = (
            {p.name: p.read_text() for p in source.iterdir() if p.is_file()}
            if contents
            else source.read_text()
        )

    def download(source, target, *, contents, timeout):
        if source == trace:
            target.write_text("".join(json.dumps(event) + "\n" for event in events))
        else:
            assert source == "/roller/workspace/outputs" and contents
            (target / "answer.txt").write_text("output data")

    process = Mock()
    process.wait.return_value = 0
    if timeout:
        process.wait.side_effect = subprocess.TimeoutExpired("codex", 10)
    process.kill.side_effect = lambda: stops.append("kill")
    box = Mock(
        spec=["run", "upload", "download", "spawn", "route_http", "close", "version"],
        version="template-build",
        run=Mock(side_effect=run),
        upload=Mock(side_effect=upload),
        download=Mock(side_effect=download),
        spawn=Mock(return_value=process),
        route_http=Mock(return_value="https://relay.example/v1"),
        close=Mock(side_effect=lambda: stops.append("close")),
    )
    provider = Mock()
    provider.resolve.return_value = box.version

    def create(template, version, *, name, lifetime, timeout, allocated):
        assert template == "codex-template" and version == box.version
        allocated("owned-instance")
        return box

    provider.create.side_effect = create
    monkeypatch.setenv("ROLLTEST_CODEX_KEY", "local-fixture-key")
    monkeypatch.setattr(
        "roller.cli.collect.load_sandbox_provider", lambda name: provider
    )
    monkeypatch.setattr(
        "roller.cli.collect._docker_preflight", Mock(side_effect=AssertionError)
    )
    output = tmp_path / "runs"
    args = _build_parser().parse_args(
        [
            "collect",
            "--harness",
            "codex",
            "--tasks",
            str(tasks),
            "--model",
            "test-model",
            "--sandbox-provider",
            "stub",
            "--sandbox-template",
            "codex-template",
            "--codex-api-base",
            "https://model.example/v1",
            "--codex-api-key-env",
            "ROLLTEST_CODEX_KEY",
            "--codex-config",
            str(settings),
            "--wire-trace",
            "off",
            "--output",
            str(output),
            "--run-name",
            "codex-test",
        ]
    )
    assert _collect(args) == int(timeout)
    root = output / "codex-test"
    assert not list((root / ".sandbox-resources").glob("*.json"))
    assert stops == (["kill", "close"] if timeout else ["close"])
    assert uploads["/roller/task/inputs"] == {"seed.txt": "input data"}
    assert uploads["/roller/task/context"] == {"notes.md": "context data"}
    assert uploads[f"{CODEX_HOME_CONTAINER_PATH}/config.toml"] == settings.read_text()
    assert (["/bin/bash", "-lc", "test -f seed.txt"], "/roller/workspace") in commands
    (argv,), kwargs = box.spawn.call_args
    assert argv[:2] == ["codex", "exec"]
    assert 'model_providers.roller_api.base_url="https://relay.example/v1"' in argv
    assert kwargs["env"]["OPENAI_API_KEY"] == "sandbox-relay"
    assert "local-fixture-key" not in kwargs["env"].values()
    run_info = json.loads((root / "info.json").read_text())
    configuration = run_info["configuration"]["codex"]
    assert configuration["sandbox_version"] == box.version
    assert "docker_image" not in configuration
    (sample_trace,) = root.rglob("trace_ACTF.json")
    sample = sample_trace.parent
    info = json.loads((sample / "info.json").read_text())
    assert info["status"] == ("timeout" if timeout else "ok")
    assert info["provenance"]["sandbox_version"] == box.version
    assert info["provenance"]["codex_version"] == "codex-cli 0.172.0"
    assert (sample / "results/answer.txt").read_text() == "output data"


def test_sandbox_wire_keeps_codex_responses_options(tmp_path: Path, monkeypatch):
    from roller import responses_bridge, sandbox_wire

    proxy = Mock(
        proxy_base_url="http://127.0.0.1:1",
        recording_error=None,
        responses_request_count=2,
    )
    constructor = Mock(return_value=proxy)
    monkeypatch.setattr(sandbox_wire, "WireTraceProxy", constructor)
    (tmp_path / "stop").touch()
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "api_base": "https://model.example/v1",
                "calls": True,
                "token_ids": True,
                "codex": {
                    "mode": "full",
                    "encrypted_content_retries": 3,
                    "responses_image_detail": "high",
                    "responses_tool_images_as_user": True,
                    "chat_completions": True,
                },
            }
        )
    )
    sandbox_wire.main(tmp_path)
    settings = constructor.call_args.kwargs
    assert settings["chat_bridge"] is responses_bridge
    assert settings["capture_identity_header"] == "thread-id"
    assert settings["responses_tools_path"] == tmp_path / "tools_capture.jsonl"
    assert settings["responses_image_detail"] == "high"
    assert settings["responses_tool_images_as_user"] is True
    assert settings["encrypted_content_retries"] == 3
    assert settings["token_ids_path"] == tmp_path / "token_ids.jsonl"
    proxy.write_tools.assert_called_once_with(
        {"kind": "codex_tools_complete", "request_count": 2}
    )
