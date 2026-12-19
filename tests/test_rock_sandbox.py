"""Exercise the ROCK v1 wire format and run its Linux helpers as local processes."""

from __future__ import annotations

import http.client
import io
import json
import os
import subprocess
import sys
import time
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from roller_rock import RockProvider

from roller.sandbox import SandboxRun, SandboxTarget

DIGEST = "sha256:" + "a" * 64
IMAGE = f"registry.example:5000/roller@{DIGEST}"


class Gateway:
    def __init__(self, directory):
        self.directory = directory
        self.calls = []
        self.state = "running"
        self.image = IMAGE
        self.start_error = None
        self.phases = {}

    def request(self, method, path, body, headers):
        url = urlsplit(path)
        assert url.path.startswith("/prefix/apis/envs/sandbox/v1/")
        route = url.path.split("/")[-1]
        assert headers["X-Cluster"] == "test"
        assert headers["X-API-Key"] == "gateway-key"
        if method == "GET":
            assert route == "get_status"
            data = {name: item[0] for name, item in parse_qs(url.query).items()}
            assert data["include_all_states"] == "true"
        elif route == "upload":
            raw = b"".join(body)
            assert len(raw) == int(headers["Content-Length"])
            form = BytesParser().parsebytes(
                f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + raw
            )
            data = {
                part.get_param("name", header="Content-Disposition"): part.get_payload(
                    decode=True
                )
                for part in form.get_payload()
            }
            data["sandbox_id"] = data["sandbox_id"].decode()
        else:
            assert method == "POST"
            data = json.loads(body)
        self.calls.append((route, data))
        instance_id = data["sandbox_id"]
        assert headers["ROUTE-KEY"] == instance_id
        self.response = self.dispatch(route, instance_id, data)

    def dispatch(self, route, instance_id, data):
        result = {"sandbox_id": instance_id}
        if route == "start_async":
            if self.start_error == "lost":
                raise ConnectionResetError
            if self.start_error == "collision":
                return {
                    "status": "Failed",
                    "error": f"Sandbox {instance_id} already exists",
                }
        elif route == "get_status":
            if self.state == "missing":
                return {"status": "Failed", "error": f"Sandbox {instance_id} not found"}
            result.update(
                state=self.state,
                image=self.image,
                is_alive=self.state == "running",
                status=self.phases,
            )
        elif route == "stop":
            self.state = "stopped"
        elif route == "delete":
            assert self.state in ("stopped", "archived")
            self.state = "deleted"
        elif route == "upload":
            dest = Path(data["target_path"].decode())
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data["file"])
            result = {"success": True}
        elif route == "execute":
            assert data["shell"] is data["check"] is False
            argv = data["command"]
            if argv[0] == "python3":
                argv[0] = sys.executable
            cmd = subprocess.run(
                argv,
                cwd=data["cwd"] or self.directory,
                env={**os.environ, **data["env"]},
                timeout=data["timeout"],
                capture_output=True,
                text=True,
            )
            result = dict(
                exit_code=cmd.returncode, stdout=cmd.stdout, stderr=cmd.stderr
            )
        else:
            pytest.fail(f"unexpected ROCK route {route}")
        return {"status": "Success", "result": result}

    def getresponse(self):
        response = io.BytesIO(json.dumps(self.response).encode())
        response.status = 200
        return response

    def close(self):
        pass

    @property
    def routes(self):
        return [route for route, _ in self.calls]


@pytest.fixture
def rock(tmp_path, monkeypatch):
    monkeypatch.setenv("ROCK_BASE_URL", "https://gateway.example/prefix/")
    monkeypatch.setenv("ROCK_DEFAULT_CLUSTER", "test")
    monkeypatch.setenv("ROCK_API_KEY", "gateway-key")
    gateway = Gateway(tmp_path)
    monkeypatch.setattr("http.client.HTTPSConnection", lambda *args, **kwargs: gateway)
    provider = RockProvider()
    target = SandboxTarget("rock", IMAGE, provider.resolve(IMAGE))
    return SandboxRun(tmp_path, target, provider), gateway


def test_rock_lifecycle(rock, tmp_path):
    run, gateway = rock
    box = run.create("sample", lifetime=125, timeout=20)
    receipt = tmp_path / ".sandbox-resources/sample.json"
    record = json.loads(receipt.read_text())
    assert record["provider"] == "rock"
    assert box.instance_id in record["instance_id"]
    assert "gateway.example" not in receipt.read_text()
    assert "gateway-key" not in receipt.read_text()
    assert box.version == DIGEST
    assert gateway.calls[0] == (
        "start_async",
        {
            "image": IMAGE,
            "sandbox_id": box.instance_id,
            "auto_clear_time_minutes": 3,
            "auto_delete_seconds": 0,
            "startup_timeout": 20,
        },
    )
    run.close("sample", box)
    assert gateway.routes == [
        "start_async",
        "get_status",
        "get_status",
        "stop",
        "delete",
    ]
    assert not receipt.exists()
    box.close()
    gateway.state = "missing"
    box.close()
    assert run.provider.is_removed(record["instance_id"])
    gateway.state = "stopped"
    assert not run.provider.is_removed(record["instance_id"])
    assert gateway.routes.count("delete") == 1


@pytest.mark.parametrize("problem", ["lost", "collision", "failed", "image"])
def test_rock_start_failure(rock, problem):
    run, gateway = rock
    gateway.start_error = problem
    if problem == "failed":
        gateway.state = "pending"
        gateway.phases = {"pull": {"status": "failed"}}
    if problem == "image":
        gateway.image = "wrong:latest"
    with pytest.raises((RuntimeError, ConnectionResetError)):
        run.create("sample", 60, 10)
    if problem == "collision":
        assert gateway.routes == ["start_async"]
    else:
        assert gateway.routes[-2:] == ["stop", "delete"]


def test_rock_config(monkeypatch):
    for value in ("", "file:///tmp", "https://user:key@gateway.example"):
        monkeypatch.setenv("ROCK_BASE_URL", value)
        with pytest.raises(ValueError, match="ROCK_BASE_URL"):
            RockProvider()
    monkeypatch.setenv("ROCK_BASE_URL", "http://localhost:8000")
    with pytest.raises(ValueError, match="sha256"):
        RockProvider().resolve("image:latest")


@pytest.mark.parametrize("lost_response", [False, True])
def test_rock_releases_box_when_receipt_write_fails(rock, monkeypatch, lost_response):
    run, gateway = rock
    if lost_response:
        gateway.start_error = "lost"

    def full_disk(*args):
        raise OSError("disk full")

    monkeypatch.setattr("roller.sandbox.atomic_write_json", full_disk)
    with pytest.raises(OSError, match="disk full"):
        run.create("sample", 60, 10)
    assert gateway.routes[-2:] == ["stop", "delete"]


def test_rock_uncertain_start_retains_receipt_for_resume(rock, tmp_path, monkeypatch):
    run, gateway = rock
    gateway.start_error = "lost"
    gateway.state = "missing"
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        run.create("sample", 60, 10)
    receipt = tmp_path / ".sandbox-resources/sample.json"
    assert receipt.exists()
    gateway.state = "pending"
    SandboxRun(tmp_path, run.target, RockProvider()).cleanup()
    assert gateway.state == "deleted"
    assert not receipt.exists()


@pytest.mark.parametrize("setting", ["ROCK_BASE_URL", "ROCK_DEFAULT_CLUSTER"])
def test_rock_resume_checks_gateway_before_cleanup(
    rock, tmp_path, monkeypatch, setting
):
    run, gateway = rock
    run.create("sample", 60, 10)
    monkeypatch.setenv(
        setting, "https://other.example" if setting == "ROCK_BASE_URL" else "other"
    )
    with pytest.raises(ValueError, match="original ROCK_BASE_URL"):
        SandboxRun(tmp_path, run.target, RockProvider()).cleanup()
    assert gateway.routes == ["start_async", "get_status"]
    assert (tmp_path / ".sandbox-resources/sample.json").exists()
    run.cleanup()
    assert gateway.state == "deleted"


def test_rock_command_and_timeout(rock, tmp_path):
    run, gateway = rock
    (tmp_path / "json.py").write_text("raise ImportError('workspace module')")
    box = run.create("sample", 60, 10)
    argv = [
        "sh",
        "-c",
        'printf "%s" "$TEST:$1"; echo error >&2; exit 7',
        "sh",
        "$(echo whoops)",
    ]
    result = box.run(argv, cwd=str(tmp_path), env={"TEST": "a b"}, timeout=5)
    assert result.args == argv
    assert (result.returncode, result.stdout, result.stderr) == (
        7,
        "a b:$(echo whoops)",
        "error\n",
    )
    assert gateway.calls[-1][1]["cwd"] == str(tmp_path)
    assert "a b" not in gateway.calls[-1][1]["command"]
    with pytest.raises(subprocess.TimeoutExpired):
        box.run(["sleep", "30"], timeout=0.05)
    missing = box.run([str(tmp_path / "missing-binary")], timeout=5)
    assert missing.returncode == 127
    assert missing.stderr
    not_exec = box.run([str(tmp_path)], timeout=5)
    assert not_exec.returncode == 126


def test_rock_process(rock, tmp_path):
    run, _ = rock
    (tmp_path / "subprocess.py").write_text("raise ImportError('workspace module')")
    box = run.create("sample", 60, 10)
    log = tmp_path / "logs" / "turn.log"
    process = box.spawn(
        ["sh", "-c", 'echo "$TEST"; echo error >&2; exit 4'],
        env={"TEST": "value"},
        cwd=str(tmp_path),
        log_path=log,
    )
    assert process.wait(timeout=5) == process.wait() == 4
    process.kill()
    assert log.read_text() == "value\nerror\n"
    slow = box.spawn(["sh", "-c", "echo started; sleep 30"], log_path=log)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            slow.wait(timeout=0.5)
    finally:
        slow.kill()
    assert slow.wait() < 0
    assert log.read_text().endswith("started\n")


def test_rock_cancel_before_supervisor_starts(rock, tmp_path, monkeypatch):
    from roller_rock.sandbox import _START

    run, gateway = rock
    dispatch = gateway.dispatch

    def cancel_first(route, instance_id, data):
        command = data.get("command", [])
        if _START in command:
            root = Path(command[command.index(_START) + 2])
            (root / "cancel").touch()
        return dispatch(route, instance_id, data)

    monkeypatch.setattr(gateway, "dispatch", cancel_first)
    box = run.create("sample", 60, 10)
    marker = tmp_path / "started"
    process = box.spawn(["touch", str(marker)], log_path=tmp_path / "log")
    assert process.wait(timeout=3) == -9
    assert not marker.exists()


def test_rock_failed_download_preserves_previous_file(rock, tmp_path, monkeypatch):
    run, _ = rock
    box = run.create("sample", 60, 10)
    dest = tmp_path / "trace"
    dest.write_bytes(b"original")
    with pytest.raises(RuntimeError):
        box.download(str(tmp_path / "missing"), dest, timeout=5)
    assert dest.read_bytes() == b"original"
    source = tmp_path / "remote"
    source.write_bytes(b"x" * 524289)
    execute = box._execute

    def fail_second_page(argv, **options):
        if argv[-1] == "524288":
            raise ConnectionResetError
        return execute(argv, **options)

    monkeypatch.setattr(box, "_execute", fail_second_page)
    with pytest.raises(ConnectionResetError):
        box.download(str(source), dest, timeout=5)
    assert dest.read_bytes() == b"original"


@pytest.mark.parametrize("contents", [True, False])
def test_rock_files(rock, tmp_path, contents):
    run, _ = rock
    box = run.create("sample", 60, 10)
    source = tmp_path / "input"
    source.mkdir()
    (source / "empty").mkdir()
    file = source / "binary file"
    file.write_bytes(bytes(range(256)) * 2300)
    file.chmod(0o755)
    remote = tmp_path / "remote"
    box.upload(source, str(remote), contents=contents, timeout=10)
    parent = remote if contents else remote / "input"
    assert (parent / file.name).stat().st_mode & 0o111
    dest = tmp_path / "dest"
    box.download(str(parent), dest, contents=contents, timeout=10)
    output = dest if contents else dest / "input"
    assert (output / "empty").is_dir()
    assert (output / file.name).read_bytes() == file.read_bytes()
    box.upload(file, str(remote / "single"), timeout=10)
    assert (remote / "single").stat().st_mode & 0o111
    box.download(str(remote / "single"), dest / "single", timeout=10)
    assert (dest / "single").read_bytes() == file.read_bytes()


def test_rock_records_pending_box_before_polling(rock, tmp_path, monkeypatch):
    run, gateway = rock
    gateway.state = "pending"

    def ready(seconds):
        assert seconds > 0
        receipt = tmp_path / ".sandbox-resources/sample.json"
        assert (
            gateway.calls[0][1]["sandbox_id"]
            in json.loads(receipt.read_text())["instance_id"]
        )
        gateway.state = "running"

    monkeypatch.setattr("time.sleep", ready)
    run.create("sample", 60, 5)
    assert gateway.routes == ["start_async", "get_status", "get_status"]
    run.abort()
    assert gateway.state == "deleted"


def test_rock_timeouts_avoid_rollout_timeout_error(rock, tmp_path, monkeypatch):
    from roller_rock.sandbox import _POLL, remaining

    run, gateway = rock
    box = run.create("sample", 60, 10)
    with pytest.raises(RuntimeError, match="ROCK operation timed out"):
        remaining(0)

    dispatch = gateway.dispatch

    delay = 0.0

    def stall_poll(route, instance_id, data):
        if _POLL in data.get("command", []):
            if delay:
                time.sleep(delay)
            raise TimeoutError("socket timed out")
        return dispatch(route, instance_id, data)

    monkeypatch.setattr(gateway, "dispatch", stall_poll)
    process = box.spawn(["sleep", "30"], log_path=tmp_path / "poll.log")
    with pytest.raises(
        http.client.HTTPException, match="ROCK execute timed out"
    ) as exc:
        process.wait(timeout=60)
    assert not isinstance(exc.value, TimeoutError)
    delay = 0.02
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(timeout=0.01)
    monkeypatch.setattr(gateway, "dispatch", dispatch)
    process.kill()


def test_rock_cleanup_failures_do_not_mask_errors(rock, tmp_path, monkeypatch):
    from roller_rock.sandbox import _START

    run, _ = rock
    box = run.create("sample", 60, 10)
    execute = box._execute

    def broken_cleanup(argv, **options):
        if argv[0] in ("rm", "touch"):
            raise ConnectionResetError("cleanup lost")
        if _START in argv or argv[0] == "tar":
            raise RuntimeError("primary failure")
        return execute(argv, **options)

    monkeypatch.setattr(box, "_execute", broken_cleanup)
    with pytest.raises(RuntimeError, match="primary failure"):
        box.spawn(["true"], log_path=tmp_path / "spawn.log")
    with pytest.raises(RuntimeError, match="primary failure"):
        box.download(str(tmp_path), tmp_path / "out", contents=True, timeout=5)

    def fail_post_exit_rm(argv, **options):
        if argv[:2] == ["rm", "-rf"]:
            raise ConnectionResetError("rm failed")
        return execute(argv, **options)

    monkeypatch.setattr(box, "_execute", fail_post_exit_rm)
    done = box.spawn(["true"], log_path=tmp_path / "done.log")
    assert done.wait(timeout=5) == 0

    monkeypatch.setattr(box, "_execute", execute)
    slow = box.spawn(["sleep", "30"], log_path=tmp_path / "kill.log")
    real_wait = slow.wait
    monkeypatch.setattr(
        slow,
        "wait",
        lambda timeout=None: (_ for _ in ()).throw(
            subprocess.TimeoutExpired("ROCK sandbox command", timeout)
        ),
    )
    slow.kill()
    assert real_wait(timeout=5) < 0


@pytest.mark.skipif(
    not os.getenv("ROCK_TEST_IMAGE"), reason="requires a real ROCK gateway and image"
)
def test_rock_live(tmp_path):
    from roller.sandbox import load_sandbox_provider

    provider = load_sandbox_provider("rock")
    image = os.environ["ROCK_TEST_IMAGE"]
    target = SandboxTarget("rock", image, provider.resolve(image))
    run = SandboxRun(tmp_path, target, provider)
    box = run.create("smoke", lifetime=300, timeout=120)
    try:
        receipt = json.loads((tmp_path / ".sandbox-resources/smoke.json").read_text())
        assert not provider.is_removed(receipt["instance_id"])
        source = tmp_path / "source"
        source.mkdir()
        (source / "data").write_bytes(b"\x00\xff")
        box.upload(source, "/tmp/roller-smoke", contents=True, timeout=30)
        box.run(["test", "-f", "/tmp/roller-smoke/data"], timeout=10).check_returncode()
        log = tmp_path / "process.log"
        process = box.spawn(["sh", "-c", "echo ready"], log_path=log)
        assert process.wait(timeout=30) == 0
        assert log.read_text() == "ready\n"
        box.download(
            "/tmp/roller-smoke", tmp_path / "output", contents=True, timeout=30
        )
        assert (tmp_path / "output/data").read_bytes() == b"\x00\xff"
    finally:
        run.close("smoke", box)
    assert provider.is_removed(receipt["instance_id"])
