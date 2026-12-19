"""Commands and file transfers over ROCK's synchronous execute and upload APIs."""

from __future__ import annotations

import base64
import http.client
import json
import tarfile
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from subprocess import CompletedProcess, TimeoutExpired
from uuid import uuid4

from roller.sandbox_files import unpack_archive

# ROCK's proxy can collapse command timeouts into an ordinary nonzero exit.
# Enforce the deadline inside the sandbox and stop the whole process group.
_RUN = """
import errno, json, os, signal, subprocess, sys
try:
    p = subprocess.Popen(sys.argv[2:], start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
except OSError as exc:
    code = 127 if exc.errno == errno.ENOENT else 126
    print(json.dumps([code, "", f"{exc}\\n"]))
    sys.exit()
try:
    out, err = p.communicate(timeout=float(sys.argv[1]))
    print(json.dumps([p.returncode, out.decode(errors="replace"), err.decode(errors="replace")]))
except subprocess.TimeoutExpired:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    print("null")
"""

# Detach a supervisor so the wire recorder can run alongside the agent.
# Only the supervisor signals its child, avoiding a PID read from sandbox files.
_START = """
import subprocess, sys
from pathlib import Path
root = Path(sys.argv[2])
(root / "log").touch()
subprocess.Popen([sys.executable, "-I", "-c", *sys.argv[1:]], start_new_session=True,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
"""
_SUPERVISE = """
import os, signal, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
if (root / "cancel").exists():
    (root / "exit.tmp").write_text(str(-signal.SIGKILL))
    (root / "exit.tmp").replace(root / "exit")
    sys.exit()
with (root / "log").open("wb") as log:
    try:
        p = subprocess.Popen(sys.argv[2:], start_new_session=True, stdout=log, stderr=log)
        while True:
            try:
                code = p.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if (root / "cancel").exists():
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    code = p.wait()
                    break
    except OSError as exc:
        log.write(str(exc).encode())
        code = 127
(root / "exit.tmp").write_text(str(code))
(root / "exit.tmp").replace(root / "exit")
"""
_POLL = """
import base64, json, sys
from pathlib import Path
root = Path(sys.argv[1])
status = root / "exit"
code = int(status.read_text()) if status.exists() else None
with (root / "log").open("rb") as log:
    log.seek(int(sys.argv[2]))
    data = log.read(262144)
print(json.dumps([code, base64.b64encode(data).decode()]))
"""
_READ = """
import base64, sys
with open(sys.argv[1], "rb") as stream:
    stream.seek(int(sys.argv[2]))
    print(base64.b64encode(stream.read(524288)).decode())
"""


class _GatewayTimeout(http.client.HTTPException):
    pass


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise RuntimeError("ROCK operation timed out")
    return seconds


class RockSandbox:
    def __init__(self, provider, instance_id, version):
        self.provider = provider
        self.instance_id = instance_id
        self.version = version

    def close(self):
        self.provider.destroy(self.instance_id)

    def _execute(self, argv, *, timeout, cwd=None, env=None, request_timeout=None):
        result = self.provider.request(
            "execute",
            self.instance_id,
            command=list(argv),
            shell=False,
            check=False,
            cwd=cwd,
            env=dict(env or {}),
            request_timeout=request_timeout or timeout + 5,
            timeout=timeout,
        )
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"ROCK helper failed (exit {result['exit_code']}): {result['stderr']}"
            )
        return result["stdout"]

    def run(self, argv, *, cwd=None, env=None, timeout):
        output = self._execute(
            ["python3", "-I", "-c", _RUN, str(timeout), *argv],
            cwd=cwd,
            env=env,
            timeout=timeout + 2,
        )
        result = json.loads(output)
        if result is None:
            raise TimeoutExpired(argv, timeout)
        return CompletedProcess(argv, *result)

    def spawn(self, argv, *, cwd=None, env=None, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        root = f"/tmp/roller-process-{uuid4().hex}"
        self._execute(["mkdir", "-m", "700", root], timeout=10)
        try:
            self._execute(
                ["python3", "-I", "-c", _START, _SUPERVISE, root, *argv],
                cwd=cwd,
                env=env,
                timeout=30,
            )
        except Exception:
            with suppress(Exception):
                self._execute(["touch", root + "/cancel"], timeout=10)
            raise
        return RockProcess(self, root, log_path)

    @contextmanager
    def _archive(self):
        remote = f"/tmp/roller-transfer-{uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory() as temporary:
            try:
                yield Path(temporary) / "transfer.tar.gz", remote
            finally:
                with suppress(Exception):
                    self._execute(["rm", "-f", remote], timeout=10)

    def _write(self, source, target, timeout):
        result = self.provider.request(
            "upload",
            self.instance_id,
            upload=source,
            target_path=target,
            request_timeout=timeout,
        )
        if not result["success"]:
            raise RuntimeError("ROCK upload failed")

    def upload(self, source, target, *, contents=False, timeout):
        deadline = time.monotonic() + timeout
        if source.is_file():
            self._write(source, target, remaining(deadline))
            self._execute(
                ["chmod", "--", f"{source.stat().st_mode & 0o777:o}", target],
                timeout=remaining(deadline),
            )
            return
        with self._archive() as (archive, remote):
            with tarfile.open(archive, "w:gz") as stream:
                stream.add(source, arcname="." if contents else source.name)
            self._write(archive, remote, remaining(deadline))
            self._execute(
                ["python3", "-m", "roller.sandbox_files", remote, target],
                timeout=remaining(deadline),
            )

    def _read(self, source, target, deadline):
        # The v1 read_file endpoint is text-only. Page binary output through
        # execute to avoid requiring an OSS bucket for collecting traces.
        target.parent.mkdir(parents=True, exist_ok=True)
        # A failed page must not overwrite a previously collected trace.
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staging = Path(temporary) / "download"
            with staging.open("wb") as stream:
                while True:
                    encoded = self._execute(
                        ["python3", "-I", "-c", _READ, source, str(stream.tell())],
                        timeout=remaining(deadline),
                    )
                    chunk = base64.b64decode(encoded.strip(), validate=True)
                    stream.write(chunk)
                    if len(chunk) < 524288:
                        break
            staging.replace(target)

    def download(self, source, target, *, contents=False, timeout):
        deadline = time.monotonic() + timeout
        if (
            not contents
            and self.run(["test", "-d", source], timeout=remaining(deadline)).returncode
        ):
            self._read(source, target, deadline)
            return
        path = PurePosixPath(source)
        directory, member = (source, ".") if contents else (str(path.parent), path.name)
        with self._archive() as (archive, remote):
            self._execute(
                ["tar", "-czf", remote, "-C", directory, "--", member],
                timeout=remaining(deadline),
            )
            self._read(remote, archive, deadline)
            unpack_archive(archive, target)


class RockProcess:
    def __init__(self, box, root, log_path):
        self.box = box
        self.root = root
        self.log_path = log_path
        self.offset = 0
        self.code = None

    def wait(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        while self.code is None:
            limit = 30 if deadline is None else min(30, deadline - time.monotonic())
            if limit <= 0:
                raise TimeoutExpired("ROCK sandbox command", timeout)
            try:
                output = self.box._execute(
                    ["python3", "-I", "-c", _POLL, self.root, str(self.offset)],
                    timeout=30,
                    request_timeout=limit,
                )
            except _GatewayTimeout as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutExpired("ROCK sandbox command", timeout) from exc
                raise
            code, encoded = json.loads(output)
            chunk = base64.b64decode(encoded, validate=True)
            with self.log_path.open("ab") as log:
                log.write(chunk)
            self.offset += len(chunk)
            if len(chunk) == 262144:
                continue
            if code is not None:
                self.code = code
                with suppress(Exception):
                    self.box._execute(["rm", "-rf", self.root], timeout=10)
            else:
                time.sleep(
                    0.25
                    if deadline is None
                    else max(0, min(0.25, deadline - time.monotonic()))
                )
        return self.code

    def kill(self):
        if self.code is None:
            self.box._execute(["touch", self.root + "/cancel"], timeout=10)
            with suppress(TimeoutExpired):
                self.wait(timeout=10)
