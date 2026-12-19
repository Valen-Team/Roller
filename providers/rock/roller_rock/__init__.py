"""Roller entry point for the Alibaba ROCK v1 sandbox API."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import time
from contextlib import closing
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

from .sandbox import RockSandbox, _GatewayTimeout, remaining


class _MissingSandbox(RuntimeError):
    pass


class _Rejected(RuntimeError):
    pass


class RockProvider:
    def __init__(self):
        url = urlsplit(os.environ.get("ROCK_BASE_URL", ""))
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Set ROCK_BASE_URL to the HTTP(S) ROCK gateway base URL")
        self.url = url
        self.headers = {"X-Cluster": os.environ.get("ROCK_DEFAULT_CLUSTER", "default")}
        # A resumed run must release its allocations on the original gateway.
        scope = [url.geturl().rstrip("/"), self.headers["X-Cluster"]]
        self._scope = hashlib.sha256(json.dumps(scope).encode()).hexdigest()[:16]
        if key := os.environ.get("ROCK_API_KEY"):
            self.headers["X-API-Key"] = key

    def request(self, route, instance_id, *, request_timeout=30, upload=None, **fields):
        path = f"{self.url.path.rstrip('/')}/apis/envs/sandbox/v1/{route}"
        headers = {**self.headers, "ROUTE-KEY": instance_id}
        fields["sandbox_id"] = instance_id
        if route == "get_status":
            path += "?" + urlencode(fields)
            body = None
        elif upload is not None:
            body = _multipart(fields, upload, headers)
        else:
            headers["Content-Type"] = "application/json"
            body = json.dumps(fields).encode()
        connection = (
            http.client.HTTPSConnection
            if self.url.scheme == "https"
            else http.client.HTTPConnection
        )
        # One connection per request. Never redirect the gateway's credentials.
        with closing(
            connection(self.url.hostname, self.url.port, timeout=request_timeout)
        ) as conn:
            try:
                conn.request("GET" if body is None else "POST", path, body, headers)
                response = conn.getresponse()
                if not 200 <= response.status < 300:
                    error = (
                        _Rejected
                        if 400 <= response.status < 500 and response.status != 408
                        else http.client.HTTPException
                    )
                    raise error(f"ROCK {route} failed (HTTP {response.status})")
                data = json.load(response)
            except TimeoutError as exc:
                raise _GatewayTimeout(f"ROCK {route} timed out") from exc
        if data.get("status") != "Success":
            message = data.get("error")
            if message == f"Sandbox {instance_id} not found":
                raise _MissingSandbox(message)
            if message == f"Sandbox {instance_id} already exists":
                raise _Rejected(message)
            # Gateway error text can contain the command or its environment.
            raise RuntimeError(f"ROCK {route} failed for sandbox {instance_id}")
        return data["result"]

    def resolve(self, template):
        # ROCK accepts mutable tags but cannot resolve them to a build ID.
        match = re.fullmatch(r"[^@\s]+@(sha256:[0-9a-f]{64})", template)
        if not match:
            raise ValueError(
                "ROCK requires --sandbox-template IMAGE@sha256:<64 hex digits>"
            )
        return match[1]

    def _status(self, instance_id, timeout=30):
        status = self.request(
            "get_status",
            instance_id,
            include_all_states="true",
            request_timeout=timeout,
        )
        if status.get("sandbox_id") != instance_id:
            raise RuntimeError("ROCK returned a different sandbox ID")
        return status

    def _record(self, allocated, instance_id, *, uncertain_until=0):
        receipt = f"{self._scope}:{instance_id}:{uncertain_until}"
        try:
            allocated(receipt)
        except Exception:
            # SandboxRun cannot clean up a receipt it failed to write.
            self.remove(receipt)
            raise

    def create(self, template, version, *, name, lifetime, timeout, allocated):
        if self.resolve(template) != version:
            raise RuntimeError("ROCK image changed after preflight")
        instance_id = uuid4().hex
        deadline = time.monotonic() + timeout
        try:
            result = self.request(
                "start_async",
                instance_id,
                image=template,
                auto_clear_time_minutes=max(1, math.ceil(lifetime / 60)),
                auto_delete_seconds=0,
                startup_timeout=timeout,
                request_timeout=timeout,
            )
        except _Rejected:
            # A rejected ID may belong to another caller.
            raise
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            # A lost response can precede the first metadata write. Preserve
            # that uncertainty across restarts, up to the startup deadline.
            self._record(
                allocated, instance_id, uncertain_until=math.ceil(time.time() + timeout)
            )
            raise
        except Exception:
            self._record(allocated, instance_id)
            raise
        self._record(allocated, instance_id)
        if result.get("sandbox_id") != instance_id:
            raise RuntimeError("ROCK returned a different sandbox ID")
        while True:
            status = self._status(instance_id, remaining(deadline))
            state = status.get("state")
            for phase, detail in (status.get("status") or {}).items():
                if detail.get("status") in ("failed", "timeout"):
                    raise RuntimeError(f"ROCK startup {phase}: {detail['status']}")
            if state not in (None, "pending", "running"):
                raise RuntimeError(f"ROCK startup ended in state {state}")
            if status.get("is_alive") and state != "pending":
                image = status.get("image")
                if image and not image.endswith("@" + version):
                    raise RuntimeError("ROCK started a different image")
                return RockSandbox(self, instance_id, version)
            time.sleep(min(1, remaining(deadline)))

    def _parse_receipt(self, instance_id):
        scope, sandbox_id, uncertain_until = instance_id.split(":")
        if scope != self._scope:
            raise ValueError(
                "Restore the original ROCK_BASE_URL and ROCK_DEFAULT_CLUSTER to clean up this run"
            )
        return sandbox_id, int(uncertain_until)

    def is_removed(self, instance_id):
        """Check a recorded allocation without attempting another cleanup."""
        sandbox_id, _ = self._parse_receipt(instance_id)
        try:
            return self._status(sandbox_id).get("state") == "deleted"
        except _MissingSandbox:
            return True

    def remove(self, instance_id):
        self.destroy(*self._parse_receipt(instance_id))

    def destroy(self, instance_id, uncertain_until=0):
        for delay in (0, 0.25, 0.5, 1, 2):
            if delay:
                time.sleep(delay)
            try:
                state = self._status(instance_id).get("state")
                break
            except _MissingSandbox:
                if time.time() >= uncertain_until:
                    return
        else:
            # Raising leaves the receipt in place for cleanup on --resume.
            raise RuntimeError(
                f"ROCK start unconfirmed for {instance_id}, retry cleanup with --resume"
            )
        try:
            if state == "deleted":
                return
            if state not in ("stopped", "archived"):
                self.request("stop", instance_id)
            self.request("delete", instance_id)
        except _MissingSandbox:
            pass


def _multipart(fields, path, headers):
    """Stream ROCK's multipart upload with a known content length."""
    boundary = uuid4().hex
    prefix = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        for key, value in fields.items()
    )
    start = (
        prefix + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="transfer"\r\nContent-Type: application/octet-stream\r\n\r\n'
    ).encode()
    end = f"\r\n--{boundary}--\r\n".encode()
    headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    headers["Content-Length"] = str(len(start) + path.stat().st_size + len(end))

    def chunks():
        yield start
        with path.open("rb") as stream:
            while data := stream.read(1024 * 1024):
                yield data
        yield end

    return chunks()
