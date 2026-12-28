"""Keep mock service data and the simulated user's persona out of the agent container."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from roller.benches.claw_common import read_mapping, relative, source
from roller.benches.claw_eval import JUDGE_ENV
from roller.benches.grading import GradedHarness

ROOT = "/opt/roller/claw-eval"


def _fixtures(root, task_path, data):
    files = set()
    for service in data.get("services", []):
        env = service.get("env", {})
        for variable, value in env.items():
            if isinstance(value, str) and value.startswith("tasks/"):
                path = root / relative(value)
                if variable == "DOCUMENTS_BASE_DIR":
                    # Only PDFs in fixtures are needed, not task.yaml or grader.py.
                    path /= "fixtures"
                files.add(source(root, path))
        # The original Chinese tasks use the service's built-in default path.
        if not env and not service["name"].startswith("web_real"):
            for name in data.get("sandbox_files") or data.get("environment", {}).get(
                "fixtures", []
            ):
                files.add(source(root, task_path.parent / relative(name)))
    return sorted(files)


def _check(process):
    if process.returncode:
        raise RuntimeError(
            "Claw-Eval sidecar: " + (process.stderr or process.stdout)[-1200:]
        )
    return process.stdout


class ClawEvalGradedHarness(GradedHarness):
    def _run_turns(self, session, request, started):
        meta = self.binding.metadata
        if not meta["services"] and not meta["max_rounds"]:
            return super()._run_turns(session, request, started)

        runtime = self.inner.runtime
        name = session.container + "-claw-eval"
        task_id = meta["upstream_task_id"]
        task_path = next(
            Path(path)
            for path, target in self.binding.grade.stage
            if target == f".roller-claw-eval/tasks/{task_id}/task.yaml"
        )
        root = task_path.parents[2]
        data = read_mapping(root, task_path)
        command = runtime.start_args(
            name,
            network=f"container:{session.container}",
            labels={"ai.roller.harness": "claw-eval"},
            user="0",
        )
        if meta["web_search"]:
            command.extend(["-e", "SERP_DEV_KEY"])
        command.extend(
            ["--entrypoint", "sleep", self.inner.config.docker_image, "infinity"]
        )

        def remaining():
            seconds = request.timeout_seconds - (time.monotonic() - started)
            if seconds <= 0:
                raise TimeoutError("Claw-Eval task deadline reached")
            return seconds

        def sidecar(action, variables=()):
            options = [
                arg for key in variables if os.environ.get(key) for arg in ("-e", key)
            ]
            return _check(
                runtime.exec(
                    name,
                    ["python3", f"{ROOT}/services.py", action],
                    options=options,
                    timeout=remaining(),
                )
            )

        def upload(path, destination):
            _check(runtime.copy_in(path, name, destination, timeout=remaining()))

        try:
            _check(runtime.run(command, timeout=remaining()))
            upload(task_path, f"{ROOT}/task.yaml")
            for path in _fixtures(root, task_path, data):
                destination = f"{ROOT}/{path.relative_to(root)}"
                _check(
                    runtime.exec(
                        name,
                        ["mkdir", "-p", str(Path(destination).parent)],
                        timeout=remaining(),
                    )
                )
                upload(path, destination)
            if meta["services"]:
                sidecar("start")

            with tempfile.TemporaryDirectory() as tmp:
                if meta["max_rounds"]:
                    (prompt,) = self._prompts(request)
                    history = [{"role": "user", "content": data["prompt"]["text"]}]
                    user_env = tuple(k.replace("_JUDGE_", "_USER_") for k in JUDGE_ENV)
                    for index in range(meta["max_rounds"] + 1):
                        turn = session.send(prompt, remaining())
                        if index == meta["max_rounds"]:
                            break
                        history.append({"role": "assistant", "content": turn.content})
                        conversation = Path(tmp) / "conversation.json"
                        conversation.write_text(json.dumps(history), encoding="utf-8")
                        upload(conversation, f"{ROOT}/conversation.json")
                        output = sidecar("user", (*JUDGE_ENV, *user_env))
                        reply = json.loads(output.splitlines()[-1])["reply"]
                        if not reply:
                            break
                        prompt = "[user_agent]\n" + reply
                        history.append({"role": "user", "content": prompt})
                else:
                    super()._run_turns(session, request, started)
                if meta["services"]:
                    sidecar("snapshot")
                    evidence = Path(tmp) / "evidence.json"
                    _check(
                        runtime.copy_out(
                            name, f"{ROOT}/evidence.json", evidence, timeout=remaining()
                        )
                    )
                    _check(
                        runtime.copy_in(
                            evidence,
                            session.container,
                            "/tmp/claw-eval-evidence.json",
                            timeout=remaining(),
                        )
                    )
        finally:
            runtime.remove(name, timeout=30)
