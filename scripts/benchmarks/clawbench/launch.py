"""Launch a private Chromium and the upstream ClawBench interceptor in Docker."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path("/tmp/roller-clawbench")


def serve():
    import uvicorn

    os.environ.update(CLAWBENCH_RECORDING_MODE="off", CLAWBENCH_DATA_DIR=str(DATA))
    import server

    server.EVAL_SCHEMA_PATH = DATA / "schema.json"
    handler = server.start_cdp_handler

    def watch_cdp(*args):
        try:
            handler(*args)
        finally:
            server.eval_interceptor_ready = False
            browser.terminate()

    server.start_cdp_handler = watch_cdp
    browser = subprocess.Popen(
        [
            "chromium",
            "--headless",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=9222",
            "--remote-allow-origins=http://127.0.0.1:9222",
            f"--user-data-dir={DATA}/profile",
            "about:blank",
        ]
    )

    # The upstream handler invokes /api/stop immediately after recording a hit.
    # Close the browser so that a model retry cannot submit a second request.
    @server.app.middleware("http")
    async def stop_browser(request, call_next):
        response = await call_next(request)
        if (DATA / "interception.json").exists():
            browser.terminate()
        return response

    try:
        uvicorn.run(server.app, host="127.0.0.1", port=7878)
    finally:
        browser.terminate()
        browser.wait(timeout=10)


def launch(schema):
    from clawbench.runner.run_support.task import prepare_personal_info

    DATA.mkdir(mode=0o700)
    (DATA / "schema.json").write_text(json.dumps(schema))
    info, _ = prepare_personal_info(
        ROOT / "shared",
        os.environ.get("CLAWBENCH_EMAIL", "alex.green@example.invalid"),
        os.environ.get("CLAWBENCH_EMAIL_PASSWORD", "unused-disposable-password"),
        DATA,
    )
    shutil.copytree(info, "my-info", dirs_exist_ok=True)
    with (DATA / "runtime.log").open("w") as output:
        process = subprocess.Popen(
            [sys.executable, __file__, "--serve"],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for _ in range(160):
        if process.poll() is not None:
            break
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:7878/api/status", timeout=1
            ) as reply:
                if json.load(reply)["eval_interceptor_ready"]:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    process.terminate()
    raise RuntimeError(
        "ClawBench CDP interceptor failed to start: "
        + (DATA / "runtime.log").read_text()[-1000:]
    )


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve()
    else:
        launch(json.loads(sys.argv[1]))
