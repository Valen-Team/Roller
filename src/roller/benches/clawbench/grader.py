"""Container grader. A model's claim of success cannot replace CDP evidence."""

import json
import os
import re
import runpy
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _matches(expected, actual):
    if not expected:
        return True
    if isinstance(actual, list):
        return any(_matches(expected, entry) for entry in actual)
    return isinstance(actual, dict) and all(
        actual.get(k) == v for k, v in expected.items()
    )


def grade(workspace_path, mode):
    root = Path(workspace_path) / ".roller-clawbench"
    task = json.loads((root / "task.json").read_text())
    schema = task["eval_schema"]
    data = Path("/tmp/roller-clawbench")
    evidence = data / "interception.json"
    if not evidence.exists():
        with urllib.request.urlopen(
            "http://127.0.0.1:7878/api/status", timeout=5
        ) as reply:
            if not json.load(reply).get("eval_interceptor_ready"):
                raise RuntimeError("ClawBench interceptor unavailable")
        result = {"overall_score": 0.0, "intercepted": False, "passed": False}
        if mode == "judge":
            result.update(reward_lenient=0.0, reward_strict=0.0)
        return result
    intercept = json.loads(evidence.read_text())
    req = intercept["request"]
    if not (
        intercept.get("intercepted") is True
        and schema == intercept.get("schema")
        and re.search(schema["url_pattern"], req["url"])
        and schema["method"] == req["method"]
        and all(_matches(schema.get(k), req.get(k)) for k in ("params", "body"))
    ):
        raise RuntimeError("ClawBench interception does not match the task schema")
    if mode == "intercept":
        return {"overall_score": 1.0, "intercepted": True, "passed": True}

    verify = runpy.run_path(str(root / "verify.py"))
    config = {
        "base_url": os.environ["CLAWBENCH_JUDGE_BASE_URL"],
        "api_key": os.environ["CLAWBENCH_JUDGE_API_KEY"],
        "model": os.environ.get("CLAWBENCH_JUDGE_MODEL", "deepseek-v4-pro"),
        "api_type": os.environ.get("CLAWBENCH_JUDGE_API_TYPE", "openai-completions"),
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = {
            name: pool.submit(
                verify["call_judge_with_retries"],
                config,
                task["instruction"],
                intercept,
                context,
                verify["JUDGE_SYSTEM_" + name.upper()],
                limit,
            )
            for name, context, limit in (
                ("lenient", None, 800),
                ("strict", task.get("judge_context"), 4096),
            )
        }
        results = {k: call.result() for k, call in calls.items()}
    if any(r.get("match") is None or r.get("error") for r in results.values()):
        raise RuntimeError("ClawBench judge failed or returned no verdict")
    passed = results["lenient"]["match"]
    return {
        "overall_score": float(passed),
        "passed": passed,
        "intercepted": True,
        "reward_lenient": float(passed),
        "reward_strict": float(results["strict"]["match"]),
        "reason": {k: r["reason"] for k, r in results.items()},
    }
