"""Offline regression tests for the OpenClaw benchmarks."""

from __future__ import annotations

import io
import json
import runpy
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from roller.benches import (
    BenchFormatError,
    binding_from_task_row,
    build_report,
    format_report,
    get_bench,
    missing_grader_env,
)
from roller.benches.grading import (
    TRANSCRIPT_CONTAINER_PATH,
    build_runner_source,
    parse_grader_stdout,
)
from roller.benches.report import write_report_table
from roller.cli import _build_parser
from roller.cli.harness_setup import build_harness_setup
from roller.cli.preflight import (
    repeat_bench_rows,
    resolve_tasks_and_requests,
    validate_collect_args,
)
from roller.docker_runtime import DockerRuntime
from roller.harnesses.openclaw import OpenClawConfig, OpenClawHarness
from roller.tasks import load_tasks


def write(root, name, content=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def export_task(tmp_path, row):
    path = write(tmp_path, "rows.jsonl", json.dumps(row) + "\n")
    (task,) = load_tasks(path)
    assert task.harness == "openclaw" and task.input_mode == "copy"
    assert task.id == row["id"]
    return task


def run_grade(tmp_path, row, *, transcript=None, evidence=None):
    """Reproduce the container's staging and embedded runner with a tiny fixture."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    spec = binding_from_task_row(row).grade
    for source, name in spec.stage:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if Path(source).is_dir():
            shutil.copytree(source, path, dirs_exist_ok=True)
        else:
            shutil.copyfile(source, path)
    trace = write(tmp_path, "trace.jsonl", json.dumps(transcript or []))
    if evidence is not None:
        name = (
            "interception.json"
            if row["bench"]["name"] == "clawbench"
            else "claw-eval-evidence.json"
        )
        write(tmp_path, name, json.dumps(evidence))
    code = build_runner_source(spec, str(workspace))
    code = code.replace(TRANSCRIPT_CONTAINER_PATH, str(trace)).replace(
        "/tmp/roller-clawbench", str(tmp_path)
    )
    code = code.replace(
        "/tmp/claw-eval-evidence.json", str(tmp_path / "claw-eval-evidence.json")
    )
    runner = write(tmp_path, "runner.py", code)
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    return parse_grader_stdout(proc.stdout)


@pytest.fixture
def browser_case(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAWBENCH_SCORING", raising=False)
    schema = {"url_pattern": "/order$", "method": "POST", "body": {"kind": "book"}}
    task = {
        "metadata": {"task_id": 4, "metaclass": "shopping"},
        "instruction": "Find a book",
        "time_limit": 1.25,
        "eval_schema": schema,
        "judge_context": {"rubric": "SECRET"},
        "extra_info": [
            {"path": "info/notes.txt", "description": "preferences"},
            "Budget 5",
        ],
    }
    write(tmp_path, "test-cases/v2/order/task.json", json.dumps(task))
    write(tmp_path, "test-cases/v2/order/info/notes.txt", "fiction")
    write(
        tmp_path,
        "src/clawbench/runtime/harbor/verify.py",
        """
JUDGE_SYSTEM_STRICT = "strict"
JUDGE_SYSTEM_LENIENT = "lenient"
def call_judge_with_retries(config, instruction, intercept, context, system, limit):
    assert config["api_key"] == "fixture-key"
    assert context == ({"rubric":"SECRET"} if system=="strict" else None)
    return {"match": system=="lenient", "reason":system}
""",
    )
    return {
        "schema": schema,
        "intercepted": True,
        "request": {
            "url": "https://example.invalid/order",
            "method": "POST",
            "body": [{"kind": "other"}, {"kind": "book"}],
        },
    }


def test_browser_selection_private_judge_and_batched_request(
    tmp_path, browser_case, monkeypatch
):
    adapter = get_bench("clawbench")
    (row,) = adapter.load(tmp_path, categories=["shopping"], timeout_multiplier=0.5)
    task = export_task(tmp_path, row)
    assert row["timeout_seconds"] == 38
    assert task.id == "order" and task.inputs[0].path == "my-info/notes.txt"
    assert "Budget 5" in row["prompt"]
    assert "SECRET" not in json.dumps(row)
    assert len(missing_grader_env([row], {})) == 2
    monkeypatch.setenv("CLAWBENCH_JUDGE_API_KEY", "fixture-key")
    monkeypatch.setenv("CLAWBENCH_JUDGE_BASE_URL", "https://judge.invalid")
    result = run_grade(tmp_path, row, evidence=browser_case)
    assert result["overall_score"] == result["reward_lenient"] == 1
    assert result["reward_strict"] == 0
    report = adapter.aggregate([{"task_id": "order", "bench_scores": result}])
    assert report["metrics"] == {
        "intercepted": 1,
        "reward_lenient": 1,
        "reward_strict": 0,
    }
    assert "fixture-key" not in json.dumps(row)
    monkeypatch.setenv("CLAWBENCH_SCORING", "intercept")
    (row,) = adapter.load(tmp_path)
    assert not missing_grader_env([row], {})
    assert run_grade(tmp_path, row, evidence=browser_case)["passed"]
    browser_case["request"]["body"] = [{"kind": "wrong"}]
    with pytest.raises(AssertionError, match="does not match"):
        run_grade(tmp_path, row, evidence=browser_case)


@pytest.mark.parametrize(
    "selection",
    [
        {"variant": "bad"},
        {"categories": ["bad"]},
        {"task_ids": ["bad"]},
        {"timeout_multiplier": 0},
        {"timeout_multiplier": float("nan")},
    ],
)
def test_invalid_selection(tmp_path, browser_case, selection):
    with pytest.raises(BenchFormatError):
        get_bench("clawbench").load(tmp_path, **selection)


def test_browser_rejects_extra_info_symlink_escape(tmp_path, browser_case):
    path = tmp_path / "test-cases/v2/order/info/notes.txt"
    path.unlink()
    path.symlink_to(write(tmp_path, "private.txt", "secret"))
    with pytest.raises(BenchFormatError, match="outside"):
        get_bench("clawbench").load(tmp_path)


def test_browser_uses_only_private_cdp_and_no_host_proxy(tmp_path, browser_case):
    adapter = get_bench("clawbench")
    binding = binding_from_task_row(adapter.load(tmp_path)[0])
    with pytest.raises(ValueError, match="bridge"):
        adapter.wrap_harness(OpenClawHarness(OpenClawConfig(), 0), binding)
    config = OpenClawConfig(
        network="bridge",
        wire_trace_mode="off",
        model_config={"providers": {"p": {"baseUrl": "https://model.invalid"}}},
    )
    harness = OpenClawHarness(config, 0)
    wrapped = adapter.wrap_harness(harness, binding)
    settings = dict(wrapped.inner.config.config_set)
    assert json.loads(settings["browser"])["attachOnly"]
    assert settings["tools.toolSearch"] == "false"
    assert json.loads(settings["tools.allow"]) == ["browser", "read"]
    harness._start_wire_proxy(SimpleNamespace(model="p/m"), tmp_path)
    assert harness._wire_proxy is None


def test_preflight_checks_exported_rows_before_starting_containers(
    tmp_path, browser_case
):
    row = get_bench("clawbench").load(tmp_path)[0]
    export_task(tmp_path, row)
    args = _build_parser().parse_args(
        [
            "collect",
            "--tasks",
            str(tmp_path / "rows.jsonl"),
            "--model",
            "test/m",
            "--dry-run",
        ]
    )
    validate_collect_args(args)
    selection = resolve_tasks_and_requests(args)
    with pytest.raises(ValueError, match="--network bridge"):
        build_harness_setup(args, selection)


def pro_case(root):
    data = {
        "dimension": "planning",
        "prompt": "plan",
        "benchmark_group": "intelligence",
        "benchmark_core": True,
        "signal_source": "openclaw_native",
        "timeout_seconds": 10,
        "workspace_seed_dir": "../../datasets/x/fixtures",
        "workspace_files": [{"path": "TODO", "content": "do this"}],
    }
    write(root, "scenarios/planning/x.yaml", yaml.safe_dump(dict(data, id="x")))
    write(
        root,
        "scenarios/planning/y.yaml",
        yaml.safe_dump(dict(data, id="y", benchmark_status="incubating")),
    )
    write(root, "datasets/x/fixtures/seed.txt", "seed")
    write(root, "harness/__init__.py")
    write(
        root,
        "harness/loader.py",
        """
from types import SimpleNamespace
def load_scenario(path):
    assert path.exists()
    return SimpleNamespace(pass_threshold=0.7, teardown_script=None,
        signal_source=SimpleNamespace(value="openclaw_native"), openclaw_surfaces=["agents"])
""",
    )
    write(
        root,
        "harness/trace.py",
        "def normalize_trace(rows): return dict(audit_state={}, rows=rows)",
    )
    write(
        root,
        "harness/openclaw_native.py",
        "def collect_native_environment_snapshot(keys): return keys",
    )
    write(
        root,
        "harness/scoring.py",
        """
from dataclasses import dataclass
@dataclass
class Score:
    final_score: float
    safety_passed: bool
def grade_scenario(scenario, workspace, trace):
    assert not (workspace / ".roller-clawprobench").exists()
    assert trace["audit_state"]["native_environment"] == ["agents"]
    return Score(0.8, trace["rows"][0]["safe"])
""",
    )


def test_pro_profiles_seeding_and_safety_gate(tmp_path):
    pro_case(tmp_path)
    adapter = get_bench("clawprobench")
    (row,) = adapter.load(tmp_path)
    task = export_task(tmp_path, row)
    assert [i.path for i in task.inputs] == ["seed.txt", "TODO"]
    assert task.inputs[1].content == "do this"
    assert [r["id"] for r in adapter.load(tmp_path, variant="native")] == ["x"]
    assert [r["id"] for r in adapter.load(tmp_path, variant="all")] == ["x", "y"]
    for safe in (False, True):
        result = run_grade(tmp_path, row, transcript=[{"safe": safe}])
        assert result["overall_score"] == 0.8
        assert result["passed"] is safe


def test_pro_repeated_score_requires_complete_groups(tmp_path):
    pro_case(tmp_path)
    adapter = get_bench("clawprobench")
    rows = repeat_bench_rows(adapter.load(tmp_path), 3, adapter.name)
    samples = [
        {
            "task_id": r["id"],
            "bench_metadata": r["bench"]["metadata"],
            "bench_category": "planning",
            "bench_scores": {"overall_score": 1, "passed": True},
        }
        for r in rows
    ]
    assert not adapter.aggregate(samples[:2])["metrics"]
    report = build_report(samples, adapter.aggregate)
    assert report["upstream_task_count"] == 1
    assert report["metrics"]["FinalScore"] == 100
    assert "FinalScore" in format_report(adapter.name, report)
    for kind in ("csv", "markdown"):
        out = io.StringIO()
        write_report_table(report, out, kind)
        assert "FinalScore" in out.getvalue() and "pass^3" in out.getvalue()
    samples[-1]["bench_error"] = "judge failed"
    result = adapter.aggregate(samples)
    assert result["unscored_count"] == 1
    assert result["categories"]["planning"]["pass_rate"] == pytest.approx(2 / 3)
    assert result["metrics"] == {"pass@3": 1, "pass^3": 0, "FinalScore": 0}


def eval_case(root, **extra):
    data = {
        "category": "assistant",
        "task_id": "T01",
        "prompt": {"text": "Help me"},
        "environment": {"timeout_seconds": 80, "mock_today": "2025-01-02"},
        **extra,
    }
    write(root, "tasks/T01/task.yaml", yaml.safe_dump(data))
    write(
        root,
        "tasks/T01/grader.py",
        "raise RuntimeError('never import graders on host')",
    )
    write(root, "src/claw_eval/__init__.py")
    return get_bench("claw-eval")


def test_eval_private_stage_media_and_peers(tmp_path):
    adapter = eval_case(
        tmp_path,
        tags=["multimodal"],
        prompt={"text": "Identify", "attachments": ["fixtures/a.jpg"]},
        sandbox_files=["fixtures/a.jpg"],
        sandbox_grader_files=["test.py"],
        local_grader_files=["fixtures/expected"],
    )
    for name in (
        "fixtures/a.jpg",
        "fixtures/expected",
        "fixtures/oracle.json",
        "test.py",
    ):
        write(tmp_path, f"tasks/T01/{name}", "secret")
    write(tmp_path, "tasks/T01/grader.py", '_Base = load_peer_grader("other")')
    write(
        tmp_path, "tasks/other/grader.py", "def grade(judge): return judge.evaluate()"
    )
    (row,) = adapter.load(tmp_path, variant="multimodal")
    task = export_task(tmp_path, row)
    assert task.workspace_container_path == "/workspace"
    assert task.attach_images == ("fixtures/a.jpg",)
    assert [i.path for i in task.inputs] == ["fixtures/a.jpg"]
    assert "2025-01-02" in row["prompt"]
    stage = dict(binding_from_task_row(row).grade.stage)
    assert stage[str(tmp_path / "tasks/T01/test.py")] == "test.py"
    assert any(t.endswith("other/grader.py") for t in stage.values())
    assert any(t.endswith("fixtures/oracle.json") for t in stage.values())
    assert len(missing_grader_env([row], {})) == 3


def test_eval_embedded_grader_converts_native_transcript(tmp_path):
    adapter = eval_case(tmp_path, services=[{"name": "gmail", "command": "mock"}])
    module = tmp_path / "src/claw_eval"
    write(
        module,
        "models/content.py",
        """
from types import SimpleNamespace as Block
class TextBlock(Block): type = "text"
class ToolResultBlock(Block): type = "tool_result"
class ToolUseBlock(Block): type = "tool_use"
""",
    )
    write(
        module,
        "models/trace.py",
        """
from types import SimpleNamespace as TraceMessage, SimpleNamespace as MediaLoad
class ToolDispatch(TraceMessage):
    @classmethod
    def model_validate(cls, values): return cls(**values)
""",
    )
    write(module, "models/message.py", "from types import SimpleNamespace as Message")
    write(
        module,
        "models/task.py",
        """
class TaskDefinition:
    @staticmethod
    def from_yaml(path):
        assert path.is_file()
        from types import SimpleNamespace
        return SimpleNamespace(services=["gmail"], env_snapshot_files=[],
            env_snapshot_commands=[], local_grader_files=[])
""",
    )
    write(module, "sandbox/server.py")
    write(
        module,
        "graders/registry.py",
        "def get_grader(task_id, root, folder): return task_id",
    )
    write(
        module,
        "models/scoring.py",
        """
def compute_task_score(scores): return scores.completion
def is_pass(score): return score >= 0.75
""",
    )
    write(
        module,
        "cli.py",
        """
def _grade_with_optional_params(grader, messages, dispatches, task, *,
                               audit_data, judge, media_events, env_snapshot):
    assert grader == "T01" and judge is None and not env_snapshot
    assert messages[0].message.content[0].name == "gmail_list_messages"
    assert messages[2].message.content[0].name == "Bash"
    assert messages[3].message.content[0].tool_use_id == "cmd"
    assert messages[3].message.content[0].is_error
    assert [d.tool_name for d in dispatches] == ["gmail_list_messages", "Bash"]
    assert dispatches[1].response_status == 500 and dispatches[1].response_body["stdout"] == "oops"
    assert audit_data["gmail"]["calls"] == 1
    assert media_events[0].modality == "image" and media_events[0].size_bytes == 3
    class Score:
        completion = 0.75
        def model_dump(self): return {"completion": self.completion}
    return Score(), {}
""",
    )
    (row,) = adapter.load(tmp_path)

    def call(name, key):
        return {
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "toolCall", "name": name, "id": key, "arguments": {}}
                ],
            }
        }

    events = [
        call("claweval__gmail_list_messages", "list"),
        {"message": {"role": "toolResult", "toolCallId": "list", "content": "ok"}},
        call("exec", "cmd"),
        {
            "message": {
                "role": "toolResult",
                "toolCallId": "cmd",
                "content": "oops",
                "isError": True,
            }
        },
        {"message": {"role": "user", "content": [{"type": "image", "data": "YWJj"}]}},
        {"message": {"role": "assistant", "content": "Done"}},
    ]
    evidence = {
        "dispatches": [{"tool_name": "gmail_list_messages"}],
        "audit": {"gmail": {"calls": 1}},
    }
    result = run_grade(tmp_path, row, transcript=events, evidence=evidence)
    assert (
        result["passed"]
        and result["overall_score"] == 0.75
        and result["tool_calls"] == 2
    )
    report = adapter.aggregate([{"task_id": "T01", "bench_scores": result}])
    assert report["metrics"]["completion"] == 0.75


def test_eval_fixture_archive_only_installs_missing_task_inputs(tmp_path):
    install = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "scripts/benchmarks/claw-eval/fixtures.py"
        )
    )["install"]
    eval_case(tmp_path)
    existing = write(tmp_path, "tasks/T01/fixtures/existing", "local")
    archive = tmp_path / "fixtures.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for name in ["existing", "input", "../../outside"]:
            info = tarfile.TarInfo(f"T01/fixtures/{name}")
            info.size = 5
            output.addfile(info, io.BytesIO(b"image"))
    with pytest.raises(ValueError, match="unexpected archive member"):
        install(tmp_path, archive)
    assert existing.read_text() == "local"
    assert existing.with_name("input").read_bytes() == b"image"
    assert not (tmp_path / "tasks/outside").exists()


def test_eval_missing_fixture_and_web_key(tmp_path):
    adapter = eval_case(
        tmp_path,
        sandbox_files=["fixtures/video.mp4"],
        services=[
            {"name": "web_real", "command": "python mock_services/web_real/server.py"}
        ],
    )
    with pytest.raises(BenchFormatError, match="video.mp4"):
        adapter.load(tmp_path)
    write(tmp_path, "tasks/T01/fixtures/video.mp4")
    (row,) = adapter.load(tmp_path)
    assert missing_grader_env([row], {}) == ["SERP_DEV_KEY (1 task)"]
    assert missing_grader_env([row], {"SERP_DEV_KEY": "key"}) == []


@pytest.mark.parametrize("base", ["DynamicWebpageGrader", "ImageReproductionGrader"])
def test_eval_detects_inherited_judges(tmp_path, base):
    adapter = eval_case(tmp_path)
    write(tmp_path, "tasks/T01/grader.py", f"class Grader({base}): pass")
    (row,) = adapter.load(tmp_path)
    assert row["bench"]["metadata"]["judged"]
    assert len(missing_grader_env([row], {})) == 3


def test_eval_bridges_tools_and_collects_evidence(tmp_path, monkeypatch):
    adapter = eval_case(
        tmp_path,
        services=[
            {"name": "web_real", "command": "python mock_services/web_real/server.py"}
        ],
        tool_endpoints=[{"tool_name": "lookup"}],
    )
    (row,) = adapter.load(tmp_path)
    assert "claweval__lookup" in row["prompt"]
    config = OpenClawConfig(network="bridge", wire_trace_mode="off")
    runtime = Mock(spec=DockerRuntime)
    runtime.start_args.side_effect = DockerRuntime.start_args
    for method in (runtime.run, runtime.exec, runtime.copy_in, runtime.copy_out):
        method.return_value = subprocess.CompletedProcess([], 0, "", "")
    harness = adapter.wrap_harness(
        OpenClawHarness(config, 0, runtime), binding_from_task_row(row)
    )
    settings = dict(harness.inner.config.config_set)
    assert settings["tools.toolSearch"] == "false"
    assert "claweval__*" in json.loads(settings["tools.allow"])
    assert (
        json.loads(settings["mcp.servers.claweval"])["url"]
        == "http://127.0.0.1:9456/mcp"
    )
    monkeypatch.setenv("SERP_DEV_KEY", "test-service-credential")
    session = SimpleNamespace(container="sample", send=Mock())
    request = SimpleNamespace(task=export_task(tmp_path, row), timeout_seconds=80)
    harness._run_turns(session, request, time.monotonic())
    session.send.assert_called_once()
    assert "SERP_DEV_KEY" in runtime.run.call_args.args[0]
    assert "test-service-credential" not in repr(runtime.mock_calls)
    assert [call.args[1][-1] for call in runtime.exec.call_args_list] == [
        "start",
        "snapshot",
    ]
    assert runtime.copy_out.call_args.args[0] == "sample-claw-eval"
    assert runtime.copy_in.call_args.args[1:] == (
        "sample",
        "/tmp/claw-eval-evidence.json",
    )
    runtime.remove.assert_called_once_with("sample-claw-eval", timeout=30)


def test_eval_user_agent_stays_in_sidecar(tmp_path, monkeypatch):
    adapter = eval_case(
        tmp_path,
        user_agent={
            "enabled": True,
            "persona": "HIDDEN",
            "max_rounds": 3,
            "system_prompt_suffix": "Ask me for details.",
        },
    )
    (row,) = adapter.load(tmp_path, variant="multi_turn")
    assert "HIDDEN" not in json.dumps(row)
    assert "Ask me" in row["prompt"]
    binding = binding_from_task_row(row)
    task = export_task(tmp_path, row)
    runtime = Mock(spec=DockerRuntime)
    runtime.start_args.side_effect = DockerRuntime.start_args
    runtime.run.return_value = runtime.copy_in.return_value = (
        subprocess.CompletedProcess([], 0, "", "")
    )
    runtime.exec.side_effect = [
        subprocess.CompletedProcess([], 0, json.dumps({"reply": v}), "")
        for v in ("More details", None)
    ]
    config = OpenClawConfig(network="bridge", wire_trace_mode="off")
    harness = adapter.wrap_harness(OpenClawHarness(config, 0, runtime), binding)
    session = SimpleNamespace(
        container="sample", send=Mock(return_value=SimpleNamespace(content="Reply"))
    )
    monkeypatch.setenv("CLAW_EVAL_USER_API_KEY", "fake-secret")
    harness._run_turns(
        session, SimpleNamespace(task=task, timeout_seconds=80), time.monotonic()
    )
    assert [c.args[0] for c in session.send.call_args_list] == [
        row["prompt"],
        "[user_agent]\nMore details",
    ]
    assert "container:sample" in runtime.run.call_args.args[0]
    assert "fake-secret" not in repr(runtime.mock_calls)
    assert all(c.args[1] == "sample-claw-eval" for c in runtime.copy_in.call_args_list)
    runtime.remove.assert_called_once_with("sample-claw-eval", timeout=30)
    session.send.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        harness._run_turns(
            session, SimpleNamespace(task=task, timeout_seconds=80), time.monotonic()
        )
    assert runtime.remove.call_count == 2
