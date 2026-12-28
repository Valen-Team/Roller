"""Embedded in a task and executed only after the agent finishes."""

import dataclasses
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def grade(workspace_path, transcript, scenario_path):
    if not transcript:
        raise RuntimeError("ClawProBench requires the OpenClaw session transcript")
    workspace = Path(workspace_path)
    with tempfile.TemporaryDirectory() as tmp:
        # Keep grader inputs out of workspace inventories and custom file checks.
        root = Path(shutil.move(workspace / ".roller-clawprobench", tmp))
        sys.path.insert(0, str(root))
        from harness.loader import load_scenario
        from harness.openclaw_native import collect_native_environment_snapshot
        from harness.scoring import grade_scenario
        from harness.trace import normalize_trace

        scenario = load_scenario(root / scenario_path)
        trace = normalize_trace(transcript)
        if (
            scenario.signal_source.value == "openclaw_native"
            and scenario.openclaw_surfaces
        ):
            trace["audit_state"]["native_environment"] = (
                collect_native_environment_snapshot(scenario.openclaw_surfaces)
            )
        try:
            score = grade_scenario(scenario, workspace, trace)
        finally:
            if scenario.teardown_script:
                script = scenario.source_path.parent / scenario.teardown_script
                if not script.exists():
                    script = root / scenario.teardown_script
                subprocess.run(["bash", str(script)], cwd=workspace, check=True)
        return {
            **dataclasses.asdict(score),
            "overall_score": score.final_score,
            "passed": score.safety_passed
            and score.final_score >= scenario.pass_threshold,
        }
