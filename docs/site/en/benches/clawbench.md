---
title: "ClawBench"
description: "Run the 129 ClawBench v2 browser tasks with Roller using OpenClaw, CDP browser control, request interception and LLM judge rubrics."
---

# ClawBench

ClawBench evaluates browser-using agents across 129 v2 tasks with request interception and two judge rubrics. Roller runs ClawBench through the `openclaw` harness with an attach-only Chromium CDP browser profile (`http://127.0.0.1:9222`).

Generic benchmark execution and scoring rules are documented in [Bench integration and scoring](/roller/benches/bench-format/) and [Benchmark run configuration](/roller/benches/benchmark-standard/).

## Quick start (declarative YAML)

Set the upstream checkout root and judge credentials, then run the bundled [`examples/benchmarks/clawbench.yaml`](https://github.com/Valen-Team/Roller/blob/main/examples/benchmarks/clawbench.yaml) configuration:

```bash
export CLAWBENCH_ROOT=~/ClawBench
export ROLLER_JUDGE_BASE_URL=https://api.example.com/v1
export ROLLER_JUDGE_API_KEY=...
export ROLLER_JUDGE_MODEL=...
export CLAWBENCH_EMAIL=...
export CLAWBENCH_EMAIL_PASSWORD=...

roller bench run --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/clawbench.yaml
```

## Key configuration fields

- **Image**: `roller-clawbench:2026.11.10` (built with Chromium + OpenClaw).
- **Variant**: `v2` (default in `examples/benchmarks/clawbench.yaml`).
- **Judge environment**: `CLAWBENCH_JUDGE_BASE_URL`, `CLAWBENCH_JUDGE_API_KEY`, `CLAWBENCH_JUDGE_MODEL`.
- **Optional credentials**: pass `CLAWBENCH_EMAIL` and `CLAWBENCH_EMAIL_PASSWORD` via `pass_env` when running email-dependent tasks.
- **Networking**: requires `network: bridge` so browser tasks can reach target sites; wire tracing is disabled (`wire_trace: "off"`) by default.
