---
title: "ClawProBench"
description: "Run ClawProBench scenarios (26 core scenarios and full/intelligence/coverage/native profiles) with Roller and its deterministic workspace grader."
---

# ClawProBench

ClawProBench tests OpenClaw-native tool use and workspace operations with a deterministic upstream grader. The default `core` variant runs 26 core scenarios; additional profiles (`intelligence`, `coverage`, `native`, `full`, `all`) can be selected via `benchmark.variant`.

Generic benchmark execution and scoring rules are documented in [Bench integration and scoring](/roller/benches/bench-format/) and [Benchmark run configuration](/roller/benches/benchmark-standard/).

## Quick start (declarative YAML)

Set `CLAWPROBENCH_ROOT` to your local checkout and run [`examples/benchmarks/clawprobench.yaml`](https://github.com/Valen-Team/Roller/blob/main/examples/benchmarks/clawprobench.yaml):

```bash
export CLAWPROBENCH_ROOT=~/ClawProBench

roller bench run --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/clawprobench.yaml
```

## Key configuration fields

- **Image**: `roller-clawprobench:2026.11.10`.
- **Variants**: `core` (26 core scenarios, default), `intelligence`, `coverage`, `native`, `full`, `all`.
- **Repeated runs**: `benchmark.extra.runs_per_task: 3` runs each scenario multiple times for variance reporting (`avg@k` / `pass@k` via `roller bench report`).
- **Grading**: deterministic workspace checks run in-container before teardown—no external judge API key required.
