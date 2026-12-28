---
title: "Claw-Eval"
description: "Run the 300 Claw-Eval tasks (including multi-turn and multimodal splits) with Roller, mock MCP services and LLM grading."
---

# Claw-Eval

Claw-Eval covers 300 tasks spanning mock services (exposed over streamable-HTTP MCP at `http://127.0.0.1:9456/mcp`), media inputs and simulated users, including distinct multi-turn and multimodal splits.

Generic benchmark execution and scoring rules are documented in [Bench integration and scoring](/roller/benches/bench-format/) and [Benchmark run configuration](/roller/benches/benchmark-standard/).

## Quick start (declarative YAML)

Set `CLAW_EVAL_ROOT` and judge credentials, then run [`examples/benchmarks/claw-eval.yaml`](https://github.com/Valen-Team/Roller/blob/main/examples/benchmarks/claw-eval.yaml):

```bash
export CLAW_EVAL_ROOT=~/Claw-Eval
export ROLLER_JUDGE_BASE_URL=https://api.example.com/v1
export ROLLER_JUDGE_API_KEY=...
export ROLLER_JUDGE_MODEL=...

roller bench run --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/claw-eval.yaml
```

## Key configuration fields

- **Image**: `roller-claw-eval:2026.11.10`.
- **Variant**: `all` (default).
- **Multimodal input**: enables `model.params.input: [text, image]`.
- **Judge environment**: `CLAW_EVAL_JUDGE_BASE_URL`, `CLAW_EVAL_JUDGE_API_KEY`, `CLAW_EVAL_JUDGE_MODEL`.
- **Repeated runs**: `benchmark.extra.runs_per_task: 3` with `network: bridge` and `keep_thinking: true`.
