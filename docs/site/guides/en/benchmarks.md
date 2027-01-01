---
title: "Benchmarks"
description: "Prepare a reproducible benchmark run from versioned configuration files."
mdx:
  format: mdx
---

# Benchmarks

## Pick an adapter

Each adapter translates a benchmark into Roller tasks and connects its grader. List the installed adapters and generate example configurations.

```bash
roller bench list
roller init
```

[Compare adapters and SkillsBench variants](/roller/docs/benchmarks/catalog/) · [Run VIALS or ZeroBench](/roller/docs/benchmarks/vision/)

## Prepare WildClawBench

Obtain the benchmark and its required image using the [benchmark repository](https://github.com/InternLM/WildClawBench). Set `WILDCLAWBENCH_ROOT` to the local checkout. Check that the image in `examples/benchmarks/wildclawbench.yaml` matches your environment.

Set the following variables in your shell to keep secrets out of YAML.

- `base.yaml` reads `ROLLER_MODEL_ID`, `ROLLER_MODEL_BASE_URL` and `ROLLER_MODEL_API_KEY`. Set `ROLLER_BENCH_OUTPUT` to the output directory.
- WildClawBench also needs `ROLLER_JUDGE_BASE_URL`, `ROLLER_JUDGE_MODEL`, `ROLLER_JUDGE_API_KEY` and `ROLLER_SEARCH_API_KEY`.

## Check the plan

```bash
roller bench run \
  --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/wildclawbench.yaml \
  --dry-run
```

Later configuration layers override earlier ones. Objects merge recursively. Lists and scalars replace the previous value. Review the final task count, model, timeouts, sample count and grader parallelism.

## Run and report

Remove the preview flag when ready to call the model and grader. The run records config sources in `info.json` under `bench_run_config`.

```bash
roller bench run \
  --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/wildclawbench.yaml
roller bench report "$ROLLER_BENCH_OUTPUT/wildclawbench"
```

Keep `tasks.jsonl` and `bench-report.json` together. Before comparing two runs, check [how missing grades affect the denominator](/roller/docs/scoring/).
