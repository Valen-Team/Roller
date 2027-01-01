---
title: "Choose a benchmark"
description: "Match the dataset, runtime and grading method to the comparison you want to make."
displayed_sidebar: main
mdx:
  format: mdx
---

# Choose a benchmark

## OpenClaw tasks

Check `roller bench list` in the environment that will run the tasks. Use `roller init` in a new directory to get matching YAML files. The [benchmark guide](/roller/docs/benchmarks/) covers the model and judge variables.

- **WildClawBench** uses `wildclawbench.yaml` and `WILDCLAWBENCH_ROOT`. Fix the task image, search service and judge across runs.
- **QwenClawBench** uses `qwenclawbench.yaml` and `QWENCLAWBENCH_ROOT`. Keep the same OpenClaw settings and `runs_per_task`, set to 3 in the template.
- **PinchBench** uses `pinchbench.yaml` and `PINCHBENCH_ROOT`. Compare runs on the same variant. Choose `core` (default), `all` or `automated-only`.

For image questions with tools, see [VIALS and ZeroBench](/roller/docs/benchmarks/vision/).

## SkillsBench {#skillsbench}

Set `SKILLSBENCH_ROOT` to the checkout containing `tasks/` and its task set manifest. To measure the effect of skills, use the same OpenCode configuration twice. The second run needs **both** overlays. The last file changes only the variant and run name.

```bash
b=examples/benchmarks
roller bench run --config "$b/base.yaml" \
  --extra-config "$b/skillsbench.yaml" --dry-run
roller bench run --config "$b/base.yaml" \
  --extra-config "$b/skillsbench.yaml" \
  --extra-config "$b/skillsbench-no-skill.yaml" --dry-run
```

Both plans should show the same task IDs and three samples per task. After running without `--dry-run`, compare `skillsbench-with-skill` and `skillsbench-no-skill` under `ROLLER_BENCH_OUTPUT`. Match by task ID and [check ungraded samples](/roller/docs/scoring/) before comparing averages.

## SWE-Bench Pro {#swebench-pro}

Prepare the [official repository](https://github.com/scaleapi/SWE-bench_Pro-os) with `run_scripts/` and the public split as `test.jsonl`. For `test.parquet`, install `roller-agent[swebench-pro]`. Set `SWEBENCH_PRO_ROOT` to that directory.

In the [single-task preview](/roller/docs/harnesses/setup/), replace `--tasks examples/tasks/tasks.jsonl` with `--bench swebench-pro --bench-root "$SWEBENCH_PRO_ROOT"`. Check access to the instance’s Linux amd64 image. Keep the test script and parser for the same instance together when investigating a failed patch.

## Additional adapters

The [source tree](https://github.com/Valen-Team/Roller/tree/main/examples/benchmarks) also includes these templates. If an ID is missing from `roller bench list`, use a matching source checkout and install it with `python -m pip install .` in a separate environment. Regenerate the examples in an empty directory.

- `clawbench` uses `CLAWBENCH_ROOT` for browser tasks. The template selects `v2`.
- `clawprobench` uses `CLAWPROBENCH_ROOT` for workspace tasks. The template selects `core`.
- `claw-eval` uses `CLAW_EVAL_ROOT` for tasks with simulated services and users. The template selects `all`.
