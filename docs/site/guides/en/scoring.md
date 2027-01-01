---
title: "Scoring"
description: "Separate task failures from missing grades and trace them back to the run."
mdx:
  format: mdx
---

# Scoring

## Read a report

Use the run from the [benchmark guide](/roller/docs/benchmarks/). Keep the original JSON alongside the human-readable report.

```bash
run="$ROLLER_BENCH_OUTPUT/wildclawbench"
roller bench report "$run" --format markdown > report.md
roller bench report "$run" --format csv --output report.json > report.csv
```

## Check the denominator

Results are grouped by model and, when needed, harness. Every collected sample counts toward the model’s denominator, including agent startup errors. Planned requests without samples appear separately.

A valid zero counts as a grade. A grader error leaves the sample unscored. For three samples with scores 1, 0 and one missing grade, the scored-only mean is 0.5 and the all-sample mean is 1/3. Record both counts.

## Recover missing grades

Check the grader output and credentials first. For `roller collect` add `--resume --resume-unscored` to the original command after fixing the cause. This runs affected agents again because their temporary workspaces are gone. `--grader-retries` allows grading retries while the container is still alive.
