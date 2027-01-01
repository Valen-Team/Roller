---
title: "Training data"
description: "Export eligible trajectories and retain a link to every source sample."
mdx:
  format: mdx
---

# Training data

## Export a local run

```bash
roller export runs/my-sessions --format sft --output training
```

Each linear record has `messages` and `tools`. The corresponding line of `sft_index.jsonl` identifies the task, model, harness, sample path and available score. Check the first few records and remove private data before training.

## Keep context boundaries

Linear records come from `trace_SFT.json`. Verified context windows after compaction go to `sft_segments.jsonl` with a separate index. Preserve the start of the training target so earlier assistant messages are not trained twice.

Match tool calls to outputs using `tool_call_id`. Parallel results are serialized in call order. Missing, duplicate or unmatched IDs can prevent conversion.

## Filter a graded run

For the [benchmark run](/roller/docs/benchmarks/), keep records scoring at least 0.5. This excludes unscored samples. Without the threshold, eligible zero-score records are retained.

```bash
run="$ROLLER_BENCH_OUTPUT/wildclawbench"
roller export "$run" --format sft --min-score 0.5 --output graded
roller export "$run" --format xtuner --min-score 0.5 --output training-xtuner
```

XTuner merges linear records and segments, writes a matching index and saves extracted images under `media/`. Move the media directory with the JSONL.

[Why is sft.jsonl empty? Reproduce both cases offline.](/roller/docs/export/traces/)
