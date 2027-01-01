---
title: "Task format"
description: "Describe the goal, files and output directory for each rollout."
mdx:
  format: mdx
---

# Task format

## Start with one line

Write one JSON object per line in `tasks.jsonl`. Use stable, distinct IDs to match rollouts across models. This task needs no files.

```json
{"schema_version":"roller.task/v1","id":"sum","prompt":"Compute 2+3. Reply with the number only."}
```

## Add a workspace

This is the second task created by `roller init`, formatted for reading. In JSONL keep it on a single line.

```json
{
  "schema_version": "roller.task/v1",
  "id": "02_local_markdown",
  "file_root": "files/02_local_markdown",
  "prompt": "读取 inputs/product-brief.md，把项目名称写入 outputs/name.txt，只写名称。",
  "files": {
    "inputs": [
      "inputs/product-brief.md"
    ],
    "output_dir": "outputs"
  }
}
```

Resolve `file_root` relative to the task list. Put required files in `files.inputs` and tell the agent where to write the answer. Keep evaluation-only material outside the agent inputs.

## Check the bundle

Follow the [model setup](/roller/docs/collect/) first. Run the plan against your task list and inspect the bundle digest before collection. When a file changes, compare the digest with the previous plan.

```bash
roller collect \
  --tasks tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart --dry-run
```
