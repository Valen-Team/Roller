---
title: "Collect a run"
description: "Run a task list with OpenClaw and save the resulting agent actions."
mdx:
  format: mdx
---

# Collect a run

## Prepare the templates

Start Docker and choose a model endpoint that supports OpenAI Responses. Run these commands in a new working directory. `roller init` leaves existing files untouched.

```bash
roller init
roller doctor
cp examples/env/api.env.example examples/env/api.env
```

## Connect a model

Set `MY_PROXY_BASE_URL` and `MY_PROXY_API_KEY` in the local env file. Keep it out of version control. In `examples/config/openclaw/models.json` replace `my-model` with the provider’s model ID. Use that same ID after `my-openai-proxy/` in the commands below.

```bash
set -a
source examples/env/api.env
set +a
```

## Preview the plan

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart \
  --dry-run
```

Check the task IDs, model, image and bundle digests. A dry run reads the inputs without starting containers or calling the model. Make the selected OpenClaw image available to Docker before collection.

## Collect and inspect

The next command calls the configured model. Start with one worker to keep the first run small. For a shorter run, pass a [single task](/roller/docs/tasks/).

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart
roller view runs/quickstart
```

Inspect `info.json` for run metadata and `samples/` for individual rollouts. Use `--resume` with the same configuration to continue interrupted work. Choose a new name when the experiment changes.

[Preview one task across harnesses](/roller/docs/harnesses/setup/) · [Choose what to record](/roller/docs/export/traces/)
