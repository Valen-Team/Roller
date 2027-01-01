---
title: "Test one task"
description: "Check a harness, its model protocol and tool settings before starting containers."
displayed_sidebar: main
mdx:
  format: mdx
---

# Test one task

## Preview Codex

Run in a fresh directory. The URL and key are placeholders used only for this preview. `--api-key-env` takes the **name** of the environment variable.

```bash
roller init
MODEL_KEY=dry-run roller collect \
  --tasks examples/tasks/tasks.jsonl --harness codex \
  --model my-model --api-base https://example.invalid/v1 \
  --api-key-env MODEL_KEY \
  --limit 1 --samples 1 --parallel 1 --dry-run
```

Check that `dry_run` is true, `tasks` and `trajectories` both equal 1, and `plan[0].task_id` is `01_text_only`. Confirm the chosen `docker_image`. A preview reads inputs and resolves settings. Image availability, authentication and tool calls still need a live run.

## Compare settings

Keep the task, model and sample count fixed. Change `--harness` and add only the options for that row. The first two rows assume a Chat Completions service.

| Harness | Example options |
|---|---|
| `codex` | `--codex-web-search disabled --codex-chat-completions` |
| `claude-code` | `--claude-max-turns 8 --claude-chat-completions` |
| `hermes` | `--hermes-toolset terminal --hermes-toolset file` |
| `opencode` | `--opencode-native-tools --opencode-deny-tool webfetch` |
| `deepseek` | `--deepseek-profile sdk-minimal --deepseek-permission-mode read-only` |
| `pi` | `--pi-input-modalities text` |
| `stirrup` | `--stirrup-max-steps 8 --stirrup-command-timeout 60` |

Stirrup requires Python 3.12 or later and `python -m pip install 'roller-agent[stirrup]'` even for a preview.

## Preview OpenClaw

OpenClaw reads the provider and protocol from the generated configuration. The prefix before the slash must match a provider key.

```bash
MY_PROXY_BASE_URL=https://example.invalid/v1 MY_PROXY_API_KEY=dry-run \
  roller collect --tasks examples/tasks/tasks.jsonl \
  --harness openclaw --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --limit 1 --samples 1 --parallel 1 --dry-run
```

For a [live run](/roller/docs/collect/), supply real settings and give each configuration a different `--run-name`. Compare the [tool lists](/roller/docs/harnesses/) for the same task before interpreting scores.
