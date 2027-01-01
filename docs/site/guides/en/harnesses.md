---
title: "Harness configuration"
description: "Match the model protocol to the agent, then check what tools each run exposes."
mdx:
  format: mdx
---

# Harness configuration

## Choose a harness

Start with [one task in dry-run mode](/roller/docs/harnesses/setup/). The first column gives the exact value for `roller collect --harness`.

| Harness | Model interface | First setting to check |
|---|---|---|
| `openclaw` | Responses or Chat Completions | Provider name in `--model-config` |
| `codex` | Responses | `--codex-config` and `--codex-web-search` |
| `claude-code` | Messages | `--claude-settings` and `--claude-max-turns` |
| `hermes` | Chat Completions | Repeat `--hermes-toolset` for the required tools |
| `opencode` | Chat Completions | `--opencode-native-tools` and `--opencode-deny-tool` |
| `deepseek` | DeepSeek Messages (`main`), Chat Completions (v0.8.1) | `--deepseek-profile` and `--deepseek-permission-mode` |
| `pi` | Chat Completions | `--pi-input-modalities` for text or images |
| `stirrup` | Chat Completions | `--stirrup-max-steps` and `--stirrup-command-timeout` |

On `main`, the DeepSeek harness switches to Chat Completions when you enable `--token-ids`.

## Connect a provider

For OpenClaw, match the prefix in `--model my-openai-proxy/my-model` to the provider in [models.json](/roller/docs/collect/). Its `api` field selects `openai-responses` or `openai-completions`.

For other harnesses, `--api-base` specifies the endpoint and `--api-key-env` names the variable holding the key. For a Chat Completions service, Codex needs `--codex-chat-completions` and Claude Code needs `--claude-chat-completions`. Check the provider's support for tools and image inputs.

## Compare tools

Open `trace_ACTF.json` for the same task in both runs and inspect `tools`. A difference in the available tools can explain a different answer even with identical model weights. Record the tool settings, context budget and stopping limits with each result.

[Compare two configurations](/roller/docs/harnesses/setup/) · [Inspect saved evidence](/roller/docs/export/traces/)
