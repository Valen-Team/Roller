---
title: "智能体配置"
description: "先匹配模型接口与智能体框架，再核对各次运行实际可用的工具。"
mdx:
  format: mdx
---

# 智能体配置

## 选择框架

先用[单条任务预演](/roller/docs/harnesses/setup/)。下表第一列可直接用作 `roller collect --harness` 的值。

| 框架 | 模型接口 | 优先检查 |
|---|---|---|
| `openclaw` | Responses 或 Chat Completions | `--model-config` 中的提供方名称 |
| `codex` | Responses | `--codex-config` 和 `--codex-web-search` |
| `claude-code` | Messages | `--claude-settings` 和 `--claude-max-turns` |
| `hermes` | Chat Completions | 重复传入 `--hermes-toolset` 选择工具集 |
| `opencode` | Chat Completions | `--opencode-native-tools` 和 `--opencode-deny-tool` |
| `deepseek` | DeepSeek Messages（`main`）、Chat Completions（v0.8.1） | `--deepseek-profile` 和 `--deepseek-permission-mode` |
| `pi` | Chat Completions | `--pi-input-modalities` 指定文本或图像输入 |
| `stirrup` | Chat Completions | `--stirrup-max-steps` 和 `--stirrup-command-timeout` |

在 `main` 分支上，启用 `--token-ids` 后，DeepSeek 会切换到 Chat Completions。

## 连接模型

OpenClaw 的 `--model my-openai-proxy/my-model` 中，斜杠前的名称要与 [models.json](/roller/docs/collect/) 中的提供方一致。`api` 字段选择 `openai-responses` 或 `openai-completions`。

其他框架用 `--api-base` 指定服务地址，`--api-key-env` 填保存密钥的环境变量名。若服务只支持 Chat Completions，Codex 需加 `--codex-chat-completions`，Claude Code 需加 `--claude-chat-completions`。另行核对服务是否支持工具和图片输入。

## 对比工具权限

找到两次运行中同一任务的 `trace_ACTF.json`，比较 `tools`。即使模型权重相同，可用工具的差异也可能改变答案。每次实验都应保留工具配置、上下文预算和停止条件。

[对比两组配置](/roller/docs/harnesses/setup/) · [检查轨迹证据](/roller/docs/export/traces/)
