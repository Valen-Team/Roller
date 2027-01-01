---
title: "单条任务预演"
description: "用同一条任务核对框架、接口与工具配置，再启动容器。"
displayed_sidebar: main
mdx:
  format: mdx
---

# 单条任务预演

## 预演 Codex

在空目录里运行。下面的地址和密钥只供预演，`--api-key-env` 接受保存密钥的**变量名**。

```bash
roller init
MODEL_KEY=dry-run roller collect \
  --tasks examples/tasks/tasks.jsonl --harness codex \
  --model my-model --api-base https://example.invalid/v1 \
  --api-key-env MODEL_KEY \
  --limit 1 --samples 1 --parallel 1 --dry-run
```

确认 `dry_run` 为真，`tasks` 和 `trajectories` 均为 1，`plan[0].task_id` 为 `01_text_only`。核对 `docker_image` 指向的镜像。预演会读取输入并解析配置，镜像可用性、接口鉴权和工具调用仍需实跑验证。

## 对比配置

固定任务、模型和采样次数，替换 `--harness` 的值，并仅追加对应行的参数。前两行假定服务提供 Chat Completions 接口。

| 框架 | 参数示例 |
|---|---|
| `codex` | `--codex-web-search disabled --codex-chat-completions` |
| `claude-code` | `--claude-max-turns 8 --claude-chat-completions` |
| `hermes` | `--hermes-toolset terminal --hermes-toolset file` |
| `opencode` | `--opencode-native-tools --opencode-deny-tool webfetch` |
| `deepseek` | `--deepseek-profile sdk-minimal --deepseek-permission-mode read-only` |
| `pi` | `--pi-input-modalities text` |
| `stirrup` | `--stirrup-max-steps 8 --stirrup-command-timeout 60` |

Stirrup 预演也需要 Python 3.12 或更新版本，先运行 `python -m pip install 'roller-agent[stirrup]'`。

## 预演 OpenClaw

OpenClaw 从生成的配置文件读取服务提供方和协议。模型名中斜杠前的部分必须与配置中的提供方名称一致。

```bash
MY_PROXY_BASE_URL=https://example.invalid/v1 MY_PROXY_API_KEY=dry-run \
  roller collect --tasks examples/tasks/tasks.jsonl \
  --harness openclaw --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --limit 1 --samples 1 --parallel 1 --dry-run
```

[正式采集](/roller/docs/collect/)时换成可用的服务配置，为每组配置指定不同的 `--run-name`。先比较同一任务的[工具列表](/roller/docs/harnesses/)，再分析分数差异。
