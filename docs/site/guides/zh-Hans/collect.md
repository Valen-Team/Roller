---
title: "采集轨迹"
description: "用 OpenClaw 运行任务列表，保存智能体的操作记录。"
mdx:
  format: mdx
---

# 采集轨迹

## 准备模板

启动 Docker，准备支持 OpenAI Responses 的模型接口。在新的工作目录中运行以下命令。`roller init` 会保留已有文件。

```bash
roller init
roller doctor
cp examples/env/api.env.example examples/env/api.env
```

## 连接模型

在本地环境文件中设置 `MY_PROXY_BASE_URL` 与 `MY_PROXY_API_KEY`，不要提交该文件。在 `examples/config/openclaw/models.json` 中将 `my-model` 换成服务商的模型 ID，下方命令的 `my-openai-proxy/` 后也要用相同 ID。

```bash
set -a
source examples/env/api.env
set +a
```

## 检查执行计划

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart \
  --dry-run
```

核对任务 ID、模型、镜像和任务包摘要。预演会读取输入，无需启动容器或调用模型。正式采集前请确保 Docker 可用相应的 OpenClaw 镜像。

## 采集并检查

下一条命令会调用配置好的模型。首次运行先使用一个工作进程，也可以传入[单条任务](/roller/docs/tasks/)缩小试跑范围。

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart
roller view runs/quickstart
```

从 `info.json` 查看运行元数据，从 `samples/` 查看单次轨迹。恢复中断任务时保持原配置并加上 `--resume`。更改实验设置后请使用新的运行名。

[用不同框架预演同一任务](/roller/docs/harnesses/setup/) · [选择要保存的轨迹证据](/roller/docs/export/traces/)
