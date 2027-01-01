---
title: "核对 SFT 导出"
description: "用合成的 Pi 会话区分有效分段与采集证据缺失。"
displayed_sidebar: main
mdx:
  format: mdx
---

# 核对 SFT 导出

## 离线复现分段导出

安装 Roller，在 [Roller 源码仓库](https://github.com/Valen-Team/Roller)根目录执行。示例包含一份合成会话和同目录的 `session.jsonl.calls.jsonl` 调用记录，可以完全离线运行。

```bash
sample=examples/cookbook/pi-local-import/fixtures/session.jsonl
out="$(mktemp -d)"
roller import --harness pi "$sample" \
  --output "$out" --run-name demo
roller export "$out/demo" --format sft \
  --output "$out/training"
wc -l "$out/training/sft.jsonl" \
  "$out/training/sft_segments.jsonl"
```

应得到 **0 条线性记录和 2 条分段记录**。用 `sft_segments_index.jsonl` 对应行的 `sample` 和 `segment` 找到来源。数据行中的 `target_start_index` 从 0 开始计数，标明从哪条消息开始计算损失。

| 分段 | 起始下标 | 训练目标 |
|---|---|---|
| 1 | 2 | 调用 `read` 读取 `note.txt`。 |
| 2 | 4 | 根据工具结果回答 `Bring a map.` |

第二段仍需保留之前的工具调用作为上下文，但计算损失时要屏蔽这次调用。直接拼接两段会丢失这个边界。

## 复现调用记录缺失

只复制会话文件，保留原目录中的调用记录。

```bash
cp "$sample" "$out/session.jsonl"
roller import --harness pi "$out/session.jsonl" \
  --output "$out" --run-name no-calls
roller export "$out/no-calls" --format sft \
  --output "$out/without"
```

[查看器](/roller/docs/viewer/)仍能展示对话。由于无法用原始请求和响应核验 Pi 的回复，导出会报告 `conversion_unavailable: 1`。对于带评分的任务，还要检查 `--min-score` 是否过滤了未评分的样本。

## 采集时保留哪些证据

| 采集参数 | 保留内容 |
|---|---|
| `--wire-trace actf` | 默认将工具定义嵌入 `trace_ACTF.json`。 |
| `--wire-trace full` | 另将请求体写入 `wire_trace.jsonl`。 |
| `--capture-calls` | 完整模型调用和原生子智能体的关联关系。 |
| `--token-ids` | 将输入和输出的词元 ID、采样词元的对数概率写入 `token_ids.jsonl`。 |

采集词元需同时启用 `--capture-calls`，并使用能返回词元 ID 的 Chat Completions 服务。Codex 和 Claude Code 还需分别启用 `--codex-chat-completions` 和 `--claude-chat-completions`。

原始请求可能包含隐私数据，应限制访问。`--training-files-only` 会删除查看轨迹、导出 ATIF 和重建 SFT 需要的证据。

[导出训练数据](/roller/docs/export/)
