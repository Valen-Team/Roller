---
title: "训练数据"
description: "导出可训练的轨迹，保留与源样本的对应关系。"
mdx:
  format: mdx
---

# 训练数据

## 导出本地轨迹

```bash
roller export runs/my-sessions --format sft --output training
```

每条线性记录包含 `messages` 与 `tools`。`sft_index.jsonl` 的对应行记录任务、模型、适配器、样本路径和可用分数。训练前抽查样本并移除私人数据。

## 保留上下文边界

线性记录来自 `trace_SFT.json`。上下文压缩后的已验证窗口单独保存在 `sft_segments.jsonl` 并有独立索引。请保留训练目标的起始位置，避免重复训练较早的助手消息。

按 `tool_call_id` 配对工具调用与返回结果。并行结果按调用顺序写入。缺失、重复或无法匹配的 ID 都可能导致转换失败。

## 筛选已评分的轨迹

对[基准运行](/roller/docs/benchmarks/)保留至少 0.5 分的记录。这会排除未评分样本。未设置阈值时，符合训练要求的零分样本仍会保留。

```bash
run="$ROLLER_BENCH_OUTPUT/wildclawbench"
roller export "$run" --format sft --min-score 0.5 --output graded
roller export "$run" --format xtuner --min-score 0.5 --output training-xtuner
```

XTuner 会合并线性记录和分段，写入对应索引，并将图片保存到 `media/`。移动 JSONL 时请一同移动媒体目录。

[为什么 sft.jsonl 为空？离线复现两种情况](/roller/docs/export/traces/)
