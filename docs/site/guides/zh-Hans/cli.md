---
title: "命令行工具"
description: "从已有的输入出发，选择命令并检查生成的文件。"
mdx:
  format: mdx
---

# 命令行工具

## 初始化工作目录

用 `roller --version` 和 `roller doctor` 检查安装。在新目录中执行 `roller init`，生成示例任务、基准配置与模型模板。已有文件会保留。

## 导入已有会话 {#import}

`roller import` 接受会话文件和目录。未给路径时，它会在默认位置查找 Claude Code、Codex、OpenCode 和 Pi 会话。先预览导入范围。

```bash
roller import --harness codex --project 'demo*' --since 2026-01-01 --dry-run
```

`--project` 按通配符匹配项目名，`--since` 包含当天开始的会话。确认列表后保留筛选条件，把 `--dry-run` 换成 `--output runs --run-name my-sessions` 执行导入。

## 采集新轨迹 {#collect}

| 参数 | 用途 |
|---|---|
| `--tasks FILE` 或 `--bench ID` | 读取任务列表或选择已安装的基准。用 `--bench-root` 指定数据目录。 |
| `--harness ID`、`--model ID` | 选择智能体框架和模型。重复传入 `--model` 可以对比多个模型。 |
| `--limit N`、`--samples K` | 最多选 N 个任务，每个任务和模型组合运行 K 次。 |
| `--parallel N`、`--grader-parallel N` | 分别控制智能体与评分器的并发数。 |
| `--timeout S`、`--retries N` | 设定每条轨迹的超时秒数和额外重试次数。 |
| `--output DIR`、`--run-name NAME` | 写入 `DIR/NAME`。改变实验设置时请更换运行名。 |
| `--resume` | 跳过已完成任务。加上 `--resume-unscored` 可以[重跑缺失评分的样本](/roller/docs/scoring/)。 |

例如 2 个任务、2 个模型、每组 3 次，共计划 12 条轨迹。正式采集前，在[预演结果](/roller/docs/harnesses/setup/)中核对 `tasks`、`models` 和 `trajectories`。

## 查看与导出 {#export}

```bash
roller view runs/my-sessions
roller export runs/my-sessions --format sft --output training
```

在同一终端操作时，用 Ctrl+C 停止查看器再导出。轨迹交换选 `atif`，消息和索引选 `sft`，多模态训练选 `xtuner`，[已采集的词元 ID](/roller/docs/export/traces/) 选 `tokens`，本地数据集目录选 `hf`。`--min-score` 适用于 SFT 和 XTuner，会排除没有评分的样本。

基准评测先[选择适配器](/roller/docs/benchmarks/catalog/)，完成后用 `roller bench report RUN_DIR --format markdown` 打印报告。追加 `--output report.json` 可同时保存底层 JSON。
