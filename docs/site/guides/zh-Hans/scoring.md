---
title: "评分方法"
description: "区分任务失败与评分缺失，定位到对应轨迹。"
mdx:
  format: mdx
---

# 评分方法

## 读取报告

使用[基准指南](/roller/docs/benchmarks/)中生成的运行目录。请同时保留原始 JSON 和可读报告。

```bash
run="$ROLLER_BENCH_OUTPUT/wildclawbench"
roller bench report "$run" --format markdown > report.md
roller bench report "$run" --format csv --output report.json > report.csv
```

## 核对分母

报告按模型分组，必要时再按适配器分组。每个已采集的样本都计入模型分母，包括智能体启动出错的样本。计划中没有产出样本的请求单独列出。

有效的零分属于已评分。评分器出错会留下未评分样本。若三个样本分别为 1 分、0 分和缺失，仅已评分样本的均值是 0.5，全样本均值是 1/3。请同时记录两种样本数。

## 恢复缺失评分

先检查评分器输出和凭据。修复原因后，在原有 `roller collect` 命令上追加 `--resume --resume-unscored`。临时工作区已经销毁，相关智能体会重新执行。用 `--grader-retries` 可在容器仍然存活时重试评分。
