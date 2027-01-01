---
title: "基准评测"
description: "通过版本化配置文件复现一次基准评测。"
mdx:
  format: mdx
---

# 基准评测

## 选择适配器

每个适配器将基准转换成 Roller 任务，并连接对应评分器。先列出已安装的适配器，再生成配置示例。

```bash
roller bench list
roller init
```

[选择适配器与对比 SkillsBench 配置](/roller/docs/benchmarks/catalog/) · [运行 VIALS 或 ZeroBench](/roller/docs/benchmarks/vision/)

## 准备 WildClawBench

按[基准仓库](https://github.com/InternLM/WildClawBench)的说明准备数据和镜像。将 `WILDCLAWBENCH_ROOT` 设为本地目录，核对 `examples/benchmarks/wildclawbench.yaml` 中的镜像。

在终端中设置以下变量，密钥保留在 YAML 之外。

- `base.yaml` 使用 `ROLLER_MODEL_ID`、`ROLLER_MODEL_BASE_URL` 和 `ROLLER_MODEL_API_KEY`，输出写入 `ROLLER_BENCH_OUTPUT` 指定的目录。
- WildClawBench 还需 `ROLLER_JUDGE_BASE_URL`、`ROLLER_JUDGE_MODEL`、`ROLLER_JUDGE_API_KEY` 和 `ROLLER_SEARCH_API_KEY`。

## 核对计划

```bash
roller bench run \
  --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/wildclawbench.yaml \
  --dry-run
```

后加载的配置覆盖先前设置。对象递归合并，列表与标量整体替换。请核对最终的任务数、模型、超时限制、采样次数和评分并发量。

## 运行并生成报告

准备好调用模型和评分器后，去掉预演参数。运行会将配置来源写入 `info.json` 的 `bench_run_config`。

```bash
roller bench run \
  --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/wildclawbench.yaml
roller bench report "$ROLLER_BENCH_OUTPUT/wildclawbench"
```

一并保留 `tasks.jsonl` 和 `bench-report.json`。比较两组结果前，先检查[缺失评分对分母的影响](/roller/docs/scoring/)。
