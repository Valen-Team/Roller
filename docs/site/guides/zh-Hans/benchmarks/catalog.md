---
title: "选择评测基准"
description: "按实验目的准备数据、运行环境和评分器。"
displayed_sidebar: main
mdx:
  format: mdx
---

# 选择评测基准

## OpenClaw 任务

在实际运行任务的环境中执行 `roller bench list`，再到空目录执行 `roller init`，获取配套的 YAML 文件。模型和裁判变量见[基准评测](/roller/docs/benchmarks/)。

- **WildClawBench** 使用 `wildclawbench.yaml` 和 `WILDCLAWBENCH_ROOT`。固定任务镜像、搜索服务和裁判。
- **QwenClawBench** 使用 `qwenclawbench.yaml` 和 `QWENCLAWBENCH_ROOT`。保持 OpenClaw 配置和每题运行次数 `runs_per_task` 一致，模板中为 3 次。
- **PinchBench** 使用 `pinchbench.yaml` 和 `PINCHBENCH_ROOT`。在同一任务集上比较，默认使用 `core`，也可选择 `all` 或 `automated-only`。

需要用工具解答图像问题时，参阅 [VIALS 和 ZeroBench](/roller/docs/benchmarks/vision/)。

## SkillsBench {#skillsbench}

把 `SKILLSBENCH_ROOT` 指向包含 `tasks/` 和任务清单的仓库目录。用同一套 OpenCode 配置对比启用和禁用技能的效果。第二组需要**同时加载两份附加配置**，最后一份只改实验条件和运行名称。

```bash
b=examples/benchmarks
roller bench run --config "$b/base.yaml" \
  --extra-config "$b/skillsbench.yaml" --dry-run
roller bench run --config "$b/base.yaml" \
  --extra-config "$b/skillsbench.yaml" \
  --extra-config "$b/skillsbench-no-skill.yaml" --dry-run
```

两份计划中的任务 ID 应一致，每题均采样 3 次。去掉 `--dry-run` 实跑后，在 `ROLLER_BENCH_OUTPUT` 下对比 `skillsbench-with-skill` 和 `skillsbench-no-skill`。先按任务 ID 对齐并[检查未评分样本](/roller/docs/scoring/)，再比较均值。

## SWE-Bench Pro {#swebench-pro}

准备[官方仓库](https://github.com/scaleapi/SWE-bench_Pro-os)，保留 `run_scripts/`，将公开测试集放在仓库根目录的 `test.jsonl`。若使用 `test.parquet`，需安装 `roller-agent[swebench-pro]`。将 `SWEBENCH_PRO_ROOT` 指向该目录。

在[单条任务预演](/roller/docs/harnesses/setup/)中将 `--tasks examples/tasks/tasks.jsonl` 替换为 `--bench swebench-pro --bench-root "$SWEBENCH_PRO_ROOT"`。核对能否获取该实例的 Linux amd64 镜像。排查补丁失败时，用同一实例对应的测试脚本和解析器复核。

## 其他适配器

[源码仓库](https://github.com/Valen-Team/Roller/tree/main/examples/benchmarks)还提供以下模板。如果 `roller bench list` 中没有对应 ID，可在独立环境中进入包含该适配器的源码目录，运行 `python -m pip install .`，再到空目录重新生成示例。

- `clawbench` 使用 `CLAWBENCH_ROOT` 加载浏览器任务，默认选取 `v2`。
- `clawprobench` 使用 `CLAWPROBENCH_ROOT` 加载工作区任务，默认选取 `core`。
- `claw-eval` 使用 `CLAW_EVAL_ROOT` 加载模拟服务和用户任务，默认选取 `all`。
