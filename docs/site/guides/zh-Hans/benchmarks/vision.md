---
title: "VIALS 与 ZeroBench"
description: "预演一道视觉题，核对评分器从哪里读取最终答案。"
displayed_sidebar: main
mdx:
  format: mdx
---

# VIALS 与 ZeroBench

在 [Roller 源码仓库](https://github.com/Valen-Team/Roller)根目录运行。用 `MODEL` 和 `MODEL_BASE` 指定支持图像的模型及其 Chat Completions 接口。预演时脚本可能下载数据集。移除 `--dry-run` 会启动智能体，可能产生费用。

## VIALS {#vials}

使用 Python 3.12 或更新版本并安装 Docker。按模型服务要求设置 `OPENAI_API_KEY`，再用 `JUDGE_BASE_URL`、`JUDGE_API_KEY` 和 `JUDGE_MODEL` 配置裁判。

```bash
python -m pip install 'roller-agent[stirrup,vials]'
docker build -t roller-vials docker/vials
bash examples/cookbook/vials-stirrup/collect.sh --limit 1 --dry-run
```

计划应包含一道题、三次采样。Stirrup 在断网容器中运行工具。评分器读取 `/task/answer.txt` 中最后一行以 `ANSWER:` 开头的内容。缺文件或缺答案行记零分，裁判请求失败则保留为未评分。

## ZeroBench {#zerobench}

Claude Code 示例需要已注册的 `SANDBOX_PROVIDER` 和预装 Claude Code 及离线图像工具的 `SANDBOX_TEMPLATE`，详见[模板要求](https://github.com/Valen-Team/Roller/tree/main/examples/cookbook/zerobench-claude-code)。服务需要密钥时设置 `ANTHROPIC_API_KEY`。脚本会采集[词元 ID](/roller/docs/export/traces/)，请确认接口支持返回这些数据。

```bash
python -m pip install 'roller-agent[zerobench]'
SAMPLES=1 ZEROBENCH_VARIANT=zerobench_subquestions \
  bash examples/cookbook/zerobench-claude-code/collect.sh --limit 1 --dry-run
```

这条命令只预演一道子题。脚本默认使用主集 `zerobench`，每题采样 5 次。评分器提取最终消息中最后一组 `{...}`，与参考答案严格匹配，无需裁判。用作评测的题目应与训练集隔离。

## 读懂报告

假设一道题采样 3 次，全部完成评分，答对 2 次。`avg@3` 为 2/3，至少答对一次的 `pass@3` 为 1。VIALS 另报 `pass^3`，要求 3 次全部答对，因此本例为 0。跨实验比较时固定任务集、采样次数，并核对[评分覆盖情况](/roller/docs/scoring/)。

[其他评测基准](/roller/docs/benchmarks/catalog/)
