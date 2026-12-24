<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roller-logo-dark.png">
    <img src="assets/roller-logo.png" alt="Roller" width="120">
  </picture>
</p>
<h1 align="center">Roller</h1>
<p align="center"><strong>采集、评测并发布 Agent 轨迹</strong></p>
<p align="center">Roller 在你的 task 或 Benchmark 上运行 Claude Code、Codex、OpenClaw 等 8 种 Harness，完成各 sample 评分，也能导入本机已有的会话。每次 run 都可以导出为 SFT 训练数据、XTuner、ATIF 和 Hugging Face 数据集。</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40591"><img src="https://img.shields.io/badge/arXiv-2611.40591-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=4B5563" alt="arXiv:2611.40591"></a>
  <a href="https://huggingface.co/papers/2611.40591"><img src="https://img.shields.io/badge/HF_Daily_Paper-2611.40591-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=4B5563" alt="Hugging Face Daily Paper: 2611.40591"></a>
  <a href="#harnesses"><img src="https://img.shields.io/badge/Harnesses-8-00866F?style=flat&amp;labelColor=4B5563" alt="8 种 Harness"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Benchmarks-7-00866F?style=flat&amp;labelColor=4B5563" alt="7 个 Benchmark 适配器"></a>
  <a href="https://pypi.org/project/roller-agent/"><img src="https://img.shields.io/pypi/v/roller-agent?style=flat&amp;labelColor=4B5563&amp;color=00866F" alt="PyPI 版本"></a>
  <a href="https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories"><img src="https://img.shields.io/badge/Dataset-WildClawBench_trajectories-00866F?style=flat&amp;logo=huggingface&amp;labelColor=4B5563" alt="Hugging Face 上的 Roller-WildClawBench-Trajectories 数据集"></a>
  <a href="https://github.com/Valen-Team/Roller/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Valen-Team/Roller/tests.yml?branch=main&amp;style=flat&amp;labelColor=4B5563&amp;label=tests" alt="测试状态"></a>
  <a href="https://discord.gg/TcVX8ks7bw"><img src="https://img.shields.io/badge/Discord-Valen_Team-00866F?style=flat&amp;logo=discord&amp;logoColor=white&amp;labelColor=4B5563" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="许可证：Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-6B7280?style=flat&amp;logo=python&amp;logoColor=FFD43B&amp;labelColor=4B5563" alt="Python 3.10+"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong><br>
  <a href="https://arxiv.org/abs/2611.40591">技术报告</a> · <a href="https://huggingface.co/papers/2611.40591">HF Paper</a> · <a href="https://valen-team.github.io/zh-Hans/roller/">文档</a> · <a href="https://valen-team.github.io/zh-Hans/roller/start/getting-started/">快速上手</a> · <a href="https://valen-team.github.io/zh-Hans/roller/start/cli-reference/">CLI 参数</a> · <a href="https://valen-team.github.io/zh-Hans/roller/cookbook/">Cookbook</a> · <a href="examples/README.md">示例</a>
</p>

<p align="center">
  Valen Team 的更多项目：<a href="https://github.com/Valen-Team/Valen/blob/main/README_zh.md">Valen-Decision</a>，多模态 System One 决策模型 · <a href="https://github.com/Valen-Team/open-skydive/blob/main/README.zh-CN.md">Open Skydive</a>，支持语音、OCR 与视觉引导的可打断桌面 Agent
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/hero-zh-dark.svg">
    <img src="assets/diagrams/hero-zh-light.svg" alt="Roller 的四种用法。训练数据：roller export --format sft 导出保留 reasoning、图片和上下文压缩分段的 SFT 记录。Benchmark 评测：roller collect --bench 用 8 种 Harness 运行 7 个 Benchmark 并完成各 sample 评分。本机会话：roller import 把本机的 Claude Code、Codex、OpenCode 和 Pi 会话导入成一次 run。数据集：roller export --format hf 导出脱敏后的 Hugging Face 数据集目录。四种用法写的是同一个运行目录，用 roller view 打开。" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#what-roller-does">Roller 能做什么</a> · <a href="#news">最新动态</a> · <a href="#quick-start">快速开始</a> · <a href="#harnesses">Harness</a> · <a href="#benchmarks">Benchmark</a> · <a href="#outputs">产物</a> · <a href="#architecture">架构</a> · <a href="#documentation">文档</a> · <a href="#contributing">参与贡献</a>
</p>

<a id="what-roller-does"></a>
<a id="introduction"></a>
<a id="highlights"></a>

## Roller 能做什么

```bash
uv tool install roller-agent    # 或：python -m pip install roller-agent
```

### 1. 把 Agent 运行变成训练数据

每个成功的 rollout 在 `sft.jsonl` 中生成一条 `messages` + `tools` 记录。记录保留模型的可见 reasoning，包含图片的消息采用标准 OpenAI 多模态内容列表（`text` 与 `image_url` 块）。Agent 压缩上下文时，每段通过校验的上下文窗口作为独立记录导出至 `sft_segments/`。对评过分的 run，可以按得分筛选，或一键导出为 XTuner 多模态 JSONL：

```bash
roller export runs/wildclaw --format sft --min-score 0.5 --output training
roller export runs/wildclaw --format xtuner --min-score 0.5 --output training-xtuner
```

[SFT 数据格式 →](https://valen-team.github.io/zh-Hans/roller/traces/sft-format/)

### 2. 一条命令跑完一个 Benchmark

`roller collect --bench` 转换 Benchmark 任务，用对应支持的 Harness 执行（VIALS 生成的任务仅使用 Stirrup，其余 6 个支持容器内运行的 Harness），在 sample 所在的容器或沙箱中执行评分程序（VIALS 容器不联网，在 Roller 进程内评分），并写出 `bench-report.json`。已适配 WildClawBench、SkillsBench、PinchBench、QwenClawBench、SWE-Bench Pro、VIALS 和 ZeroBench。

```bash
roller collect --bench wildclawbench --bench-root ~/WildClawBench \
  --model <provider>/<model> --model-config <models.json> \
  --harness openclaw --openclaw-image ghcr.io/valen-team/roller-wildclaw-base:1.3-clean.1 \
  --parallel 4 --output runs --run-name wildclaw
```

[Benchmark ↓](#benchmarks)

<a id="import"></a>

### 3. 导入本机已有的会话

`roller import` 把本机的 Claude Code、Codex、OpenCode 和 Pi 会话导入成一次 run，每个会话生成一个 sample。不需要 Docker、模型服务和任务列表。

```bash
roller import --dry-run                             # 按项目列出会话
roller import --output runs --run-name my-sessions
roller view runs/my-sessions
```

Roller 读取 `~/.claude/projects`、`~/.codex/sessions` 和 `~/.codex/archived_sessions`，包括压缩的 Codex 会话。`--harness`、`--since`、`--project` 用于筛选，再次运行会导入新增和有变化的会话。

对于 OpenCode，`roller import --harness opencode` 读取其 SQLite 数据库（`$OPENCODE_DATA_DIR`、`$XDG_DATA_HOME/opencode` 或 `~/.local/share/opencode` 下的 `opencode.db`）中的根会话，子 agent 会话不导入。没有上下文压缩的会话同时导出 SFT。

对于 Pi v1.6.1，运行 `roller import --harness pi` 可读取 `~/.pi/agent/sessions` 下的 v3 JSONL 会话，也可显式指定文件或目录。Viewer 展示 Pi 从磁盘重开时选中分支的原始历史，原始 JSONL 不作改动。

如需导出 SFT，请在导入前把捕获的 `roller.call/v1` JSONL 放在原会话旁边，例如 `session.jsonl` 对应 `session.jsonl.calls.jsonl`。Roller 用原生助手响应 ID 匹配完整的 Chat Completions 调用，逐次把重建的文本消息和函数工具定义与真实请求对照。通过验证的调用写入 `sft_segments.jsonl`，每条记录仅把本次助手回复作为训练目标。缺少匹配的调用证据或遇到不支持的变换时，会话仍可查看，并显示 SFT 不可用的原因。

[会话导入指南 →](https://valen-team.github.io/zh-Hans/roller/traces/import/)

### 4. 把一次 run 发布成数据集

`roller export --format hf` 把采集或导入的 run 打包成 Hugging Face 数据集目录，Hub 用轨迹查看器直接打开。导出时替换 run 的模型端点、主机名、主机路径、home 目录、用户名和凭据取值，无法归类的残留写入 `<output>.redaction-report.json`。

```bash
roller export runs/my-sessions --format hf --output my-sessions-hf
roller export runs/my-sessions                      # ATIF，Harbor 的轨迹格式
```

上传前查看这份报告，用 `--redact-rules FILE` 补充规则，再用密钥扫描工具扫一遍输出目录。[Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories) 收录 OpenClaw、Codex、Claude Code、DeepSeek Harness 和 OpenCode 的 1,680 次尝试，[Cookbook](https://valen-team.github.io/zh-Hans/roller/cookbook/wildclawbench-open-models/) 提供可运行的采集示例。

[Hugging Face 导出 →](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/#hugging-face-export) · [ATIF 导出 →](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/#atif-export)

### 用 Viewer 浏览每次 run

`roller view RUN_DIR` 打开只读 Web 界面，用于浏览 task、对比模型和查看每个 step，支持 Benchmark 得分、得分筛选和用户消息图片。

<p align="center">
  <a href="assets/demo/viewer-trajectory.gif"><img src="assets/demo/viewer-trajectory.gif" alt="在 Roller Viewer 中逐步查看单个 rollout：搜索 task、选择模型，并展开各个 step 的 reasoning、工具调用与工具结果" width="32%"></a>
  <a href="assets/demo/viewer-models.gif"><img src="assets/demo/viewer-models.gif" alt="Roller Viewer 中合成 task 在两个模型间的得分与轨迹对比" width="32%"></a>
  <a href="assets/demo/viewer.png"><img src="assets/demo/viewer.png" alt="Roller Viewer：左侧为样本导航，中间显示用户消息图片，右侧为 Inspector" width="32%"></a>
</p>
<p align="center"><sub>以上内容使用合成演示数据录制自内置 Viewer。左：单个 rollout 的 reasoning、工具调用和工具结果；中：同一 task 在多个模型间的对比；右：完整界面。点击图片可查看原图。</sub></p>

<a id="news"></a>

## 最新动态

- **2026-12-24**：Roller 0.8.1。修复 OpenClaw 2026.11.10 会话读取（#239）与包裹 JSON 列表的 `roller bench report` 评分（#231），新增可选 [Alibaba ROCK 远程沙箱 provider](providers/rock/README.md)（#236）、`roller completion bash|zsh|fish`（#219）、`roller doctor --json`（#224）、`roller bench list --json`（#222）、Markdown/CSV 评测报告（#226），以及 [QwenClawBench](examples/cookbook/qwenclawbench-openclaw/README.md)、[Pi 导入](examples/cookbook/pi-local-import/README.md) 与 [vLLM token IDs](examples/cookbook/token-ids-vllm/README.md) 示例。
- **2026-11-30**：发布技术报告 [Roller: Agent Trajectory Collection Across Models and Harnesses](https://arxiv.org/abs/2611.40591)（[PDF](https://arxiv.org/pdf/2611.40591) · [Hugging Face Daily Paper](https://huggingface.co/papers/2611.40591)），系统阐述了请求级轨迹捕获、压缩分段 SFT 导出以及跨 Harness Benchmark 评分架构。
- **2026-11-30**：Roller 0.8.0。[`roller import`](https://valen-team.github.io/zh-Hans/roller/traces/import/) 支持导入 OpenCode 和 Pi 原生会话（[OpenCode 导入示例](examples/cookbook/opencode-local-import/README.md)），带有捕获 Calls 的 Pi 会话可导出逐次校验的 SFT。Codex 和 OpenCode 可在远程沙箱（`--sandbox-provider`）中运行单智能体 task 清单，并附[快速上手](examples/cookbook/remote-sandbox-codex-opencode/README.md)。新增 `roller doctor`、`roller bench report --json`、压缩窗口诊断（`window_break`，以及指明 Call 和 ACTF 步骤的报错），以及 Harness、bench 适配器和沙箱 provider 的贡献指南。
- **2026-11-27**：Roller 0.7.0。新增 [Stirrup Harness](https://valen-team.github.io/zh-Hans/roller/harnesses/stirrup-configuration/)、Claude Code 远程沙箱运行（`--sandbox-provider` 与可选 `route_http`）、[VIALS](https://valen-team.github.io/zh-Hans/roller/benches/vials/) 和 [ZeroBench](https://valen-team.github.io/zh-Hans/roller/benches/zerobench/) 适配、OpenAI 多模态 SFT 格式与 `roller export --format xtuner`、`--training-files-only` 精简留存模式，升级全部 8 种 Harness 固定版本，并完成内部模块的分层解耦重构。
- **2026-11-20**：Roller 0.6.0。全量 Harness 支持 [token id 与 logprob 采集](https://valen-team.github.io/zh-Hans/roller/traces/token-ids/)（`--token-ids` 配合 `--capture-calls`，以及 `roller export --format tokens`），新增 Claude Code / Codex 代理协议转换（`--claude-chat-completions`、`--codex-chat-completions`）与 OpenCode WildClawBench Cookbook 示例。
- **2026-11-19**：Roller 0.5.0。`roller import` 已随 PyPI 版本发布。DeepSeek Harness 可以用 `--sandbox-provider e2b` 在 [E2B 沙箱](https://valen-team.github.io/zh-Hans/roller/harnesses/deepseek-configuration/#在-e2b-上运行-wildclawbench)里采集 WildClawBench，采集端不需要 Docker daemon。采集开始前检查凭据，并记录进度和 ETA；`roller clean` 清理已退出采集进程留下的容器；`roller export --format sft --min-score` 按得分筛选训练数据。
- **2026-11-18**：[会话导入](https://valen-team.github.io/zh-Hans/roller/traces/import/)。`roller import` 把本机已有的 Claude Code 和 Codex 会话导入成 Roller run，Viewer 和各种导出像读取采集的 run 一样读取它。
- **2026-11-17**：[使用 OpenClaw 和 Codex 采集 WildClawBench](https://valen-team.github.io/zh-Hans/roller/cookbook/wildclawbench-open-models/)：四个自部署模型、可浏览的轨迹与评分、公开任务镜像和可运行的采集示例。
- **2026-11-16**：[Hugging Face 导出](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/#hugging-face-export)和 [ATIF 导出](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/#atif-export)。首个数据集是 [Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories)。
- **2026-11-15**：Roller 已发布至 PyPI，包名为 [`roller-agent`](https://pypi.org/project/roller-agent/)。`roller init` 将示例 task 和配置模板写入工作目录。

<details>
<summary>更早</summary>

- **2026-11-11**：支持上下文压缩场景下的 SFT 导出。Task Agent 压缩上下文时，每段通过校验的上下文窗口作为独立的 SFT 记录导出至 `sft_segments/`。
- **2026-11-08**：新增 QwenClawBench 适配，覆盖 8 个领域的 100 个任务，支持自动评分、混合评分和单题多次运行。
- **2026-11-05**：新增 SkillsBench 与 PinchBench 一键评测；SFT 记录支持图片。
- **2026-11-01**：新增 Hermes、OpenCode、DeepSeek Harness 和 Pi Agent，支持的 Harness 增至 7 种。

</details>

各版本的全部变更见 [CHANGELOG](CHANGELOG.md)。

<a id="quick-start"></a>

## 快速开始

以下步骤使用默认 Harness OpenClaw 完成首次轨迹采集。

### 1. 安装

环境要求：Python 3.10 及以上版本、Git 以及正在运行的 Docker daemon。在 macOS 上使用 Docker Desktop 时，需在 **Settings → Resources → Network** 中启用 **Enable host networking** 并重启 Docker Desktop。

```bash
uv tool install roller-agent
# 或使用 pip
# python -m pip install roller-agent
docker pull ghcr.io/openclaw/openclaw:2026.11.10
mkdir roller-quickstart && cd roller-quickstart
roller init                     # 写入示例 task 和配置模板
```

### 2. 配置模型

复制环境变量模板，设置 `MY_PROXY_BASE_URL` 和 `MY_PROXY_API_KEY`，并将变量导出到当前 shell：

```bash
cp examples/env/api.env.example examples/env/api.env
# 编辑 examples/env/api.env，然后导出其中的变量：
set -a; source examples/env/api.env; set +a
```

在 [`examples/config/openclaw/models.json`](examples/config/openclaw/models.json) 中，将模型 `id` 设置为服务端使用的模型名称。命令中以 `<provider>/<id>` 引用模型；使用示例文件时，模型引用为 `my-openai-proxy/my-model`。若服务仅支持 `/chat/completions`，需将 `api` 由 `openai-responses` 改为 `openai-completions`。

### 3. 采集

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 4 --retries 1 --timeout 600 \
  --output runs --run-name quickstart
```

可以先加 `--dry-run`：解析 task、校验输入文件并输出计划创建的 rollout，不启动容器，也不调用模型 API。如需对比多个模型，可重复指定 `--model`，每个 task 将对每个模型各执行一次。

### 4. 查看结果

```bash
roller view runs/quickstart
```

打开终端输出的地址（默认 `http://127.0.0.1:17865`）。

### Shell 补全

上面安装的 `main` 分支已包含 Shell 补全。按所用 shell 加载脚本。把对应命令写入 shell 配置文件，新会话就会自动加载：

```bash
eval "$(roller completion bash)"  # bash
autoload -Uz compinit && compinit && eval "$(roller completion zsh)"  # zsh
roller completion fish | source   # fish
```

补全范围包括子命令、选项和 `--harness`、`--bench`、`--format` 等固定取值。

### 长时间运行

- **进度。** 采集开始前检查必要凭据，将进度、ETA 和心跳写入 `collect.log`，连续 10 个 error 后停止派发（`--max-consecutive-errors 0` 关闭）。
- **Resume。** 在原命令中添加 `--resume`，跳过已完成的 sample。可以增加 task 和模型；若 `lock.json` 中记录的其他配置发生变化，Roller 报告差异并退出。
- **评分失败。** 评分程序失败时先在存活的容器内重试，`--resume --resume-unscored` 重跑评分失败的 Agent。
- **残留容器。** `roller clean RUN_DIR --dry-run` 列出已退出采集进程留下的容器。

[快速上手指南 →](https://valen-team.github.io/zh-Hans/roller/start/getting-started/)

<a id="harnesses"></a>

## Harness

Harness 是容器内的 Agent 运行时，负责启动 Agent、提供工具并调用模型 API。可通过 `--harness` 为全部 task 指定 Harness，或在 task 中通过 `harness` 字段单独指定。8 种 Harness 使用相同的 task 格式，产生的 sample 采用相同的目录结构。

| Harness | 模型 API | 说明 |
| --- | --- | --- |
| OpenClaw（默认） | OpenAI Responses 或 Chat Completions | 自定义模型与开源模型；支持多模态输入 |
| Codex | Responses | Codex CLI；适用于 GPT 及兼容 Responses 的服务 |
| Claude Code | Anthropic `/v1/messages` | Claude Code；支持原生 thinking |
| Hermes | OpenAI Chat Completions | Hermes Agent；提供终端与文件工具 |
| OpenCode | OpenAI Chat Completions | OpenCode CLI session；提供文本与文件工具 |
| DeepSeek Harness | DeepSeek Chat Completions | 官方 SDK；提供单个持久化 Bash 工具 |
| Pi Agent | OpenAI Chat Completions | Pi SDK；提供 7 个工具：`read`、`bash`、`edit`、`write`、`grep`、`find`、`ls` |
| Stirrup | OpenAI Chat Completions | Stirrup 0.2.2；提供 `code_exec`、`view_image`、`finish`；Agent 在 Roller 进程中运行，容器执行它的代码 |

### 能力矩阵

| Harness | Docker | 远程沙箱 | User Simulator | `--capture-calls` 与 `--token-ids` | `roller import` | 预构建镜像 |
| --- | --- | --- | --- | --- | --- | --- |
| OpenClaw | 支持 | — | 支持 | 支持 | — | 上游（`ghcr.io/openclaw/openclaw:2026.11.10`） |
| Codex | 支持 | 单智能体任务（`--sandbox-provider`） | 支持 | 支持（`--token-ids` 需 `--codex-chat-completions`） | 支持（`~/.codex`） | `ghcr.io/valen-team/roller-codex:0.172.0` |
| Claude Code | 支持 | 支持（`--sandbox-provider`） | 支持 | 支持（`--token-ids` 需 `--claude-chat-completions`） | 支持（`~/.claude`） | 本地构建（`docker/claude-code`） |
| Hermes | 支持 | — | 支持 | 支持 | — | `ghcr.io/valen-team/roller-hermes:8fc037444731` |
| OpenCode | 支持 | 单智能体任务（`--sandbox-provider`） | 支持 | 支持 | 支持（`~/.local/share/opencode`） | `ghcr.io/valen-team/roller-opencode:1.19.6` |
| DeepSeek Harness | 支持 | 仅 WildClawBench（`e2b` / `roller.sandbox_providers`） | 支持 | 支持 | — | `ghcr.io/valen-team/roller-deepseek:0.2.2rc2` |
| Pi Agent | 支持 | — | 支持 | 支持 | 支持（`~/.pi/agent/sessions`） | `ghcr.io/valen-team/roller-pi:1.6.1` |
| Stirrup | 支持 | 支持（`roller.sandbox_providers`） | — | 支持 | — | 基础镜像（`python:3.13-slim`） |

OpenClaw 通过 `--model-config` 读取模型定义，其余七种 Harness 使用 `--api-base` 与 `--api-key-env`；同一次运行组合多种 Harness 时，各 Harness 使用带前缀的参数，例如 `--hermes-api-base` 与 `--hermes-api-key-env`。除 Stirrup 外，所有 Harness 均可作为 Task Agent 或 [User Simulator](https://valen-team.github.io/zh-Hans/roller/tasks/user-simulator/)，后者由另一个模型扮演用户并生成下一条用户消息。

Stirrup 每个 task 运行一条 prompt，需要 Python 3.12 及以上和 `stirrup` extra（`pip install 'roller-agent[stirrup]'`）。它不能与 `pdf` extra 同时安装。请求由以下参数设置：`--stirrup-max-steps`、`--stirrup-context-length`（上下文用到 70% 时摘要历史）、`--stirrup-output-tokens`（`max_tokens`）、`--stirrup-command-timeout`、`--stirrup-temperature`、`--stirrup-top-p`、`--stirrup-seed`（每个 sample 的 seed 由它、task ID 和 sample 序号导出），以及用于其他请求字段的 `--stirrup-request-set KEY=JSON`；`--thinking` 写入 `chat_template_kwargs.reasoning_effort`。镜像只需带 bash、GNU coreutils 和 task 需要的软件，默认 `python:3.13-slim`。

rollout 在 Docker 容器中运行。DeepSeek Harness 还可以在 E2B 沙箱里运行 WildClawBench：安装 `roller-agent[e2b]` 并传入 `--sandbox-provider e2b --sandbox-template NAME`，见 [DeepSeek 指南](https://valen-team.github.io/zh-Hans/roller/harnesses/deepseek-configuration/#在-e2b-上运行-wildclawbench)。Stirrup 也可以用远程沙箱：provider 包在 `roller.sandbox_providers` entry point 下注册，`--sandbox-provider NAME --sandbox-template NAME` 选定它和它的环境；agent 留在 Roller 进程里，沙箱执行它的命令。Claude Code 同样支持远程沙箱，在沙箱内直接启动模板挂载的 CLI（可通过 `--claude-sandbox-binary` 指定路径）。无外网出口的沙箱无法直连本地代理，provider 可选的 `route_http` 会经由沙箱 API 将 CLI 请求转回采集宿主机上的请求记录代理，`--wire-trace full`、`--capture-calls` 和 `--token-ids` 产出的文件与 Docker 模式一致。

使用 [Alibaba ROCK 沙箱](providers/rock/README.md)时，在仓库根目录用采集端的 Python 环境执行 `python -m pip install -e ./providers/rock`。设置 `ROCK_BASE_URL`，如需鉴权再设置 `ROCK_API_KEY`。采集时传入 `--sandbox-provider rock --sandbox-template 镜像名@sha256:摘要`，镜像需预装对应的 Harness 和相同版本的 Roller，沙箱需能访问模型端点。在 ROCK 上运行 Claude Code 时，需指定 `--wire-trace off`，并使用沙箱能直连的 Messages 端点。

Codex 和 OpenCode 可以在远程沙箱中运行单智能体 task 清单。使用 E2B 时，运行 `python -m pip install 'roller-agent[e2b]'`。采集时使用 `--harness codex` 或 `--harness opencode`，加上 `--sandbox-provider NAME --sandbox-template NAME`，显式声明的输入需设置 `files.input_mode` 为 `copy`。Codex 模板需提供 `codex`，并在 Python 路径安装与采集端相同版本的 Roller；OpenCode 模板按 [docker/opencode/README.md](docker/opencode/README.md) 构建。[远程沙箱快速上手](examples/cookbook/remote-sandbox-codex-opencode/README.md) 用两种 Harness 运行同一条 task。请求记录器在沙箱内启动，可借助 provider 的可选 `route_http` 访问模型端点。采集 token ID 时，将 `--capture-calls --codex-chat-completions --token-ids` 与能返回 token ID 且采集端可探测的 Chat Completions 端点一起使用。

各 Harness 的指南：[OpenClaw](https://valen-team.github.io/zh-Hans/roller/harnesses/openclaw-configuration/) · [Codex](https://valen-team.github.io/zh-Hans/roller/harnesses/codex-configuration/) · [Claude Code](https://valen-team.github.io/zh-Hans/roller/harnesses/claude-code-configuration/) · [Hermes](https://valen-team.github.io/zh-Hans/roller/harnesses/hermes-configuration/) · [OpenCode](https://valen-team.github.io/zh-Hans/roller/harnesses/opencode-configuration/) · [DeepSeek](https://valen-team.github.io/zh-Hans/roller/harnesses/deepseek-configuration/) · [Pi Agent](https://valen-team.github.io/zh-Hans/roller/harnesses/pi-configuration/) · [Stirrup](https://valen-team.github.io/zh-Hans/roller/harnesses/stirrup-configuration/)。

<a id="benchmarks"></a>

## Benchmark

Bench 适配器将 Benchmark 任务转换为 Roller task，并在各 sample 的运行容器内完成评分；VIALS 的容器不联网，在 Roller 进程里对取回的答案文件评分。评分失败与零分分开记录，`bench-report.json` 按模型分别汇总，失败的 sample 计入分母。

在开发版源码目录用 `python -m pip install -e .` 安装后，运行 `roller bench report RUN_DIR --format markdown` 可生成适合贴进 README 或 PR 的模型对比表。使用 `--format csv > report.csv` 可按模型和类别导出成绩。如果有计划内的采样尚未产生样本，Markdown 会在表后说明，CSV 每行的 `run_planned_count` 和 `run_missing_count` 会列出本次运行的计划总数和缺失数。

CSV 原样保留标签。请通过电子表格的 CSV 导入对话框打开文件，并将 `model`、`harness` 和 `category` 三列设为**文本**，这样 `=baseline` 等标签就会按原文显示。

| Bench | 默认 Harness | 范围 |
| --- | --- | --- |
| [WildClawBench](https://valen-team.github.io/zh-Hans/roller/benches/wildclawbench/) | `openclaw` | 6 个类别的 60 个真实场景任务 |
| [SkillsBench](https://valen-team.github.io/zh-Hans/roller/benches/skillsbench/) | `opencode` | 每个任务构建独立环境；分 with-skill 与 no-skill 两组运行，由官方 verifier 评分 |
| [PinchBench](https://valen-team.github.io/zh-Hans/roller/benches/pinchbench/) | `openclaw` | 自动评分、LLM judge、混合评分与多 session 任务 |
| [QwenClawBench](https://valen-team.github.io/zh-Hans/roller/benches/qwenclawbench/) | `openclaw` | 8 个领域的 100 个任务，支持单题多次运行 |
| [SWE-Bench Pro](https://valen-team.github.io/zh-Hans/roller/benches/swebench-pro/) | `openclaw` | 11 个仓库的 731 个软件工程任务，在官方实例镜像中用隐藏测试评分 |
| [VIALS](https://valen-team.github.io/zh-Hans/roller/benches/vials/)（[Cookbook](examples/cookbook/vials-stirrup)） | `stirrup` | 161 道科学图像题，借助代码执行作答，由 LLM 判分；每题 3 次采样，报告 pass^3、avg@3、pass@3 |
| [ZeroBench](https://valen-team.github.io/zh-Hans/roller/benches/zerobench/)（[Cookbook](examples/cookbook/zerobench-claude-code)） | `claude-code` | 100 道主问题或 334 道子问题，图像作为文件供 Agent 裁剪查看；采用官方严格的 `{final answer}` 规则无 judge 评分，报告 avg@k 与 pass@k |

bench 运行用 `roller collect --bench` 启动，写法见[一条命令跑完一个 Benchmark](#what-roller-does)；也可以写成 YAML 文件，用 `roller bench run --config ...` 启动，见 [Benchmark 运行配置](https://valen-team.github.io/zh-Hans/roller/benches/benchmark-standard/)。各 bench 指南列出了须与上游保持一致的配置，以及评分程序所需的环境变量。接入新的 bench 见 [Bench 接入与评分](https://valen-team.github.io/zh-Hans/roller/benches/bench-format/#6-加一个新-bench)。

<a id="tasks"></a>

## Task

task 是一个 JSON 对象。最小 task 包含 schema 版本、ID 和 prompt：

```json
{"schema_version":"roller.task/v1","id":"hello","prompt":"计算 2+3，只回复数字。"}
```

task 列表可以是 `.jsonl` 文件、JSON 数组或 `{"tasks": [...]}` 形式的对象。可选字段用于定义预先写好的多轮用户消息（`messages`）、输入文件与 Context 文件（`files`）、由 Roller 完整回收的输出目录（`files.output_dir`）、环境变量与 setup 命令（`runtime`）、该 task 使用的 Harness（`harness`）和 `user_simulator`。全部字段见 [Task 格式参考](https://valen-team.github.io/zh-Hans/roller/tasks/task-format/)。

<a id="outputs"></a>

## 产物

每次运行保存在一个目录中。运行级文件位于顶层，每个 sample 在 `samples/` 下有独立目录：

```text
runs/quickstart/
├── info.json            配置、进度和总用量
├── lock.json            --resume 比对的配置
├── sft.jsonl            成功且未压缩的 sample 的 SFT 记录
├── sft_index.jsonl      每条训练记录对应的任务、模型与得分
└── samples/<model>/<index>_<task>/
    ├── trace.jsonl      Harness 原生 session
    ├── trace_ACTF.json  统一轨迹：reasoning、工具调用、结果、token、耗时
    ├── trace_SFT.json   本 sample 的 SFT 记录
    ├── info.json        状态、尝试记录、用量、版本和输入摘要
    └── results/         写入 task 输出目录的文件
```

训练使用 `sft.jsonl`，分析使用 `trace_ACTF.json`。`trace.jsonl` 保留 Harness 原生事件，用于调试和重新转换，未针对训练用途清洗。

下图展示各文件的生成路径。虚线路径需通过箭头上标注的参数开启。

<p align="center">
  <a href="assets/diagrams/pipeline-zh-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/pipeline-zh-dark.svg">
    <img src="assets/diagrams/pipeline-zh-light.svg" alt="轨迹数据流：采集或导入的 Harness session 复制为 trace.jsonl 并转换为 trace_ACTF.json，再生成 trace_SFT.json 和 sft.jsonl；roller export 把 session 脱敏后导出为 Hugging Face 数据集，并把统一轨迹转换为 ATIF；--capture-calls 开启压缩分段导出，--wire-trace full 将请求体保存到 wire_trace.jsonl" width="100%">
  </picture></a>
</p>

以下三个文件仅在特定条件下生成：

- `sft_segments/`：Task Agent 压缩上下文时生成。此时该 rollout 不写入 `sft.jsonl`，每段通过校验的上下文窗口单独导出为一条记录，`target_start_index` 标识首条参与训练的消息。sample 的 `info.json` 在 `trajectory.sft_segments` 中列出这些窗口，每个窗口带有开启它的 `boundary_source`。因采集到的 prompt 不再延续上一窗口而开启的窗口（`observed_context_change`）还带有 `window_break`：`reason` 为 `tools_changed`、`message_differs`、`assistant_beyond_prefix` 或 `after_summary_request`；为 `message_differs` 时，`message_index` 和 `role` 指出第一条不一致的重放消息，`difference` 说明不一致之处（`image`、`text`、`tool_calls`、`reasoning`、`missing` 或 `other`）。Harness 以不同方式重放先前的图片时，显示为 `difference: image`。
- `wire_trace.jsonl`：启用 `--wire-trace full` 时生成，包含 Roller 代理转发给模型 API 的全部请求体。每张图片在 sample 的 `blobs/` 目录中只存一份，这里的请求体和 `--capture-calls` 采集的 Calls 都引用它；Roller 读取时还原为原来的 data URI。
- `conversation.json`：User Simulator task 生成，包含双方可见的对话内容。

`--training-files-only` 在 sample 结束并完成判分后只保留训练需要的文件：`trace_SFT.json` 或 `sft_segments/`、`token_ids.jsonl`、`info.json` 和 `score.json`，SFT 记录中的每张图片在整个 run 里只存一份，放在 run 目录的 `blobs/` 中。`--wire-trace full` 和 `--capture-calls` 保留的文件也会在上下文窗口从 Calls 切分完成后删除。run 目录不再写 `sft.jsonl`；`roller export --format sft`、`--format xtuner` 和 `--format tokens` 的输出与不加该选项采集的 run 相同。这样的 run 不能再用 Viewer 打开，不能导出为 Hugging Face 数据集或 ATIF，也不能重新生成 SFT。执行失败或判分失败的 sample 保留全部文件，供 `--resume` 使用。

`--keep-thinking` 默认启用，保存模型服务返回的可见 reasoning；`--thinking` 设置请求的推理档位。各文件的生成条件见[轨迹产出文件指南](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/)，训练记录的结构见 [SFT 数据格式](https://valen-team.github.io/zh-Hans/roller/traces/sft-format/)。

<a id="architecture"></a>

## 架构

Roller 以单个宿主机进程运行。Collector 并行调度 rollout，并为每个 rollout 启动一个 Docker 容器或远程沙箱。在其中，Harness 运行时在包含声明输入和 Context 的工作区中执行 Agent 循环。根据 Harness 类型和 `--wire-trace` 设置，模型请求或经由 Roller 的请求代理记录后转发，或直接发送至模型 API。最后一轮结束后，Roller 回收原生 session 和输出目录，由轨迹转换器将 sample 写入运行目录。`roller import` 把本机会话交给同一套转换器，不启动容器。

<p align="center">
  <a href="assets/diagrams/architecture-zh-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/architecture-zh-dark.svg">
    <img src="assets/diagrams/architecture-zh-light.svg" alt="Roller 架构：宿主机进程加载 task 并生成快照，Collector 为每个 rollout 启动一个 Docker 容器或远程沙箱（E2B、Alibaba ROCK 或插件 provider），模型调用经过请求代理，轨迹转换器将 sample 写入运行目录；roller import 把本机会话交给同一套转换器，Viewer、训练、Bench 报告和数据集导出读取运行目录" width="100%">
  </picture></a>
</p>
<p align="center"><sub>蓝色箭头表示模型调用；虚线表示可选组件和条件路径。</sub></p>

每个 rollout 的生命周期如下。Collector 首先检查是否已存在有效的 sample；若不存在，则启动容器，由 Harness 执行各轮对话。使用 User Simulator 时，Task Agent 的每次回复交由 Simulator 处理，Simulator 返回下一条用户消息或结束对话。bench 运行时，评分程序在回收之前执行。随后 Roller 将原生 session 转换为统一结构的轨迹，Collector 对失败的尝试进行重试（最多 `--retries` 次），或完成 sample 收尾。

<p align="center">
  <a href="assets/diagrams/lifecycle-zh-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/lifecycle-zh-dark.svg">
    <img src="assets/diagrams/lifecycle-zh-light.svg" alt="单个 rollout 的生命周期：Resume 检查、启动容器或沙箱、包含模型调用和可选 User Simulator 的多轮对话、可选的 bench 评分、回收、轨迹转换，以及重试或收尾" width="100%">
  </picture></a>
</p>

容器启动前，Roller 为全部输入生成快照并计算摘要，`lock.json` 记录决定 sample 内容的配置，因此 Resume 之后得到的 sample 与首次运行一致。

<a id="documentation"></a>

## 文档

建议首先阅读[快速上手](https://valen-team.github.io/zh-Hans/roller/start/getting-started/)，编写 task 时参考 [Task 格式参考](https://valen-team.github.io/zh-Hans/roller/tasks/task-format/)。完整手册见 [valen-team.github.io/zh-Hans/roller](https://valen-team.github.io/zh-Hans/roller/)。

| 指南 | 内容 |
| --- | --- |
| [Roller 简介](https://valen-team.github.io/zh-Hans/roller/start/introduction/) | 核心概念：task、Harness、rollout、run 和 trace |
| [快速上手](https://valen-team.github.io/zh-Hans/roller/start/getting-started/) | 安装、dry-run、首次采集和结果验证 |
| [CLI 参数参考](https://valen-team.github.io/zh-Hans/roller/start/cli-reference/) | 全部参数及其默认值和适用的 Harness |
| [Docker 构建与镜像源](https://valen-team.github.io/zh-Hans/roller/start/docker-builds/) | 构建 Docker 镜像时使用的 apt、npm、Python 软件源与代理 |
| [Task 格式参考](https://valen-team.github.io/zh-Hans/roller/tasks/task-format/) | prompt、多轮消息、输入文件、Context 和输出目录 |
| [文件、Task Bundle 与结果存储](https://valen-team.github.io/zh-Hans/roller/tasks/task-bundle-and-storage/) | 输入快照、运行目录结构、重试和 Resume |
| [User Simulator](https://valen-team.github.io/zh-Hans/roller/tasks/user-simulator/) | 由另一个模型驱动的动态对话 |
| [轨迹产出文件指南](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/) | 各产出文件及其生成条件；原生轨迹、统一轨迹、SFT 与 wire trace 的对比 |
| [SFT 数据格式](https://valen-team.github.io/zh-Hans/roller/traces/sft-format/) | 记录结构、图片和压缩分段 |
| [Viewer](https://valen-team.github.io/zh-Hans/roller/traces/viewer/) | 启动、端口和远程访问 |
| [会话导入](https://valen-team.github.io/zh-Hans/roller/traces/import/) | 导入本机 Claude Code、Codex、OpenCode 和 Pi 会话，以及上传前的脱敏 |
| [Token id 与 logprob](https://valen-team.github.io/zh-Hans/roller/traces/token-ids/) | 采集每次模型调用的 token id 和 logprob，并导出成序列 |
| [Bench 接入与评分](https://valen-team.github.io/zh-Hans/roller/benches/bench-format/) | bench 运行、评分和新 bench 的接入 |
| [Examples](examples/README.md) | 各 Harness 的可运行命令 |
| [Coverage 功能测试](examples/coverage/README.md) | 覆盖 7 种容器内交互式 Harness 的 1624 个功能测试任务 |

<a id="security"></a>

## 安全与隐私

- 容器启动前，Roller 检查输入和 Context：包含符号链接或特殊文件、路径超出声明范围或超过大小限制的文件将被拒绝；所有文件均记录内容摘要。
- API Key 仅从宿主机环境或外部配置读取，不写入运行元数据。
- 仅回收 task `output_dir` 中的普通文件和目录。
- `wire_trace.jsonl` 和 `blobs/` 保存完整请求，包括 prompt、reasoning、工具结果和图片，应作为敏感数据处理。
- Viewer 默认仅监听 `127.0.0.1`，远程访问应通过 SSH 端口转发。

完整规则见[安全与隐私边界](https://valen-team.github.io/zh-Hans/roller/tasks/task-bundle-and-storage/#8-安全与隐私边界)。

<a id="contributing"></a>

## 参与贡献

- **路线图**：[#201](https://github.com/Valen-Team/Roller/issues/201) 列出下一个版本要做的事。
- **入门 issue**：带 [`good first issue`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) 和 [`help wanted`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) 标签，每个都写明了目标和该看哪些代码。
- **提问与交流**：较长的问题发在 [Discussions](https://github.com/Valen-Team/Roller/discussions) 的 [Q&A](https://github.com/Valen-Team/Roller/discussions/categories/q-a)，设计想法发在 [Ideas](https://github.com/Valen-Team/Roller/discussions/categories/ideas)；实时交流请加入 [Discord](https://discord.gg/TcVX8ks7bw)。

缺陷和功能需求请通过 [Issues](https://github.com/Valen-Team/Roller/issues) 提交，便于日后检索。新的 Harness、bench 及文档改进可通过 [Pull Requests](https://github.com/Valen-Team/Roller/pulls) 提交。如何认领 issue、维护者多久回复，见 [CONTRIBUTING.md 的入门说明](CONTRIBUTING.md#getting-started-as-a-contributor)。代码结构如下：

| 模块 | 位置 |
| --- | --- |
| 命令行与参数声明 | `src/roller/cli/`、`src/roller/option_specs.py` |
| 执行后端 | `src/roller/docker_runtime.py`、`src/roller/execution.py`、`src/roller/sandbox*.py` |
| Harness 适配器 | `src/roller/harnesses/`，轨迹转换位于 `src/roller/actf/` |
| Bench 适配器 | `src/roller/benches/` |
| SFT 与 XTuner 导出 | `src/roller/sft.py`、`src/roller/compaction_sft.py`、`src/roller/xtuner_dataset.py` |
| ATIF 与 Hugging Face 导出 | `src/roller/atif.py`、`src/roller/hf_dataset.py`、`src/roller/hf_redaction.py` |
| Viewer | `src/roller/viewer/` |

提交 Pull Request 前请运行检查：

```bash
python -m pip install -e ".[test]" ruff
python -m pytest
ruff check
ruff format --check
```

测试、文档和运行锁的约定见 [CONTRIBUTING.md](CONTRIBUTING.md)，各版本的变更见 [CHANGELOG.md](CHANGELOG.md)。安全漏洞请按 [SECURITY.md](SECURITY.md) 的方式报告。参与本项目须遵守[行为准则](CODE_OF_CONDUCT.md)。

### 贡献者

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/Liuziyu77"><img src="https://github.com/Liuziyu77.png?size=128" width="64" height="64" alt="Liuziyu77"><br><sub><b>Liuziyu77</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/yph22"><img src="https://github.com/yph22.png?size=128" width="64" height="64" alt="yph22"><br><sub><b>yph22</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/SYuan03"><img src="https://github.com/SYuan03.png?size=128" width="64" height="64" alt="SYuan03"><br><sub><b>SYuan03</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/Dodojordi"><img src="https://github.com/Dodojordi.png?size=128" width="64" height="64" alt="Dodojordi"><br><sub><b>Dodojordi</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/Nina-Hyn"><img src="https://github.com/Nina-Hyn.png?size=128" width="64" height="64" alt="Nina-Hyn"><br><sub><b>Nina-Hyn</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/Credica"><img src="https://github.com/Credica.png?size=128" width="64" height="64" alt="Credica"><br><sub><b>Credica</b></sub></a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/Orion-DH"><img src="https://github.com/Orion-DH.png?size=128" width="64" height="64" alt="Orion-DH"><br><sub><b>Orion-DH</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/MqLeet"><img src="https://github.com/MqLeet.png?size=128" width="64" height="64" alt="MqLeet"><br><sub><b>MqLeet</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/llreda"><img src="https://github.com/llreda.png?size=128" width="64" height="64" alt="llreda"><br><sub><b>llreda</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/yuhangzang"><img src="https://github.com/yuhangzang.png?size=128" width="64" height="64" alt="yuhangzang"><br><sub><b>yuhangzang</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/arpitgoswami"><img src="https://github.com/arpitgoswami.png?size=128" width="64" height="64" alt="arpitgoswami"><br><sub><b>arpitgoswami</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/s1reyash"><img src="https://github.com/s1reyash.png?size=128" width="64" height="64" alt="s1reyash"><br><sub><b>s1reyash</b></sub></a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/Aadithya-kl"><img src="https://github.com/Aadithya-kl.png?size=128" width="64" height="64" alt="Aadithya-kl"><br><sub><b>Aadithya-kl</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/orshih6"><img src="https://github.com/orshih6.png?size=128" width="64" height="64" alt="orshih6"><br><sub><b>orshih6</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/WEIXILIN0307"><img src="https://github.com/WEIXILIN0307.png?size=128" width="64" height="64" alt="WEIXILIN0307"><br><sub><b>WEIXILIN0307</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/0xjoma"><img src="https://github.com/0xjoma.png?size=128" width="64" height="64" alt="0xjoma"><br><sub><b>0xjoma</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/63896559"><img src="https://github.com/63896559.png?size=128" width="64" height="64" alt="63896559"><br><sub><b>63896559</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/hskl18"><img src="https://github.com/hskl18.png?size=128" width="64" height="64" alt="hskl18"><br><sub><b>hskl18</b></sub></a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/ChrisEvans2"><img src="https://github.com/ChrisEvans2.png?size=128" width="64" height="64" alt="ChrisEvans2"><br><sub><b>ChrisEvans2</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/ZiyanZhuang"><img src="https://github.com/ZiyanZhuang.png?size=128" width="64" height="64" alt="ZiyanZhuang"><br><sub><b>ZiyanZhuang</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/hdygxsj"><img src="https://github.com/hdygxsj.png?size=128" width="64" height="64" alt="hdygxsj"><br><sub><b>hdygxsj</b></sub></a>
    </td>
  </tr>
</table>

<a id="more-from-valen-team"></a>

## Valen Team 的更多项目

Roller 是 [Valen Team · 万澜](https://github.com/Valen-Team)的开源项目之一。组织关注快速决策模型、递归自我改进（RSI）与 Agent 智能体。

- [Valen-Decision](https://github.com/Valen-Team/Valen/blob/main/README_zh.md)（[arXiv:2612.19976](https://arxiv.org/abs/2612.19976) · [HF Paper](https://huggingface.co/papers/2612.19976) · [文档](https://valen-team.github.io/zh-Hans/docs/)）是多模态 System One 决策模型：输入文本、图像和视频，输出结构化决策概率。覆盖 0.8B 到 27B 五个尺寸，支持 bbox 问题，并提供[在线体验和免费 API](https://valen-team.github.io/zh-Hans/)。
- [Open Skydive](https://github.com/Valen-Team/open-skydive/blob/main/README.zh-CN.md)（[文档](https://valen-team.github.io/zh-Hans/open-skydive/)）是支持本地语音识别、OCR 与视觉引导的可打断桌面 Agent，可用语音或文字指挥桌面操作，点击前核对位置，移动鼠标随时接管。

<a id="license-and-acknowledgements"></a>

## 许可与致谢

Roller 基于 [Apache License 2.0](LICENSE) 发布。

Roller 调用以下第三方 Agent 运行时和 Benchmark：OpenClaw、Codex、Claude Code、Hermes Agent、OpenCode、DeepSeek Harness、Pi Agent、Stirrup、WildClawBench、SkillsBench、PinchBench、QwenClawBench、SWE-Bench Pro、VIALS 和 ZeroBench。上述项目的镜像、代码和数据遵循其各自的许可证。感谢这些项目的作者。

<a id="citation"></a>

## 引用

如果你在工作中使用 Roller，请引用我们的技术报告（[arXiv:2611.40591](https://arxiv.org/abs/2611.40591) · [HF Daily Paper](https://huggingface.co/papers/2611.40591)）：

```bibtex
@article{valen2026roller,
  title   = {Roller: Agent Trajectory Collection Across Models and Harnesses},
  author  = {{Valen Team}},
  journal = {arXiv preprint arXiv:2611.40591},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.40591}
}
```
