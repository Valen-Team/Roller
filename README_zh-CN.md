<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roller-logo-dark.png">
    <img src="assets/roller-logo.png" alt="Roller" width="104">
  </picture>
</p>

<h1 align="center">Roller</h1>

<p align="center"><strong>采集、评测并发布 Agent 轨迹。</strong></p>

<p align="center">
  面向 Agent 的统一轨迹采集、评测与训练数据引擎。在 10 大基准测试中并行调度 8 种主流 Agent 运行时，或直接导入本机 Claude Code、Codex、OpenCode 与 Pi 会话——统一沉淀为可回放、可打分、可直接导出 SFT、XTuner、ATIF 与 Hugging Face 数据集的标准轨迹。
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40591"><img src="https://img.shields.io/badge/arXiv-2611.40591-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=4B5563" alt="arXiv:2611.40591"></a>
  <a href="https://huggingface.co/papers/2611.40591"><img src="https://img.shields.io/badge/HF_Daily_Paper-2611.40591-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=4B5563" alt="Hugging Face Daily Paper: 2611.40591"></a>
  <a href="#harnesses"><img src="https://img.shields.io/badge/Harnesses-8-00866F?style=flat&amp;labelColor=4B5563" alt="8 种 Harness"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Benchmarks-10-00866F?style=flat&amp;labelColor=4B5563" alt="10 个 Benchmark 适配器"></a>
  <a href="https://pypi.org/project/roller-agent/"><img src="https://img.shields.io/pypi/v/roller-agent?style=flat&amp;labelColor=4B5563&amp;color=00866F" alt="PyPI 版本"></a>
  <a href="https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories"><img src="https://img.shields.io/badge/Dataset-WildClawBench-00866F?style=flat&amp;logo=huggingface&amp;labelColor=4B5563" alt="Roller-WildClawBench-Trajectories"></a>
  <a href="https://github.com/Valen-Team/Roller/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Valen-Team/Roller/tests.yml?branch=main&amp;style=flat&amp;labelColor=4B5563&amp;label=tests" alt="测试状态"></a>
  <a href="https://discord.gg/TcVX8ks7bw"><img src="https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5%E4%BA%A4%E6%B5%81-00866F?style=flat&amp;logo=discord&amp;logoColor=white&amp;labelColor=4B5563" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="https://arxiv.org/abs/2611.40591">技术报告</a> ·
  <a href="https://valen-team.github.io/zh-Hans/roller/">完整文档</a> ·
  <a href="https://valen-team.github.io/zh-Hans/roller/start/cli-reference/">CLI 参考</a> ·
  <a href="https://valen-team.github.io/zh-Hans/roller/cookbook/">Cookbook</a> ·
  <a href="examples/README.md">命令示例</a> ·
  <a href="https://github.com/Valen-Team">by Valen Team ↗</a>
</p>

<p align="center">
  <sub>
    <a href="#what-roller-does">核心工作流</a> ·
    <a href="#quick-start">快速开始</a> ·
    <a href="#harnesses">8 种 Harness</a> ·
    <a href="#benchmarks">10 大 Benchmark</a> ·
    <a href="#outputs">架构与产物</a> ·
    <a href="#news">最新动态</a> ·
    <a href="#more-from-valen-team">Valen 生态</a> ·
    <a href="#citation">引用</a>
  </sub>
</p>

<p align="center">
  <img src="assets/diagrams/hero-zh.gif" alt="Roller 完整流程：多模型并行采集评测、在内置 Viewer 中逐步检查轨迹、按分筛选导出 SFT 与 Hugging Face 数据集。" width="100%">
  <br>
  <sub>采集评测、内置只读 <code>roller view</code> 检查、一键导出 SFT / Hugging Face 数据集 · <a href="assets/demo/viewer-trajectory.gif">单条轨迹逐步回放</a> · <a href="assets/demo/viewer-models.gif">多模型并排对比</a></sub>
</p>

---

<a id="what-roller-does"></a>
<a id="introduction"></a>
<a id="highlights"></a>

## 三条核心工作流，一套统一轨迹标准

```bash
uv tool install roller-agent    # 或：python -m pip install roller-agent
```

<a id="import"></a>

### 1. 零门槛导入本机会话（无需 Docker 与模型服务）

电脑里已有 **Claude Code**、**Codex**、**OpenCode** 或 **Pi** 的历史会话？直接导入为标准运行目录，在只读 Viewer 里逐帧回看每次工具调用与返回结果（[会话导入指南 →](https://valen-team.github.io/zh-Hans/roller/traces/import/)）。

```bash
roller import --dry-run                             # 按项目预览本机会话
roller import --output runs --run-name my-sessions
roller view runs/my-sessions
```

支持用 `--harness`、`--project`、`--since` 过滤，重复运行仅增量导入新增或变更会话。若原会话旁附带捕获的 `roller.call/v1` 日志，Roller 还会逐次校验并导出可用的 SFT 分段记录。

### 2. 一条命令跑通跨模型、跨 Harness 基准评测

`roller collect --bench` 自动转换上游题目，在一次性 Docker 容器或远程沙箱中并行执行，运行官方评分器，并汇总生成 `bench-report.json`（评分器故障与模型零分严格区分）。

```bash
roller collect --bench wildclawbench --bench-root ~/WildClawBench \
  --model <provider>/<model> --model-config <models.json> \
  --harness openclaw --openclaw-image ghcr.io/valen-team/roller-wildclaw-base:1.3-clean.1 \
  --parallel 4 --output runs --run-name wildclaw
```

重复指定 `--model` 即可同题横评多个模型；评测完成后用 `roller bench report runs/wildclaw --format markdown` 一键输出适合贴进 PR 或报告的 Markdown / CSV 对比表。

### 3. 按分筛选训练数据，或脱敏发布公开数据集

每次成功 rollout 均转为标准 OpenAI `messages` + `tools` 训练记录，完整保留可见 reasoning 与多模态 `image_url` 块；当 Agent 触发上下文压缩时，自动将每段通过校验的上下文窗口切分至 `sft_segments/`；配合 `--capture-calls --token-ids` 还可精确采集每次调用的 token ID 与 logprob。

```bash
# 按得分筛选导出 SFT 与 XTuner 训练数据
roller export runs/wildclaw --format sft --min-score 0.5 --output training
roller export runs/wildclaw --format xtuner --min-score 0.5 --output training-xtuner

# 脱敏导出 Hugging Face 数据集与 Harbor ATIF 格式
roller export runs/my-sessions --format hf --output my-sessions-hf
roller export runs/my-sessions
```

`--format hf` 会自动替换模型端点、主机名、本机路径、用户名和凭据，并将未归类残留写入 `<output>.redaction-report.json`——上传前核对报告、按需补充 `--redact-rules FILE` 并做一次密钥扫描即可。欢迎浏览我们公开的 1,680 条轨迹集：[Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories)（[采集 Cookbook →](https://valen-team.github.io/zh-Hans/roller/cookbook/wildclawbench-open-models/)）。

---

<a id="quick-start"></a>

## 快速开始：完成首次采集

环境要求：Python 3.10+、Git 与运行中的 Docker（macOS Docker Desktop 请在 **Settings → Resources → Network** 开启 **Enable host networking**）。

```bash
uv tool install roller-agent
docker pull ghcr.io/openclaw/openclaw:2026.11.10
mkdir roller-quickstart && cd roller-quickstart
roller init

# 编辑 examples/env/api.env（设置 MY_PROXY_BASE_URL / MY_PROXY_API_KEY）及 models.json 中的模型 ID
cp examples/env/api.env.example examples/env/api.env
set -a; source examples/env/api.env; set +a

# 采集轨迹并在浏览器中查看
roller collect --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 4 --retries 1 --timeout 600 \
  --output runs --run-name quickstart

roller view runs/quickstart
```

<details>
<summary>展开查看：断点续跑、Shell 补全与自定义 Task 格式</summary>

<a id="tasks"></a>

- **预演与断点续跑**：加 `--dry-run` 先校验任务与计划；加 `--resume`（或 `--resume-unscored` 重跑评分失败样本）基于 `lock.json` 安全续跑；用 `roller clean RUN_DIR --dry-run` 清理异常退出残留的容器。
- **Shell 补全**：
  ```bash
  eval "$(roller completion bash)"                                        # bash
  autoload -Uz compinit && compinit && eval "$(roller completion zsh)"    # zsh
  roller completion fish | source                                         # fish
  ```
- **最小自定义 Task**（支持 `.jsonl`、JSON 数组或 `{"tasks": [...]}`，详见 [Task 格式参考](https://valen-team.github.io/zh-Hans/roller/tasks/task-format/)）：
  ```json
  {"schema_version":"roller.task/v1","id":"hello","prompt":"计算 2+3，只回复数字。"}
  ```

</details>

[完整快速上手指南 →](https://valen-team.github.io/zh-Hans/roller/start/getting-started/)

---

<a id="harnesses"></a>

## 支持的 8 种 Harness

通过 `--harness` 全局指定，或在单个 task 中用 `harness` 字段覆盖。全部 8 种运行时共享同一套任务格式与输出目录结构。

| Harness | 模型 API 与特点 | 远程沙箱 | Token IDs / User Sim | `roller import` | 镜像 |
| --- | --- | --- | --- | --- | --- |
| [**OpenClaw**](https://valen-team.github.io/zh-Hans/roller/harnesses/openclaw-configuration/) *（默认）* | OpenAI Responses / Chat · 多模态 | — | 均支持 | — | `ghcr.io/openclaw/openclaw:2026.11.10` |
| [**Codex**](https://valen-team.github.io/zh-Hans/roller/harnesses/codex-configuration/) | OpenAI Responses · Codex CLI | 单智能体任务 | 均支持 *（token 需转换参数）* | `~/.codex` | `ghcr.io/valen-team/roller-codex:0.172.0` |
| [**Claude Code**](https://valen-team.github.io/zh-Hans/roller/harnesses/claude-code-configuration/) | Anthropic `/v1/messages` · 原生 thinking | 支持 | 均支持 *（token 需转换参数）* | `~/.claude` | 本地构建（`docker/claude-code`） |
| [**Hermes**](https://valen-team.github.io/zh-Hans/roller/harnesses/hermes-configuration/) | OpenAI Chat · 终端与文件工具 | — | 均支持 | — | `ghcr.io/valen-team/roller-hermes:8fc037444731` |
| [**OpenCode**](https://valen-team.github.io/zh-Hans/roller/harnesses/opencode-configuration/) | OpenAI Chat · OpenCode CLI | 单智能体任务 | 均支持 | `~/.local/share/opencode` | `ghcr.io/valen-team/roller-opencode:1.19.6` |
| [**DeepSeek Harness**](https://valen-team.github.io/zh-Hans/roller/harnesses/deepseek-configuration/) | DeepSeek Messages · 持久化 Bash | WildClawBench（`e2b`） | 均支持 | — | `ghcr.io/valen-team/roller-deepseek:0.2.2rc2` |
| [**Pi Agent**](https://valen-team.github.io/zh-Hans/roller/harnesses/pi-configuration/) | OpenAI Chat · 7 个文件与终端工具 | — | 均支持 | `~/.pi/agent/sessions` | `ghcr.io/valen-team/roller-pi:1.6.1` |
| [**Stirrup**](https://valen-team.github.io/zh-Hans/roller/harnesses/stirrup-configuration/) | OpenAI Chat · `code_exec` + `view_image` | 支持 | Token IDs | — | `python:3.13-slim` |

<details>
<summary>展开查看：远程沙箱（E2B、Alibaba ROCK、自定义插件）与 Stirrup 说明</summary>

- **远程沙箱**：本机无 Docker 时，传入 `--sandbox-provider NAME --sandbox-template NAME` 即可调度远端沙箱。支持 E2B（`pip install 'roller-agent[e2b]'`）、可选 [Alibaba ROCK](providers/rock/README.md)（`pip install -e ./providers/rock`）及注册于 `roller.sandbox_providers` 的自定义插件。详见 [Codex / OpenCode 远程沙箱上手](examples/cookbook/remote-sandbox-codex-opencode/README.md)。
- **Stirrup**：需要 Python 3.12+ 与 `pip install 'roller-agent[stirrup]'`（与 `pdf` extra 互斥）；Agent 运行在 Roller 宿主机进程内，容器或沙箱负责执行其代码。
- **多 Harness 混跑**：OpenClaw 读取 `--model-config`，其余七种使用 `--api-base` / `--api-key-env`（混跑时可使用如 `--hermes-api-base` 等带前缀参数）。

</details>

---

<a id="benchmarks"></a>

## 已适配的 10 大 Benchmark

支持 `roller collect --bench` 一键启动，也支持 YAML 配置文件（`roller bench run --config ...`，见 [Benchmark 运行配置](https://valen-team.github.io/zh-Hans/roller/benches/benchmark-standard/)）。运行后可用 `roller bench report RUN_DIR --format markdown|csv` 导出汇总表。

| Benchmark | 默认 Harness | 题目范围与评分方式 |
| --- | --- | --- |
| [**WildClawBench**](https://valen-team.github.io/zh-Hans/roller/benches/wildclawbench/) | `openclaw` | 6 类共 60 道真实场景任务 |
| [**SkillsBench**](https://valen-team.github.io/zh-Hans/roller/benches/skillsbench/) | `opencode` | 每题独立构建环境，分 with-skill / no-skill 由官方 verifier 评分 |
| [**PinchBench**](https://valen-team.github.io/zh-Hans/roller/benches/pinchbench/) | `openclaw` | 自动评分、LLM judge、混合评分与多 session 任务 |
| [**QwenClawBench**](https://valen-team.github.io/zh-Hans/roller/benches/qwenclawbench/) | `openclaw` | 8 个领域共 100 道任务，支持单题多次采样 |
| [**ClawBench**](examples/benchmarks/clawbench.yaml) | `openclaw` | v2 的 129 个浏览器任务，支持请求拦截和宽松、严格两种评审 |
| [**ClawProBench**](examples/benchmarks/clawprobench.yaml) | `openclaw` | 26 个核心场景，支持工作区检查和 OpenClaw 原生工具 |
| [**Claw-Eval**](examples/benchmarks/claw-eval.yaml) | `openclaw` | 300 个任务，涵盖模拟服务、多模态文件与用户多轮对话 |
| [**SWE-Bench Pro**](https://valen-team.github.io/zh-Hans/roller/benches/swebench-pro/) | `openclaw` | 11 个仓库共 731 道软件工程任务，官方实例镜像内隐藏测试评分 |
| [**VIALS**](https://valen-team.github.io/zh-Hans/roller/benches/vials/)（[Cookbook](examples/cookbook/vials-stirrup)） | `stirrup` | 161 道科学图像代码执行题，报告 pass^3 / avg@3 / pass@3 |
| [**ZeroBench**](https://valen-team.github.io/zh-Hans/roller/benches/zerobench/)（[Cookbook](examples/cookbook/zerobench-claude-code)） | `claude-code` | 100 道主问题或 334 道子问题，官方 `{final answer}` 严格规则评分 |

---

<a id="outputs"></a>
<a id="architecture"></a>

## 架构与运行产物

Roller 以单个宿主机进程运行：启动前对输入快照并计算摘要，并行调度容器或远程沙箱，按需经由本地代理记录完整请求，最后通过统一转换器落盘为标准运行目录：

```text
runs/quickstart/
├── info.json            配置、进度与总 token 用量
├── lock.json            --resume 校验锁文件，确保续跑一致性
├── sft.jsonl            成功且未压缩样本的 SFT 训练记录
├── sft_index.jsonl      每条训练记录对应的 task、模型与得分
└── samples/<model>/<index>_<task>/
    ├── trace.jsonl      Harness 原生会话日志
    ├── trace_ACTF.json  统一轨迹（reasoning、工具调用、结果与耗时）
    ├── trace_SFT.json   单样本 SFT 记录（触发压缩时输出至 sft_segments/）
    ├── info.json        状态、重试记录、用量、版本与输入摘要
    └── results/         回收的 task 输出文件
```

<p align="center">
  <img src="assets/diagrams/architecture-apple-zh.png" alt="Roller 架构：宿主机进程、隔离沙箱、请求代理、统一轨迹转换器、Viewer 与多格式导出。" width="100%">
</p>

<details>
<summary>展开查看：轨迹数据流、Rollout 生命周期、安全边界与完整文档索引</summary>

<p align="center">
  <a href="assets/diagrams/pipeline-zh-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/pipeline-zh-dark.svg">
    <img src="assets/diagrams/pipeline-zh-light.svg" alt="轨迹数据流：原生会话到 ACTF、SFT、ATIF 与脱敏 Hugging Face 数据集。" width="100%">
  </picture></a>
</p>

<p align="center">
  <a href="assets/diagrams/lifecycle-zh-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/lifecycle-zh-dark.svg">
    <img src="assets/diagrams/lifecycle-zh-light.svg" alt="单个 rollout 生命周期。" width="100%">
  </picture></a>
</p>

<a id="security"></a>

#### 安全与隐私要点
- 容器启动前校验全部输入与 Context，拒绝符号链接、特殊文件、路径越界与超大文件，并记录内容摘要。
- API Key 仅从宿主机环境变量或外部配置读取，绝不写入运行元数据。
- `--training-files-only` 仅留存训练必需文件并对 `blobs/` 去重；`wire_trace.jsonl` 与 `blobs/` 含完整请求内容，请保持私有。
- `roller view` 默认仅监听 `127.0.0.1`（远程查看请使用 SSH 端口转发）。

<a id="documentation"></a>

#### 完整文档索引（[valen-team.github.io/zh-Hans/roller](https://valen-team.github.io/zh-Hans/roller/)）
[Roller 简介](https://valen-team.github.io/zh-Hans/roller/start/introduction/) · [快速上手](https://valen-team.github.io/zh-Hans/roller/start/getting-started/) · [CLI 参数参考](https://valen-team.github.io/zh-Hans/roller/start/cli-reference/) · [Docker 构建与镜像源](https://valen-team.github.io/zh-Hans/roller/start/docker-builds/) · [Task 格式参考](https://valen-team.github.io/zh-Hans/roller/tasks/task-format/) · [存储与 Resume](https://valen-team.github.io/zh-Hans/roller/tasks/task-bundle-and-storage/) · [User Simulator](https://valen-team.github.io/zh-Hans/roller/tasks/user-simulator/) · [轨迹产出指南](https://valen-team.github.io/zh-Hans/roller/traces/trajectory-outputs/) · [SFT 数据格式](https://valen-team.github.io/zh-Hans/roller/traces/sft-format/) · [Viewer](https://valen-team.github.io/zh-Hans/roller/traces/viewer/) · [会话导入](https://valen-team.github.io/zh-Hans/roller/traces/import/) · [Token ID 与 logprob](https://valen-team.github.io/zh-Hans/roller/traces/token-ids/) · [Bench 接入与评分](https://valen-team.github.io/zh-Hans/roller/benches/bench-format/) · [1,624 项覆盖测试](examples/coverage/README.md)

</details>

---

<a id="news"></a>

## 最新动态

- **2026-12-24** — **Roller 0.8.1**：新增可选 [Alibaba ROCK](providers/rock/README.md) 远程沙箱 provider、`roller completion bash|zsh|fish`、`roller doctor --json`、Markdown/CSV 评测报告，以及 [QwenClawBench](examples/cookbook/qwenclawbench-openclaw/README.md)、[Pi 导入](examples/cookbook/pi-local-import/README.md)与 [vLLM token IDs](examples/cookbook/token-ids-vllm/README.md) 示例。
- **2026-11-30** — 发布 [Roller 技术报告](https://arxiv.org/abs/2611.40591)（[PDF](https://arxiv.org/pdf/2611.40591) · [HF Daily Paper](https://huggingface.co/papers/2611.40591)）与 **Roller 0.8.0**（OpenCode / Pi 会话导入、Codex / OpenCode 远程沙箱、`roller doctor` 与压缩窗口诊断）。
- **2026-11-27** — **Roller 0.7.0**：新增 Stirrup Harness、Claude Code 远程沙箱、VIALS / ZeroBench 适配、OpenAI 多模态 SFT 与 `xtuner` 导出，以及 `--training-files-only`。
- **2026-11-20** — **Roller 0.6.0**：全量 Harness 支持 token-in/token-out 采集（`--token-ids` + `--capture-calls`）及 Claude Code / Codex 代理协议转换。

<details>
<summary>更早动态</summary>

- **2026-11-19** — Roller 0.5.0：PyPI 发布 `roller import`、DeepSeek E2B 沙箱、`roller clean` 与 `--min-score` 过滤。
- **2026-11-16** — 支持 Hugging Face 与 ATIF 导出，发布 [Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories)。
- **2026-11-15** — 正式发布 [`roller-agent`](https://pypi.org/project/roller-agent/) 至 PyPI 并支持 `roller init`。

全部版本变更见 [CHANGELOG.md](CHANGELOG.md)。

</details>

---

<a id="more-from-valen-team"></a>

## 来自 Valen Team 开源生态

[Valen Team · 万澜](https://github.com/Valen-Team) 致力于构建面向快速决策与自进化智能体的开源技术栈，覆盖**决策模型**、**轨迹与评测基建**以及**桌面级 AI 助手**。

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/Valen/blob/main/README_zh.md"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-valen.svg" width="280" alt="Valen-Decision"></a><br>
      <strong><a href="https://github.com/Valen-Team/Valen/blob/main/README_zh.md">Valen-Decision →</a></strong><br>
      单次前向直接输出校准概率与视觉定位框的多模态 System One 决策模型（0.8B–27B）。
    </td>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/valen-skydive/blob/main/README.zh-CN.md"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-skydive.svg" width="280" alt="Valen Skydive"></a><br>
      <strong><a href="https://github.com/Valen-Team/valen-skydive/blob/main/README.zh-CN.md">Valen Skydive →</a></strong><br>
      随时可接管的开源桌面 AI 助手，自带离线语音与视觉引导，并支持通过私有本地 MCP 桥接 Claude Code / Codex。
    </td>
  </tr>
</table>
</div>

<p align="center">
  <a href="https://github.com/Valen-Team"><img src="https://img.shields.io/badge/Follow-%40Valen--Team-00866F?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="在 GitHub 关注 @Valen-Team"></a>
  <br>
  <sub>在 GitHub 关注 <strong>Valen Team</strong>，第一时间获取新开源决策模型、Agent 评测基建与桌面助手发布动态。</sub>
</p>

---

<a id="contributing"></a>

## 参与贡献

**[快速反馈](https://github.com/Valen-Team/Roller/issues/new?template=feedback.yml)** 采集、评分或导出时卡在哪一步？中英文均可，几句话就够了。

**想参与开发？** [查看可认领任务](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22)，或[提出改动建议](https://github.com/Valen-Team/Roller/issues/new?template=feature_request.yml)。请按[贡献指南](CONTRIBUTING.md#issue-first)认领标有 `ready for PR` 的 Issue，等维护者分配给你后再提 PR。

[报告故障](https://github.com/Valen-Team/Roller/issues/new?template=bug_report.yml) · [路线图](https://github.com/Valen-Team/Roller/issues/201) · [讨论区](https://github.com/Valen-Team/Roller/discussions) · [Discord](https://discord.gg/TcVX8ks7bw) · [微信交流群](https://valen-team.github.io/zh-Hans/community/) · [行为准则](CODE_OF_CONDUCT.md) · [私下报告安全或隐私问题](SECURITY.md#简体中文)

<a id="贡献者"></a>
<a href="https://github.com/Valen-Team/Roller/tree/contributor-cards">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Valen-Team/Roller/contributor-cards/contributors-zh-dark.svg">
    <img src="https://raw.githubusercontent.com/Valen-Team/Roller/contributor-cards/contributors-zh-light.svg" width="1080" alt="Roller 贡献者">
  </picture>
</a>

<details>
<summary>贡献者主页</summary>

[查看最新贡献者名单](https://github.com/Valen-Team/Roller/tree/contributor-cards)

<!-- profiles:start -->

[@Liuziyu77](https://github.com/Liuziyu77) · [@yph22](https://github.com/yph22) · [@SYuan03](https://github.com/SYuan03) · [@Dodojordi](https://github.com/Dodojordi) · [@Nina-Hyn](https://github.com/Nina-Hyn) · [@Credica](https://github.com/Credica) · [@Orion2AI](https://github.com/Orion2AI) · [@MqLeet](https://github.com/MqLeet) · [@llreda](https://github.com/llreda) · [@yuhangzang](https://github.com/yuhangzang) · [@arpitgoswami](https://github.com/arpitgoswami) · [@s1reyash](https://github.com/s1reyash) · [@Aadithya-kl](https://github.com/Aadithya-kl) · [@orshih6](https://github.com/orshih6) · [@WEIXILIN0307](https://github.com/WEIXILIN0307) · [@0xjoma](https://github.com/0xjoma) · [@63896559](https://github.com/63896559) · [@hskl18](https://github.com/hskl18) · [@ChrisEvans2](https://github.com/ChrisEvans2) · [@ZiyanZhuang](https://github.com/ZiyanZhuang) · [@hdygxsj](https://github.com/hdygxsj) · [@wenkangwei](https://github.com/wenkangwei) · [@TuanDanhng](https://github.com/TuanDanhng) · [@DX39062](https://github.com/DX39062)

<!-- profiles:end -->

</details>

---

<a id="license-and-acknowledgements"></a>

## 许可与致谢

Roller 基于 [Apache License 2.0](LICENSE) 发布。Roller 调用的第三方 Agent 运行时与 Benchmark——OpenClaw、Codex、Claude Code、Hermes Agent、OpenCode、DeepSeek Harness、Pi Agent、Stirrup、WildClawBench、SkillsBench、PinchBench、QwenClawBench、ClawBench、ClawProBench、Claw-Eval、SWE-Bench Pro、VIALS 与 ZeroBench——其镜像、代码和数据均遵循各自许可证，谨向各项目作者致谢。

<a id="citation"></a>

## 引用

如果 Roller 对你的研究或工程有所帮助，请引用我们的技术报告（[arXiv:2611.40591](https://arxiv.org/abs/2611.40591) · [HF Daily Paper](https://huggingface.co/papers/2611.40591)）：

```bibtex
@article{valen2026roller,
  title   = {Roller: Agent Trajectory Collection Across Models and Harnesses},
  author  = {{Valen Team}},
  journal = {arXiv preprint arXiv:2611.40591},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.40591}
}
```
