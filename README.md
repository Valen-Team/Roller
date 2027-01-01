<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roller-logo-dark.png">
    <img src="assets/roller-logo.png" alt="Roller" width="104">
  </picture>
</p>

<h1 align="center">Roller</h1>

<p align="center"><strong>Collect, grade, and publish agent trajectories.</strong></p>

<p align="center">
  One unified pipeline from agent runs to graded benchmarks and training data. Run 8 agent harnesses across 10 benchmarks—or import local Claude Code, Codex, OpenCode, and Pi sessions—into one inspectable format ready for SFT, XTuner, ATIF, and Hugging Face.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40591"><img src="https://img.shields.io/badge/arXiv-2611.40591-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=4B5563" alt="arXiv:2611.40591"></a>
  <a href="https://huggingface.co/papers/2611.40591"><img src="https://img.shields.io/badge/HF_Daily_Paper-2611.40591-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=4B5563" alt="Hugging Face Daily Paper: 2611.40591"></a>
  <a href="#harnesses"><img src="https://img.shields.io/badge/Harnesses-8-00866F?style=flat&amp;labelColor=4B5563" alt="8 Harnesses"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Benchmarks-10-00866F?style=flat&amp;labelColor=4B5563" alt="10 Benchmarks"></a>
  <a href="https://pypi.org/project/roller-agent/"><img src="https://img.shields.io/pypi/v/roller-agent?style=flat&amp;labelColor=4B5563&amp;color=00866F" alt="PyPI version"></a>
  <a href="https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories"><img src="https://img.shields.io/badge/Dataset-WildClawBench-00866F?style=flat&amp;logo=huggingface&amp;labelColor=4B5563" alt="Roller-WildClawBench-Trajectories on Hugging Face"></a>
  <a href="https://github.com/Valen-Team/Roller/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Valen-Team/Roller/tests.yml?branch=main&amp;style=flat&amp;labelColor=4B5563&amp;label=tests" alt="Tests"></a>
  <a href="https://discord.gg/TcVX8ks7bw"><img src="https://img.shields.io/badge/Discord-Join-00866F?style=flat&amp;logo=discord&amp;logoColor=white&amp;labelColor=4B5563" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_zh-CN.md">简体中文</a> ·
  <a href="https://arxiv.org/abs/2611.40591">Technical Report</a> ·
  <a href="https://valen-team.github.io/roller/">Docs</a> ·
  <a href="https://valen-team.github.io/roller/start/cli-reference/">CLI</a> ·
  <a href="https://valen-team.github.io/roller/cookbook/">Cookbook</a> ·
  <a href="examples/README.en.md">Examples</a> ·
  <a href="https://github.com/Valen-Team">by Valen Team ↗</a>
</p>

<p align="center">
  <sub>
    <a href="#what-roller-does">Workflows</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#harnesses">Harnesses</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="#outputs">Outputs &amp; Architecture</a> ·
    <a href="#news">News</a> ·
    <a href="#more-from-valen-team">Valen Ecosystem</a> ·
    <a href="#citation">Cite</a>
  </sub>
</p>

<p align="center">
  <img src="assets/diagrams/hero-en.gif" alt="Roller workflow: collect and grade benchmarks, inspect traces in the built-in Viewer, and export filtered SFT and Hugging Face datasets." width="100%">
  <br>
  <sub>Collect, inspect in read-only <code>roller view</code>, and export SFT / Hugging Face datasets · <a href="assets/demo/viewer-trajectory.gif">Step-by-step replay</a> · <a href="assets/demo/viewer-models.gif">Side-by-side model comparison</a></sub>
</p>

---

<a id="what-roller-does"></a>
<a id="introduction"></a>
<a id="highlights"></a>

## Three Workflows, One Trajectory Pipeline

```bash
uv tool install roller-agent    # or: python -m pip install roller-agent
```

<a id="import"></a>

### 1. Inspect local sessions immediately (no Docker or API needed)

Already using **Claude Code**, **Codex**, **OpenCode**, or **Pi**? Import sessions from your machine into a Roller run and step through every tool call in the read-only Viewer ([import guide →](https://valen-team.github.io/roller/traces/import/)).

```bash
roller import --dry-run                             # preview sessions grouped by project
roller import --output runs --run-name my-sessions
roller view runs/my-sessions
```

Filter with `--harness`, `--project`, or `--since`; rerunning imports only new or updated sessions. When captured `roller.call/v1` logs are placed alongside native sessions, Roller also verifies and exports per-call SFT segments.

### 2. Run & grade benchmarks across models and harnesses

`roller collect --bench` converts upstream tasks, executes rollouts in isolated Docker containers or remote sandboxes, runs each benchmark's official grader inside the sample environment, and aggregates scores into `bench-report.json` (separating grader failures from zero scores).

```bash
roller collect --bench wildclawbench --bench-root ~/WildClawBench \
  --model <provider>/<model> --model-config <models.json> \
  --harness openclaw --openclaw-image ghcr.io/valen-team/roller-wildclaw-base:1.3-clean.1 \
  --parallel 4 --output runs --run-name wildclaw
```

Repeat `--model` to compare multiple models on the same tasks, then print a Markdown or CSV summary with `roller bench report runs/wildclaw --format markdown`.

### 3. Filter training data & publish redacted datasets

Every successful rollout becomes an OpenAI-compatible `messages` + `tools` record keeping visible reasoning and multimodal `image_url` blocks. When an agent compacts its context, Roller slices each verified context window into `sft_segments/`. With `--capture-calls --token-ids`, it also records exact prompt/completion token IDs and logprobs.

```bash
# Score-filtered SFT & XTuner training exports
roller export runs/wildclaw --format sft --min-score 0.5 --output training
roller export runs/wildclaw --format xtuner --min-score 0.5 --output training-xtuner

# Redacted Hugging Face dataset & Harbor ATIF export
roller export runs/my-sessions --format hf --output my-sessions-hf
roller export runs/my-sessions
```

`--format hf` strips endpoints, hosts, paths, usernames, and credentials while writing uncategorized findings to `<output>.redaction-report.json`—review the report, add `--redact-rules FILE`, and run a secret scan before uploading. Browse our 1,680-attempt public release: [Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories) ([cookbook →](https://valen-team.github.io/roller/cookbook/wildclawbench-open-models/)).

---

<a id="quick-start"></a>

## Quick Start: First Collection

Requires Python 3.10+, Git, and Docker (on macOS Docker Desktop, enable **Settings → Resources → Network → Enable host networking**).

```bash
uv tool install roller-agent
docker pull ghcr.io/openclaw/openclaw:2026.11.10
mkdir roller-quickstart && cd roller-quickstart
roller init

# Configure MY_PROXY_BASE_URL / MY_PROXY_API_KEY and model id in examples/config/openclaw/models.json
cp examples/env/api.env.example examples/env/api.env
set -a; source examples/env/api.env; set +a

# Validate plan, collect rollouts, and inspect in the browser
roller collect --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 4 --retries 1 --timeout 600 \
  --output runs --run-name quickstart

roller view runs/quickstart
```

<details>
<summary>Long runs, resume, shell completion, and custom task format</summary>

<a id="tasks"></a>

- **Dry run & resume**: add `--dry-run` to validate tasks before spending tokens; add `--resume` (and `--resume-unscored` for failed graders) to continue an interrupted run safely against `lock.json`. Clean stale containers with `roller clean RUN_DIR --dry-run`.
- **Shell completion**:
  ```bash
  eval "$(roller completion bash)"                                        # bash
  autoload -Uz compinit && compinit && eval "$(roller completion zsh)"    # zsh
  roller completion fish | source                                         # fish
  ```
- **Minimal custom task** (`.jsonl`, JSON array, or `{"tasks": [...]}` — [full schema](https://valen-team.github.io/roller/tasks/task-format/)):
  ```json
  {"schema_version":"roller.task/v1","id":"hello","prompt":"Compute 2+3. Reply with the number only."}
  ```

</details>

[Full Getting Started Guide →](https://valen-team.github.io/roller/start/getting-started/)

---

<a id="harnesses"></a>

## Harnesses (8)

Select a runtime globally via `--harness` or per task via the `harness` field. All eight read the same task schema and write the same unified sample layout.

| Harness | Model API & Highlights | Remote Sandbox | Token IDs / User Sim | `roller import` | Image |
| --- | --- | --- | --- | --- | --- |
| [**OpenClaw**](https://valen-team.github.io/roller/harnesses/openclaw-configuration/) *(default)* | OpenAI Responses / Chat · Multimodal | — | Both | — | `ghcr.io/openclaw/openclaw:2026.11.10` |
| [**Codex**](https://valen-team.github.io/roller/harnesses/codex-configuration/) | OpenAI Responses · Codex CLI | Single-agent | Both *(chat proxy for tokens)* | `~/.codex` | `ghcr.io/valen-team/roller-codex:0.172.0` |
| [**Claude Code**](https://valen-team.github.io/roller/harnesses/claude-code-configuration/) | Anthropic `/v1/messages` · Native thinking | Yes | Both *(chat proxy for tokens)* | `~/.claude` | Local (`docker/claude-code`) |
| [**Hermes**](https://valen-team.github.io/roller/harnesses/hermes-configuration/) | OpenAI Chat · Terminal & file tools | — | Both | — | `ghcr.io/valen-team/roller-hermes:8fc037444731` |
| [**OpenCode**](https://valen-team.github.io/roller/harnesses/opencode-configuration/) | OpenAI Chat · OpenCode CLI | Single-agent | Both | `~/.local/share/opencode` | `ghcr.io/valen-team/roller-opencode:1.19.6` |
| [**DeepSeek Harness**](https://valen-team.github.io/roller/harnesses/deepseek-configuration/) | DeepSeek Messages · Persistent Bash | WildClawBench (`e2b`) | Both | — | `ghcr.io/valen-team/roller-deepseek:0.2.2rc2` |
| [**Pi Agent**](https://valen-team.github.io/roller/harnesses/pi-configuration/) | OpenAI Chat · 7 file/shell tools | — | Both | `~/.pi/agent/sessions` | `ghcr.io/valen-team/roller-pi:1.6.1` |
| [**Stirrup**](https://valen-team.github.io/roller/harnesses/stirrup-configuration/) | OpenAI Chat · `code_exec` + `view_image` | Yes | Token IDs | — | `python:3.13-slim` |

<details>
<summary>Remote sandbox providers (E2B, Alibaba ROCK, custom plugins) &amp; Stirrup extras</summary>

- **Remote sandboxes**: Run supported harnesses without a local Docker daemon using `--sandbox-provider NAME --sandbox-template NAME`. Supports E2B (`pip install 'roller-agent[e2b]'`), optional [Alibaba ROCK](providers/rock/README.md) (`pip install -e ./providers/rock`), or custom packages registered under the `roller.sandbox_providers` entry point. See the [Codex & OpenCode remote sandbox quickstart](examples/cookbook/remote-sandbox-codex-opencode/README.md).
- **Stirrup**: Requires Python 3.12+ and `pip install 'roller-agent[stirrup]'` (mutually exclusive with the `pdf` extra); the agent runs in the Roller host process while the container or sandbox executes code.
- **Multi-harness runs**: OpenClaw uses `--model-config`; the other seven use `--api-base` and `--api-key-env` (or prefixed variants like `--hermes-api-base` when combining harnesses).

</details>

---

<a id="benchmarks"></a>

## Benchmarks (10)

Run via `roller collect --bench` or declarative YAML (`roller bench run --config ...`, [benchmark standard →](https://valen-team.github.io/roller/benches/benchmark-standard/)). Generate Markdown tables or CSV reports with `roller bench report RUN_DIR --format markdown|csv`.

| Benchmark | Default Harness | Scope & Grading |
| --- | --- | --- |
| [**WildClawBench**](https://valen-team.github.io/roller/benches/wildclawbench/) | `openclaw` | 60 real-scenario tasks across 6 categories |
| [**SkillsBench**](https://valen-team.github.io/roller/benches/skillsbench/) | `opencode` | Per-task built environments; with-skill vs. no-skill official verifiers |
| [**PinchBench**](https://valen-team.github.io/roller/benches/pinchbench/) | `openclaw` | Automated, LLM-judge, hybrid, and multi-session tasks |
| [**QwenClawBench**](https://valen-team.github.io/roller/benches/qwenclawbench/) | `openclaw` | 100 tasks across 8 domains with repeated runs per task |
| [**ClawBench**](examples/benchmarks/clawbench.yaml) | `openclaw` | 129 v2 browser tasks with request interception and two judge rubrics |
| [**ClawProBench**](examples/benchmarks/clawprobench.yaml) | `openclaw` | 26 core scenarios with workspace checks and OpenClaw-native tools |
| [**Claw-Eval**](examples/benchmarks/claw-eval.yaml) | `openclaw` | 300 tasks with mock services, media, and simulated users |
| [**SWE-Bench Pro**](https://valen-team.github.io/roller/benches/swebench-pro/) | `openclaw` | 731 software-engineering tasks across 11 repos scored by hidden tests |
| [**VIALS**](https://valen-team.github.io/roller/benches/vials/) ([cookbook](examples/cookbook/vials-stirrup)) | `stirrup` | 161 scientific image tasks with code execution; pass^3 / avg@3 / pass@3 |
| [**ZeroBench**](https://valen-team.github.io/roller/benches/zerobench/) ([cookbook](examples/cookbook/zerobench-claude-code)) | `claude-code` | 100 main or 334 sub-questions; strict `{final answer}` grading (avg@k / pass@k) |

---

<a id="outputs"></a>
<a id="architecture"></a>

## Architecture & Run Layout

Roller runs as a single host process that snapshots inputs, schedules containers or remote sandboxes in parallel, records model wire traffic through an optional local proxy, and converts every native session into one normalized run directory:

```text
runs/quickstart/
├── info.json            settings, progress, and total token usage
├── lock.json            reproducibility lock verified by --resume
├── sft.jsonl            training records of successful, uncompacted samples
├── sft_index.jsonl      task, model, and score index per record
└── samples/<model>/<index>_<task>/
    ├── trace.jsonl      raw Harness-native session
    ├── trace_ACTF.json  unified trace (reasoning, tool calls, results, timing)
    ├── trace_SFT.json   sample SFT record (or sft_segments/ after compaction)
    ├── info.json        status, attempts, usage, versions, and input digests
    └── results/         collected task output files
```

<p align="center">
  <img src="assets/diagrams/architecture-apple-en.png" alt="Roller architecture: host Collector, isolated Docker or remote sandboxes, request proxy, unified trace converters, Viewer, and exports." width="100%">
</p>

<details>
<summary>Data pipeline diagram, rollout lifecycle, security boundaries, and full docs index</summary>

<p align="center">
  <a href="assets/diagrams/pipeline-en-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/pipeline-en-dark.svg">
    <img src="assets/diagrams/pipeline-en-light.svg" alt="Trace data pipeline from raw session to ACTF, SFT, ATIF, and redacted HF datasets." width="100%">
  </picture></a>
</p>

<p align="center">
  <a href="assets/diagrams/lifecycle-en-light.svg"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/lifecycle-en-dark.svg">
    <img src="assets/diagrams/lifecycle-en-light.svg" alt="Lifecycle of a single rollout." width="100%">
  </picture></a>
</p>

<a id="security"></a>

#### Security & privacy highlights
- Inputs and Context are hashed and validated before container start (symlinks, special files, path traversal, and oversized files are rejected).
- API keys stay in host environment variables or external configs and are never written to run metadata.
- `--training-files-only` retains only training artifacts with deduplicated `blobs/`; `wire_trace.jsonl` and `blobs/` hold raw requests and should stay private.
- `roller view` binds to `127.0.0.1` by default (use SSH port forwarding remotely).

<a id="documentation"></a>

#### Full documentation ([valen-team.github.io/roller](https://valen-team.github.io/roller/))
[Introduction](https://valen-team.github.io/roller/start/introduction/) · [Getting started](https://valen-team.github.io/roller/start/getting-started/) · [CLI reference](https://valen-team.github.io/roller/start/cli-reference/) · [Docker builds](https://valen-team.github.io/roller/start/docker-builds/) · [Task format](https://valen-team.github.io/roller/tasks/task-format/) · [Storage & Resume](https://valen-team.github.io/roller/tasks/task-bundle-and-storage/) · [User Simulator](https://valen-team.github.io/roller/tasks/user-simulator/) · [Trajectory outputs](https://valen-team.github.io/roller/traces/trajectory-outputs/) · [SFT format](https://valen-team.github.io/roller/traces/sft-format/) · [Viewer](https://valen-team.github.io/roller/traces/viewer/) · [Session import](https://valen-team.github.io/roller/traces/import/) · [Token IDs & logprobs](https://valen-team.github.io/roller/traces/token-ids/) · [Bench integration](https://valen-team.github.io/roller/benches/bench-format/) · [Coverage suite (1,624 tasks)](examples/coverage/README.en.md)

</details>

---

<a id="news"></a>

## News

- **2026-12-24** — **Roller 0.8.1**: adds optional [Alibaba ROCK](providers/rock/README.md) sandbox provider, `roller completion bash|zsh|fish`, `roller doctor --json`, Markdown/CSV bench reports, and cookbooks for [QwenClawBench](examples/cookbook/qwenclawbench-openclaw/README.md), [Pi import](examples/cookbook/pi-local-import/README.md), and [vLLM token IDs](examples/cookbook/token-ids-vllm/README.md).
- **2026-11-30** — Published the [Roller Technical Report](https://arxiv.org/abs/2611.40591) ([PDF](https://arxiv.org/pdf/2611.40591) · [HF Daily Paper](https://huggingface.co/papers/2611.40591)) alongside **Roller 0.8.0** (OpenCode & Pi import, remote sandboxes for Codex & OpenCode, `roller doctor`, compaction `window_break` diagnostics).
- **2026-11-27** — **Roller 0.7.0**: Stirrup Harness, Claude Code remote sandboxes, VIALS & ZeroBench adapters, OpenAI multimodal SFT & `xtuner` export, and `--training-files-only`.
- **2026-11-20** — **Roller 0.6.0**: token-in/token-out collection (`--token-ids` + `--capture-calls`) across all harnesses and chat-completions proxy translation for Claude Code & Codex.

<details>
<summary>Earlier releases</summary>

- **2026-11-19** — Roller 0.5.0: PyPI `roller import`, DeepSeek E2B sandbox, `roller clean`, and `--min-score` SFT filtering.
- **2026-11-16** — Hugging Face & ATIF exports plus [Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories).
- **2026-11-15** — Published `roller-agent` on [PyPI](https://pypi.org/project/roller-agent/) with `roller init`.

Full history in [CHANGELOG.md](CHANGELOG.md).

</details>

---

<a id="more-from-valen-team"></a>

## More from Valen Team

[Valen Team](https://github.com/Valen-Team) (万澜) builds an open-source stack for fast decisions and self-evolving agents—spanning **decision models**, **trajectory infrastructure**, and **everyday desktop agents**.

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/Valen"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-valen.svg" width="280" alt="Valen-Decision"></a><br>
      <strong><a href="https://github.com/Valen-Team/Valen">Valen-Decision →</a></strong><br>
      Multimodal System One decision models (0.8B–27B) returning calibrated probabilities and visual bounding boxes in one pass.
    </td>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/valen-skydive"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-skydive.svg" width="280" alt="Valen Skydive"></a><br>
      <strong><a href="https://github.com/Valen-Team/valen-skydive">Valen Skydive →</a></strong><br>
      Interruptible open-source desktop AI assistant with offline speech, visual guidance, and a private local MCP bridge for coding agents.
    </td>
  </tr>
</table>
</div>

<p align="center">
  <a href="https://github.com/Valen-Team"><img src="https://img.shields.io/badge/Follow-%40Valen--Team-00866F?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Follow @Valen-Team on GitHub"></a>
  <br>
  <sub>Follow <strong>Valen Team</strong> on GitHub for new open-weight decision models, agent benchmarks, and desktop AI releases.</sub>
</p>

---

<a id="contributing"></a>

## Contributing

**[Quick feedback](https://github.com/Valen-Team/Roller/issues/new?template=feedback.yml)** Tell us where you got stuck collecting, grading or exporting a run. A few words in English or Chinese are enough.

**Want to contribute?** [Browse available tasks](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22) or [propose a change](https://github.com/Valen-Team/Roller/issues/new?template=feature_request.yml). [Claim an issue](CONTRIBUTING.md#issue-first) marked `ready for PR` and wait for assignment before opening a PR.

[Report a bug](https://github.com/Valen-Team/Roller/issues/new?template=bug_report.yml) · [Roadmap](https://github.com/Valen-Team/Roller/issues/201) · [Discussions](https://github.com/Valen-Team/Roller/discussions) · [Discord](https://discord.gg/TcVX8ks7bw) · [WeChat](https://valen-team.github.io/community/) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a security or privacy concern privately](SECURITY.md)

<a id="contributors"></a>
<a href="https://github.com/Valen-Team/Roller/tree/contributor-cards">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Valen-Team/Roller/contributor-cards/contributors-en-dark.svg">
    <img src="https://raw.githubusercontent.com/Valen-Team/Roller/contributor-cards/contributors-en-light.svg" width="1080" alt="Roller contributors">
  </picture>
</a>

<details>
<summary>Contributor profiles</summary>

[View the latest contributor profiles](https://github.com/Valen-Team/Roller/tree/contributor-cards)

<!-- profiles:start -->

[@Liuziyu77](https://github.com/Liuziyu77) · [@yph22](https://github.com/yph22) · [@SYuan03](https://github.com/SYuan03) · [@Dodojordi](https://github.com/Dodojordi) · [@Nina-Hyn](https://github.com/Nina-Hyn) · [@Credica](https://github.com/Credica) · [@Orion2AI](https://github.com/Orion2AI) · [@MqLeet](https://github.com/MqLeet) · [@llreda](https://github.com/llreda) · [@yuhangzang](https://github.com/yuhangzang) · [@arpitgoswami](https://github.com/arpitgoswami) · [@s1reyash](https://github.com/s1reyash) · [@Aadithya-kl](https://github.com/Aadithya-kl) · [@orshih6](https://github.com/orshih6) · [@WEIXILIN0307](https://github.com/WEIXILIN0307) · [@0xjoma](https://github.com/0xjoma) · [@63896559](https://github.com/63896559) · [@hskl18](https://github.com/hskl18) · [@ChrisEvans2](https://github.com/ChrisEvans2) · [@ZiyanZhuang](https://github.com/ZiyanZhuang) · [@hdygxsj](https://github.com/hdygxsj) · [@wenkangwei](https://github.com/wenkangwei) · [@TuanDanhng](https://github.com/TuanDanhng) · [@DX39062](https://github.com/DX39062)

<!-- profiles:end -->

</details>

---

<a id="license-and-acknowledgements"></a>

## License & Acknowledgements

Licensed under [Apache 2.0](LICENSE). Roller invokes third-party agent runtimes and benchmarks—OpenClaw, Codex, Claude Code, Hermes Agent, OpenCode, DeepSeek Harness, Pi Agent, Stirrup, WildClawBench, SkillsBench, PinchBench, QwenClawBench, ClawBench, ClawProBench, Claw-Eval, SWE-Bench Pro, VIALS, and ZeroBench—whose images, code, and data remain subject to their respective licenses. We thank their authors.

<a id="citation"></a>

## Citation

If Roller helps your work, please cite our technical report ([arXiv:2611.40591](https://arxiv.org/abs/2611.40591) · [HF Daily Paper](https://huggingface.co/papers/2611.40591)):

```bibtex
@article{valen2026roller,
  title   = {Roller: Agent Trajectory Collection Across Models and Harnesses},
  author  = {{Valen Team}},
  journal = {arXiv preprint arXiv:2611.40591},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.40591}
}
```
