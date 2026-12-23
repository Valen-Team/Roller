# Roller Examples

[中文](README.md) · [Project home](../README.md) · [Getting Started](https://valen-team.github.io/roller/start/getting-started/) · [Task format](https://valen-team.github.io/roller/tasks/task-format/) · [Output files](https://valen-team.github.io/roller/traces/trajectory-outputs/)

This folder holds configuration templates, tasks and run commands. Installation, task fields and the trajectory format are covered in the linked guides.

| Goal | Where to start |
| --- | --- |
| Check that the model service, the Harness and trajectory collection work | [Basic tasks](#basic-tasks): four tasks covering text, files, Context and multiple turns |
| Test features across input forms and Harnesses | [Coverage tests](#coverage-tests): pick tasks by scenario, with offline validation and result checks |
| Export, run and summarize a benchmark with one command | [Run a benchmark with one command](#run-a-benchmark-with-one-command): the QwenClawBench script and YAML run configurations |
| Follow a complete real run | [Cookbook](cookbook/wildclawbench-open-models/README.md): four self-hosted models collected and graded on WildClawBench, then published as a Hugging Face dataset |

Run every command below from the root of the Roller project.

## What is in this folder

```text
examples/
├── coverage/                       Feature coverage suite
│   ├── README.md / README.en.md     Usage guide in Chinese and English
│   ├── COVERAGE.md / manifest.json  Scenario index and machine-readable expectations
│   ├── all_tasks.json              Merged task template
│   ├── config/                     Model and environment templates for the tests
│   ├── cases/                      Task lists grouped by scenario and Harness
│   ├── fixtures/                   Small input files included in the repo
│   ├── negative/                   Inputs that are expected to be rejected
│   └── suite.py                    Listing, validation, grouped runs and checks
├── cookbook/                       Real-run walkthroughs
│   ├── wildclawbench-open-models/  Config and commands for four self-hosted models collecting WildClawBench
│   ├── vials-stirrup/              Config and commands for Stirrup collecting and grading VIALS
│   ├── token-ids-vllm/             vLLM serving a small model to collect token ids and export token sequences
│   ├── zerobench-claude-code/      Config and commands for Claude Code collecting ZeroBench in a remote sandbox
│   ├── qwenclawbench-openclaw/     OpenClaw on a judge-free QwenClawBench subset: export, collect and report
│   ├── remote-sandbox-codex-opencode/  Codex and OpenCode running the same task list in a remote sandbox
│   ├── opencode-local-import/      Offline import of a synthetic OpenCode SQLite session
│   └── pi-local-import/            Offline import of Pi sessions, comparing SFT export with and without Calls
├── benchmarks/                     YAML run configurations for `roller bench run`
│   ├── base.yaml                   Model connection and execution settings
│   └── <bench>.yaml                Task selection, grading environment and Harness for each benchmark
├── env/
│   └── api.env.example
├── config/
│   ├── openclaw/
│   │   ├── models.json
│   │   ├── models-local-vllm.json
│   │   ├── models-reasoning.json
│   │   └── models-multimodal.json
│   ├── codex/
│   │   └── config.toml.example
│   └── claude-code/
│       └── settings.json.example
└── tasks/
    ├── tasks.jsonl
    ├── user-simulator.jsonl
    └── files/
        ├── 02_local_markdown/
        │   └── inputs/product-brief.md
        └── 03_user_memory_context/
            └── context/
                ├── USER.md
                └── MEMORY.md
```

## Run a benchmark with one command

The script in the project root runs `bench export`, `collect` and
`bench report` in turn, deletes the temporary task list when it exits, and
writes the report to `<OUTPUT_ROOT>/<RUN_NAME>/report.json`:

```bash
# QwenClawBench: the smallest smoke test, automated tasks only.
QWENCLAW_ROOT=/path/to/QwenClawBench \
MODEL=local-vllm/qwen3-30b-a3b-local \
MODEL_CONFIG=examples/config/openclaw/models-local-vllm.json \
LOCAL_VLLM_API_KEY=local \
QWENCLAW_REQUIRE_JUDGE=0 \
TASK_IDS=task_00036_find_largest_file_in_downloads_directory \
RUNS_PER_TASK=1 \
./scripts/run-qwenclawbench.sh
```

`HARNESS` defaults to `openclaw`. For another Harness, set `API_BASE` and
`API_KEY_ENV`; the latter is the name of the environment variable that holds
the key, not the key itself. Other common variables are `PARALLEL`, `RETRIES`,
`OUTPUT_ROOT`, `RUN_NAME`, `TASK_IDS`, `CATEGORIES` and the optional
`MAX_STEPS`. For QwenClawBench, `RUNS_PER_TASK` defaults to 3; hybrid tasks
need `QWENCLAW_JUDGE_BASE_URL`, `QWENCLAW_JUDGE_API_KEY` and
`QWENCLAW_JUDGE_MODEL` set before they run. Arguments after the script name are
passed unchanged to `roller collect`, for example
`./scripts/run-qwenclawbench.sh --resume`.

The full run and grading constraints are in the
[QwenClawBench guide](https://valen-team.github.io/roller/benches/qwenclawbench/).

### Run from a YAML configuration

The YAML files in `benchmarks/` describe the same benchmark runs: `base.yaml`
holds the model connection and execution settings, and each other file covers
one benchmark. `roller bench run` reads these files and starts the run:

```bash
roller bench run --config examples/benchmarks/base.yaml \
  --extra-config examples/benchmarks/qwenclawbench.yaml --dry-run
```

Fields and layering rules are in [Benchmark run configuration](https://valen-team.github.io/roller/benches/benchmark-standard/).

## Coverage tests

[English quickstart](coverage/README.en.md) · [Full guide (Chinese)](coverage/README.md) · [Case matrix](coverage/COVERAGE.md)

Coverage checks task-list parsing, file and Context inputs, Runtime configuration, artifact collection, grading, and how each Harness runs and resumes. It has 1624 normal tasks in 406 groups of four, plus 20 inputs that are expected to be rejected.

Of the normal tasks, 1428 cover 51 scenarios on OpenClaw, Codex, Claude Code, Hermes, OpenCode, DeepSeek and Pi; 196 cover all 49 Task Agent × User Simulator pairings.

The tasks are mostly additions, reading small files and writing short answers, with at most two turns of conversation. The input files come with the repository, so no separate `Roller_Data` is needed after you get the repo.

### Offline checks first

The offline checks need Python 3.10+, with no Docker, API key or extra Python dependencies:

```bash
python examples/coverage/suite.py list
python examples/coverage/suite.py validate
python examples/coverage/validate_merged.py

# Check one group of four tasks: CLI arguments, model routing and file packing, without calling a model.
python examples/coverage/suite.py run --case formats/jsonl/codex --dry-run
```

Change `--case formats/jsonl/codex` to `--case '*'` to go through all 406 groups. The validation script checks the bad inputs one by one; they are never sent to a model as normal tasks.

### Configure, then run one group

Prepare Roller and the image for your Harness as in [Getting Started](https://valen-team.github.io/roller/start/getting-started/), then copy the Coverage [environment template](coverage/config/.env.example). This example uses the four Codex addition tasks:

```bash
cp examples/coverage/config/.env.example examples/coverage/config/.env
# Edit .env and fill in the real ROLLER_TEST_CODEX_MODEL, service address and API key.
set -a
source examples/coverage/config/.env
set +a

python examples/coverage/suite.py run --case formats/jsonl/codex \
  -- --codex-api-base "$ROLLER_CODEX_BASE_URL" \
     --codex-api-key-env ROLLER_CODEX_API_KEY

python examples/coverage/suite.py check --case formats/jsonl/codex
```

The defaults are a concurrency of 2, a timeout of 180 seconds per rollout and zero retries; results go to `runs/coverage/formats__jsonl__codex/`. Your local `.env` and `runs/` are ignored by Git. Other Harnesses, Simulator pairings and result checks are covered in the [Coverage guide](coverage/README.en.md).

### Choose an entry point

| What to check | How |
| --- | --- |
| One input scenario or Harness | Pick a group name from the [case matrix](coverage/COVERAGE.md), run it with `suite.py run --case ...` and check it with `suite.py check`; this keeps the tests of original formats, custom keys and special IDs |
| Several Harnesses in one run | Use [merge.py](coverage/merge.py) to pick scenarios and bind real models, which produces one JSON for `roller collect`; the full template is [all_tasks.json](coverage/all_tasks.json) |
| The results of a merged run | Use [report.py](coverage/report.py) to check collection status, answers, artifacts and trajectories; `--fail-on-check` suits CI |
| Whether existing samples can resume | Use [audit_resume.py](coverage/audit_resume.py) for a read-only audit; to actually resume, add `--resume` to the original collection command |

The model names in the merged JSON are placeholders, and merging brings the original task-list formats and IDs into one shape; the commands that generate local model configs and task copies are in [One JSON for a mixed run](coverage/README.en.md#one-json-for-a-mixed-run). Of these, 28 optional vision tasks need a model, service and image tools that support them; four vision tasks each for Hermes, OpenCode, DeepSeek and Pi record vision input that is not supported yet; the binary-file reading tests check file access only.

## Prepare to collect the basic examples

First install Roller as in [Getting Started](https://valen-team.github.io/roller/start/getting-started/#install-roller) and prepare at least one Harness image.

Copy and edit the local API environment file:

```bash
cp examples/env/api.env.example examples/env/api.env

set -a
source examples/env/api.env
set +a
```

`examples/env/api.env` is ignored by Git. Do not put real keys in JSON, tasks or command lines.

## Harness configuration templates

| Harness | File | Purpose |
| --- | --- | --- |
| OpenClaw | `config/openclaw/models.json` | A minimal text model; the model ref is `my-openai-proxy/my-model` |
| OpenClaw | `config/openclaw/models-local-vllm.json` | Self-hosted vLLM OpenAI-compatible endpoint template |
| OpenClaw | `config/openclaw/models-reasoning.json` | Reasoning models over GPT Responses and Chat Completions |
| OpenClaw | `config/openclaw/models-multimodal.json` | Declares `text` + `image` input |
| Codex | `config/codex/config.toml.example` | An optional native `config.toml`; shows verbosity and a custom MCP entry |
| Claude Code | `config/claude-code/settings.json.example` | An optional native `settings.json`, with no key, relaxed permissions or hooks |

Before a run, fill in the base URL, environment variables and parameter values the model service needs:

- Responses API: `"api": "openai-responses"`;
- Chat Completions: `"api": "openai-completions"`;
- OpenClaw's `--model` must match `providers.<name>` and `models[].id` exactly;
- Codex and Claude Code do not read the OpenClaw models JSON; they use the Responses and Anthropic
  Messages APIs directly, and their model, endpoint, key environment variable and effort are all set on the CLI;
- `--codex-config` and `--claude-settings` are optional entry points for each Harness's native configuration, not a model registry.

The full rules are in the [OpenClaw Harness guide](https://valen-team.github.io/roller/harnesses/openclaw-configuration/#configure-the-model-api).

## Basic tasks

Each line of [`tasks/tasks.jsonl`](tasks/tasks.jsonl) is one task:

| ID | Input | What it checks |
| --- | --- | --- |
| `01_text_only` | A single text turn | The smallest prompt and a text reply |
| `02_local_markdown` | `inputs/product-brief.md` | Reads a file and writes `results/name.txt` |
| `03_user_memory_context` | `USER.md` + `MEMORY.md` | Context injection and capture |
| `04_multi_turn` | Two `messages` | Predefined turns in the same Agent session |

Seven interactive Harnesses can run these four tasks, so they work as a check of the runtime environment.

## OpenClaw: basic collection

### 1. Dry-run

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 4 \
  --dry-run
```

The planned turn counts should be `1, 1, 1, 2`, in that order.

### 2. Real run

```bash
roller collect \
  --tasks examples/tasks/tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 4 \
  --timeout 600 \
  --output runs \
  --run-name examples-openclaw
```

## Codex: the same tasks

The service must support the Responses protocol and uses `ghcr.io/valen-team/roller-codex:0.172.0` (or a local build):

```bash
roller collect \
  --harness codex \
  --tasks examples/tasks/tasks.jsonl \
  --model gpt-5.6-sol \
  --api-base "$ROLLER_CODEX_BASE_URL" \
  --api-key-env ROLLER_CODEX_API_KEY \
  --codex-config examples/config/codex/config.toml.example \
  --thinking high \
  --reasoning-summary detailed \
  --parallel 2 \
  --timeout 900 \
  --output runs \
  --run-name examples-codex
```

`--codex-config` is optional; the example file only sets the text verbosity Roller does not cover, and keeps a commented-out
MCP template. The fourth task continues the session with `codex exec resume --last`. Image, API and reasoning
details are in the [Codex Harness guide](https://valen-team.github.io/roller/harnesses/codex-configuration/).

## OpenCode: native sessions and file tools

Build the pinned image as in the [OpenCode guide](https://valen-team.github.io/roller/harnesses/opencode-configuration/), and configure a streaming Chat Completions service:

```bash
python examples/coverage/suite.py run --case data/txt/opencode \
  -- --opencode-api-base "$ROLLER_OPENCODE_BASE_URL" \
     --opencode-api-key-env ROLLER_OPENCODE_API_KEY
python examples/coverage/suite.py check --case data/txt/opencode
```

Agent, Simulator, native session continuation, ACTF/SFT and Resume are supported; vision checks are not supported yet.

## DeepSeek Harness: native SDK and a persistent Bash

Build the image as in the [DeepSeek guide](https://valen-team.github.io/roller/harnesses/deepseek-configuration/), and configure a DeepSeek-compatible service:

```bash
python examples/coverage/suite.py run --case data/txt/deepseek \
  --deepseek-model deepseek-v4-flash \
  -- --deepseek-api-base "$ROLLER_DEEPSEEK_BASE_URL" \
     --deepseek-api-key-env ROLLER_DEEPSEEK_API_KEY --thinking off
python examples/coverage/suite.py check --case data/txt/deepseek
```

Use `--case '*/deepseek' --exclude-case 'vision/*'` to select the 200 tasks without vision input. The 13 Simulator pairings that involve DeepSeek have 52 tasks, selected with `--case 'simulators/pair/deepseek--*' --case 'simulators/pair/*--deepseek'`.

## Pi Agent Harness: native sessions and file tools

Build the image as in the [Pi guide](https://valen-team.github.io/roller/harnesses/pi-configuration/), and configure a streaming Chat Completions service that supports tool calls:

```bash
python examples/coverage/suite.py run --case data/txt/pi \
  --pi-model "$ROLLER_TEST_PI_MODEL" \
  -- --pi-api-base "$ROLLER_PI_BASE_URL" \
     --pi-api-key-env ROLLER_PI_API_KEY --thinking off
python examples/coverage/suite.py check --case data/txt/pi
```

Use `--case '*/pi' --exclude-case 'vision/*'` to select the 200 tasks without vision input. The 13 Simulator pairings that involve Pi have 52 tasks, selected with `--case 'simulators/pair/pi--*' --case 'simulators/pair/*--pi'`. Multi-turn conversations keep the session history and files; each Bash call starts its own shell.

## Hermes: text, files and multi-turn tasks

Build the image and configure a Chat Completions API as in the [Hermes guide](https://valen-team.github.io/roller/harnesses/hermes-configuration/), then run:

```bash
python examples/coverage/suite.py run --case data/txt/hermes \
  --hermes-model your-model-id \
  -- --hermes-api-base "$OPENAI_BASE_URL" --hermes-api-key-env OPENAI_API_KEY
python examples/coverage/suite.py check --case data/txt/hermes
```

Hermes can also be a User Simulator. The in-container `terminal` and `file` tools are currently always enabled, and native history restore, ACTF/SFT and Resume are supported; vision tools are not supported yet.

## Claude Code: the same tasks

The service must support Anthropic `/v1/messages`, and `roller-claude-code:2.1.332` must be built locally:

```bash
roller collect \
  --harness claude-code \
  --tasks examples/tasks/tasks.jsonl \
  --model claude-sonnet-4-6-thinking \
  --api-base "$ROLLER_ANTHROPIC_BASE_URL" \
  --api-key-env ROLLER_ANTHROPIC_API_KEY \
  --claude-settings examples/config/claude-code/settings.json.example \
  --thinking high \
  --parallel 2 \
  --timeout 900 \
  --output runs \
  --run-name examples-claude-code
```

`--claude-settings` is optional; the example file only turns off the commit co-author mark, and does not change the permission mode, thinking
or tool behavior. The fourth task continues the session with `claude --continue`. Image, endpoint and thinking
configuration are in the [Claude Code Harness guide](https://valen-team.github.io/roller/harnesses/claude-code-configuration/).

## Stirrup: the agent runs in the collector, the container runs the code

Stirrup needs Python 3.12 or later and the `stirrup` extra:

```bash
pip install 'roller-agent[stirrup]'
```

Unlike the other Harnesses, the agent loop runs inside the collection process, and the container only runs the commands it sends and keeps the task files.
So the container never sees the model key, requests also go through the local recording proxy, and `--wire-trace full`, `--capture-calls` and
`--token-ids` behave the same in Docker and in a remote sandbox. The tools are `code_exec`, `view_image` and
`finish`, and a task runs a single prompt. The image only needs bash, GNU coreutils and the software the task uses; the default is
`python:3.13-slim`, replaceable with `--stirrup-image`; a remote sandbox is chosen with
`--sandbox-provider NAME --sandbox-template NAME`.

Request fields are set with the `--stirrup-*` options: `--stirrup-max-steps` (default 30, including the finish turn),
`--stirrup-context-length` (default 128000; the history is summarized at 70%), `--stirrup-output-tokens`
(`max_tokens`, default 8192), `--stirrup-command-timeout` (default 300 seconds), `--stirrup-temperature`,
`--stirrup-top-p`, `--stirrup-seed` (each sample's seed is derived from it, the task ID and the sample index), and the repeatable
`--stirrup-request-set KEY=JSON`; `--thinking` is written to `chat_template_kwargs.reasoning_effort`.

A complete real run is in the [VIALS × Stirrup cookbook](cookbook/vials-stirrup/README.md): 161 scientific
image questions, 3 samples each, a container with no network, and a report with pass^3, avg@3 and pass@3.

```bash
cd examples/cookbook/vials-stirrup
export MODEL=glm-5.3-flash
export MODEL_BASE=http://localhost:8000/v1
export JUDGE_BASE_URL=https://api.openai.com/v1
export JUDGE_API_KEY=...

./collect.sh --dry-run
./collect.sh
```

## Advanced examples

### Dynamic User Simulator

In [`tasks/user-simulator.jsonl`](tasks/user-simulator.jsonl), a second OpenClaw Harness plays an HR manager and adds hiring requirements turn by turn, based on the Task Agent's current draft:

```bash
roller collect \
  --tasks examples/tasks/user-simulator.jsonl \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 \
  --timeout 900 \
  --output runs \
  --run-name examples-user-simulator
```

The task already sets `model: my-openai-proxy/my-model`. A dynamic conversation also produces `conversation.json` and a `user_simulator/` trajectory; the Task Agent and the Simulator can each choose OpenClaw, Codex, Claude Code, Hermes, OpenCode, DeepSeek or Pi in their own fields. See [User Simulator](https://valen-team.github.io/roller/tasks/user-simulator/).

### Multimodal input

Use [`config/openclaw/models-multimodal.json`](config/openclaw/models-multimodal.json), and declare local images in the task's `files.inputs`:

```json
{
  "schema_version": "roller.task/v1",
  "id": "inspect_image",
  "file_root": "files/inspect_image",
  "prompt": "Look at inputs/example.png and save a description to outputs/description.md.",
  "files": {
    "inputs": ["inputs/example.png"],
    "output_dir": "outputs"
  }
}
```

```bash
roller collect \
  --tasks your-image-tasks.jsonl \
  --model my-openai-proxy/my-multimodal-model \
  --model-config examples/config/openclaw/models-multimodal.json \
  --parallel 2 \
  --output runs \
  --run-name examples-vision
```

The model configuration declares image support; the service and the model must also support vision input over that protocol.

## Cookbook

| Example | What it covers |
| --- | --- |
| [wildclawbench-open-models](cookbook/wildclawbench-open-models/README.md) | Four self-hosted models collected and graded on WildClawBench, then published as a Hugging Face dataset |
| [vials-stirrup](cookbook/vials-stirrup/README.md) | Stirrup answers 161 VIALS scientific image questions with `code_exec`, `view_image` and `finish`, and reports pass^3, avg@3 and pass@3 |
| [token-ids-vllm](cookbook/token-ids-vllm/README.md) | Serve a small open model with vLLM, collect token ids and logprobs with `--capture-calls --token-ids`, and export joined token sequences |
| [zerobench-claude-code](cookbook/zerobench-claude-code/README.md) | Claude Code answers ZeroBench questions in a sandbox with no outbound network, and reports avg@k and pass@k |
| [qwenclawbench-openclaw](cookbook/qwenclawbench-openclaw/README.md) | OpenClaw runs the automated-only QwenClawBench task once, exports the task list, collects and scores the sample, and prints the bench report |
| [remote-sandbox-codex-opencode](cookbook/remote-sandbox-codex-opencode/README.md) | Codex and OpenCode run the same single-agent task in a remote sandbox: copy-mode text input, one expected output file, two dry-run commands, and where outputs and trajectories go |
| [opencode-local-import](cookbook/opencode-local-import/README.md) | Builds an OpenCode SQLite database with one synthetic session, previews the import, checks a repeated import and exports ATIF |
| pi-local-import ([English](cookbook/pi-local-import/README.md) · [中文](cookbook/pi-local-import/README_zh-CN.md)) | Imports and views Pi sessions offline, checks the per-call SFT export, then compares the result without Calls |

Each example folder has a `README.md`, and the benchmark examples also have a ready-to-run `collect.sh`. Requirements, data downloads and grading rules are in each README.

## Check and view the results

For the OpenClaw run:

```bash
roller view runs/examples-openclaw
```

Check that:

- the `02_local_markdown` sample contains `results/name.txt`;
- `04_multi_turn` contains two user messages;
- every successful sample has `trace.jsonl`, `trace_ACTF.json`, `trace_SFT.json` and `info.json`;
- `sft.jsonl` in the run root collects the successful samples in request order.

To write tasks, see [Task format](https://valen-team.github.io/roller/tasks/task-format/); to choose the files you need for training, debugging and auditing, see the [trajectory output files guide](https://valen-team.github.io/roller/traces/trajectory-outputs/).
