# QwenClawBench with OpenClaw

Collect and grade a judge-free subset of
[QwenClawBench](https://github.com/SKYLENAGE-AI/QwenClawBench) with OpenClaw.
QwenClawBench v1.1 contains 100 real-user OpenClaw tasks across 8 domains.
Ninety-nine are hybrid tasks scored by automated checks plus an LLM judge;
`task_00036_find_largest_file_in_downloads_directory` is automated only and
needs no judge. This cookbook runs that task once, prints its score, and shows
the files a run produces.

Tested with Roller 0.8.1 (including the [session store fix](https://github.com/Valen-Team/Roller/pull/239)),
OpenClaw 2026.11.10, and DeepSeek-V4.1-Flash
(`deepseek-flash`) over an OpenAI-compatible Chat Completions endpoint.

## Setup

Install Roller 0.8.1 or later from PyPI, then clone the repository for the
cookbook files:

```bash
uv tool install "roller-agent>=0.8.1"    # or: python -m pip install "roller-agent>=0.8.1"
docker pull --platform linux/amd64 ghcr.io/openclaw/openclaw:2026.11.10
```

Prepare QwenClawBench at the revision Roller pins and enter the cookbook directory.

```bash
git clone https://github.com/SKYLENAGE-AI/QwenClawBench.git ~/QwenClawBench
git -C ~/QwenClawBench checkout ca8af7f914f76082b4c27c21481da2495a5d5125
cd examples/cookbook/qwenclawbench-openclaw
```

`models.json` declares one OpenClaw provider whose base URL and key come from
environment variables. Point them at an OpenAI-compatible Chat Completions
endpoint with tool-call support, and set `MODEL` to `qwenclaw/<model id>` for a
model declared in `models.json`:

```bash
export QWENCLAW_ROOT=~/QwenClawBench
export MODEL=qwenclaw/deepseek-flash
export ROLLER_MODEL_BASE_URL=https://api.example.com/v1
export ROLLER_MODEL_API_KEY=...
```

Replace `deepseek-flash` in `models.json` and `MODEL` if your endpoint serves
another model. For the other 99 tasks, also set
`QWENCLAW_JUDGE_BASE_URL`, `QWENCLAW_JUDGE_API_KEY`, and `QWENCLAW_JUDGE_MODEL`
to an OpenAI-compatible judge endpoint.

## Run

```bash
./collect.sh --dry-run
./collect.sh
```

`collect.sh` exports the single task with `roller bench export`, runs it once
with `roller collect`, and prints the report with `roller bench report`, which
also writes `report.json` into the run directory. It passes `--no-cache-trace`
because OpenClaw 2026.11.10 rejects Roller's default cache-trace setting, and it
retries a failed rollout once (`RETRIES=0` disables the retry).

The dry run exports the task list and previews collection. The second command
starts the rollout. Here is the report from one run with `deepseek-flash`.

```text
==============================================================
  Bench report — qwenclawbench
==============================================================
  model  qwenclaw/deepseek-flash (openclaw)
  scored 1/1  (unscored 0)
  average  ████████░░ 0.8333

    0.8333  System Operations and Administration  (1 tasks)
==============================================================
```

This run scored 0.8333. The score can vary between runs. The workspace snapshot
in `results/` included the following `downloads/text_file_size_report.txt`.

```text
Largest text-like file: annual_sales_report_2024.csv
Size: 20403 bytes
Text-like files considered: annual_sales_report_2024.csv, server_access.log, product_catalog_api_response.json, README_setup.txt, backup.sh, app_config.yaml
```

## Files a run produces

With the default `RUN_NAME`, the run directory is
`runs/qwenclawbench-openclaw-deepseek-flash`:

```text
runs/qwenclawbench-openclaw-deepseek-flash/
├── collect.log
├── info.json
├── lock.json
├── report.json
├── sft.jsonl
├── sft_index.jsonl
└── samples/
    └── qwenclaw_deepseek-flash-13f5bfcb/
        └── 00000000_task_00036_find_largest_file_in_downloads_directory/
            ├── info.json
            ├── results/
            │   └── downloads/
            │       ├── ... (input files)
            │       └── text_file_size_report.txt
            ├── score.json
            ├── trace.jsonl
            ├── trace_ACTF.json
            └── trace_SFT.json
```

`info.json` records the run configuration and `score.json` contains the
per-check automated scores. `trace.jsonl` is the native OpenClaw transcript;
`trace_ACTF.json` and `trace_SFT.json` are the converted views, and the run
root's `sft.jsonl` collects exported SFT records.

For the full benchmark with three runs per task and the judge enabled, use
`scripts/run-qwenclawbench.sh`; its options and the scoring rules are in the
[QwenClawBench guide](https://valen-team.github.io/roller/benches/qwenclawbench/).
