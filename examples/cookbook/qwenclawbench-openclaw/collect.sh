#!/usr/bin/env bash
# QwenClawBench with OpenClaw on a judge-free subset: export, collect and report.
set -euo pipefail
cd "$(dirname "$0")"

: "${QWENCLAW_ROOT:?path of the QwenClawBench checkout}"
: "${MODEL:?model ID in models.json}"
: "${ROLLER_MODEL_BASE_URL:?OpenAI-compatible Chat Completions API base}"
: "${ROLLER_MODEL_API_KEY:?API key for the endpoint}"

task_id="${TASK_ID:-task_00036_find_largest_file_in_downloads_directory}"
runs="${OUTPUT_ROOT:-runs}"
run_name="${RUN_NAME:-qwenclawbench-openclaw-${MODEL##*/}}"
tasks="${TASKS_FILE:-$runs/$run_name-tasks.jsonl}"

dry_run=0
for arg in "$@"; do
  [[ "$arg" == "--dry-run" ]] && dry_run=1
done

mkdir -p "$runs"

roller bench export qwenclawbench "$QWENCLAW_ROOT" \
  --task-id "$task_id" \
  --runs-per-task "${RUNS_PER_TASK:-1}" \
  --output "$tasks"

roller collect \
  --tasks "$tasks" \
  --harness openclaw \
  --model "$MODEL" \
  --model-config models.json \
  --openclaw-image "${OPENCLAW_IMAGE:-ghcr.io/openclaw/openclaw:2026.11.10}" \
  --no-cache-trace \
  --task-timeouts \
  --retries "${RETRIES:-1}" \
  --parallel "${PARALLEL:-1}" \
  --output "$runs" --run-name "$run_name" \
  "$@"

if [[ "$dry_run" -eq 0 ]]; then
  roller bench report "$runs/$run_name" --output "$runs/$run_name/report.json"
fi
