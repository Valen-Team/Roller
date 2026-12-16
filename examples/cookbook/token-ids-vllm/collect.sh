#!/usr/bin/env bash
# Collect token ids and logprobs from a vLLM Chat Completions endpoint with Stirrup.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?model ID served by the endpoint}"
: "${MODEL_BASE:?Chat Completions API base URL}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-not-required}"

sandbox=()
if [[ -n "${SANDBOX_PROVIDER:-}" ]]; then
  : "${SANDBOX_TEMPLATE:?sandbox template required with SANDBOX_PROVIDER}"
  sandbox+=(--sandbox-provider "$SANDBOX_PROVIDER" --sandbox-template "$SANDBOX_TEMPLATE")
fi

roller collect --tasks tasks.jsonl --harness stirrup \
  --model "$MODEL" --api-base "$MODEL_BASE" \
  ${sandbox[@]+"${sandbox[@]}"} \
  --stirrup-max-steps "${STIRRUP_MAX_STEPS:-2}" \
  --stirrup-output-tokens "${STIRRUP_OUTPUT_TOKENS:-256}" \
  --stirrup-context-length "${STIRRUP_CONTEXT_LENGTH:-2048}" \
  --parallel "${PARALLEL:-1}" --timeout "${TIMEOUT:-180}" \
  --capture-calls --token-ids \
  --output "${OUTPUT_ROOT:-runs}" --run-name "${RUN_NAME:-token-ids-vllm}" \
  "$@"
