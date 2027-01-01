---
title: "Check an SFT export"
description: "Distinguish segmented targets from missing evidence with a synthetic Pi session."
displayed_sidebar: main
mdx:
  format: mdx
---

# Check an SFT export

## Reproduce a segmented export

Run from the root of a [Roller checkout](https://github.com/Valen-Team/Roller) with Roller installed. The synthetic session and the adjacent `session.jsonl.calls.jsonl` contain everything needed to run offline.

```bash
sample=examples/cookbook/pi-local-import/fixtures/session.jsonl
out="$(mktemp -d)"
roller import --harness pi "$sample" \
  --output "$out" --run-name demo
roller export "$out/demo" --format sft \
  --output "$out/training"
wc -l "$out/training/sft.jsonl" \
  "$out/training/sft_segments.jsonl"
```

Expect **0 linear records and 2 segments**. Find each source via `sample` and `segment` on the matching line of `sft_segments_index.jsonl`. The zero-based `target_start_index` in each data row tells the trainer where supervision begins.

| Segment | Start | Training target |
|---|---|---|
| 1 | 2 | Call `read` on `note.txt`. |
| 2 | 4 | Reply `Bring a map.` after the tool result. |

Keep the earlier tool call in the second segment as context and mask it from the loss. Flattening the two segments would lose that boundary.

## Reproduce missing evidence

Copy just the session to a new location, leaving the recorded model calls behind.

```bash
cp "$sample" "$out/session.jsonl"
roller import --harness pi "$out/session.jsonl" \
  --output "$out" --run-name no-calls
roller export "$out/no-calls" --format sft \
  --output "$out/without"
```

The [viewer](/roller/docs/viewer/) can still show the conversation. Export reports `conversion_unavailable: 1` because Pi replies cannot be checked against captured requests and responses. For a graded run, also check whether `--min-score` filtered out ungraded samples.

## Choose what to capture

| Collection option | Evidence retained |
|---|---|
| `--wire-trace actf` | Tool schema in `trace_ACTF.json` by default. |
| `--wire-trace full` | Adds request bodies in `wire_trace.jsonl`. |
| `--capture-calls` | Full model calls and native subagent relationships. |
| `--token-ids` | Prompt and completion IDs and sampled token log probabilities in `token_ids.jsonl`. |

Token capture requires `--capture-calls` and a Chat Completions service that returns token IDs. Use `--codex-chat-completions` or `--claude-chat-completions` with those harnesses.

Raw requests can contain private data. Restrict access to the run. `--training-files-only` discards evidence needed for viewing, ATIF export and rebuilding SFT.

[Export training data](/roller/docs/export/)
