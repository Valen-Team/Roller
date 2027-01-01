---
title: "VIALS and ZeroBench"
description: "Preview one visual task and check how the grader extracts the final answer."
displayed_sidebar: main
mdx:
  format: mdx
---

# VIALS and ZeroBench

Run these commands from a [Roller checkout](https://github.com/Valen-Team/Roller). Set `MODEL` and `MODEL_BASE` for a vision model with a Chat Completions endpoint. The scripts may download datasets during preview. Removing `--dry-run` starts the agent and can incur charges.

## VIALS {#vials}

Use Python 3.12 or later with Docker. Set `OPENAI_API_KEY` if required by the model, then configure `JUDGE_BASE_URL`, `JUDGE_API_KEY` and `JUDGE_MODEL` for grading.

```bash
python -m pip install 'roller-agent[stirrup,vials]'
docker build -t roller-vials docker/vials
bash examples/cookbook/vials-stirrup/collect.sh --limit 1 --dry-run
```

Expect three samples of one question. Stirrup runs tools in a container with networking disabled. The grader takes the last `ANSWER:` line in `/task/answer.txt`. A missing file or missing answer line scores zero. A failed judge request leaves the sample ungraded.

## ZeroBench {#zerobench}

The Claude Code recipe requires a registered `SANDBOX_PROVIDER` and a `SANDBOX_TEMPLATE` with Claude Code and image tools installed for offline use. See the [template requirements](https://github.com/Valen-Team/Roller/tree/main/examples/cookbook/zerobench-claude-code). Set `ANTHROPIC_API_KEY` if the endpoint needs a key. The script records [token IDs](/roller/docs/export/traces/), so check that the endpoint returns them.

```bash
python -m pip install 'roller-agent[zerobench]'
SAMPLES=1 ZEROBENCH_VARIANT=zerobench_subquestions \
  bash examples/cookbook/zerobench-claude-code/collect.sh --limit 1 --dry-run
```

This previews one subquestion. The script defaults to the main `zerobench` split and five samples per question. Scoring compares the last `{...}` group in the final message with the reference using strict matching. No judge is involved. Keep evaluation questions out of the training set.

## Read the report

With three scored attempts on one question, two correct and one incorrect, `avg@3` is 2/3 and `pass@3` is 1 because at least one attempt succeeded. VIALS also reports `pass^3`, which is 0 here because all three must succeed. Match the split, number of samples and [grading coverage](/roller/docs/scoring/) across runs.

[Other benchmarks](/roller/docs/benchmarks/catalog/)
