---
title: "CLI commands"
description: "Choose a command by the input you have and the artifact you want to inspect."
mdx:
  format: mdx
---

# CLI commands

## Start a workspace

Check the installation with `roller --version` and `roller doctor`. Run `roller init` in a new directory to create example tasks, benchmark overlays and model templates. Existing files are preserved.

## Import saved sessions {#import}

`roller import` accepts session files and directories. Without a path it searches the standard locations for Claude Code, Codex, OpenCode and Pi. Preview the scope first.

```bash
roller import --harness codex --project 'demo*' --since 2026-01-01 --dry-run
```

`--project` matches project names by glob. `--since` includes sessions starting on the given date. To import what you previewed, keep the filters and replace `--dry-run` with `--output runs --run-name my-sessions`.

## Collect new trajectories {#collect}

| Flags | Effect |
|---|---|
| `--tasks FILE` or `--bench ID` | Read a task list or use an installed adapter. Set `--bench-root` for the dataset. |
| `--harness ID`, `--model ID` | Choose the agent runtime and model. Repeat `--model` for a comparison. |
| `--limit N`, `--samples K` | Select up to N tasks and plan K runs per task and model. |
| `--parallel N`, `--grader-parallel N` | Set separate concurrency for agents and graders. |
| `--timeout S`, `--retries N` | Bound trajectory time in seconds and extra attempts. |
| `--output DIR`, `--run-name NAME` | Save under `DIR/NAME`. Use a new name when changing settings. |
| `--resume` | Skip completed work. Add `--resume-unscored` to [rerun missing grades](/roller/docs/scoring/). |

For two tasks, two models and three samples, expect 12 trajectories. Check `tasks`, `models` and `trajectories` in the [dry run](/roller/docs/harnesses/setup/) before committing resources.

## Inspect and export {#export}

```bash
roller view runs/my-sessions
roller export runs/my-sessions --format sft --output training
```

Stop the viewer with Ctrl+C before exporting from the same terminal. Choose `atif` for interchange, `sft` for messages plus indexes, `xtuner` for multimodal records, `tokens` for [captured token IDs](/roller/docs/export/traces/) or `hf` for a local dataset folder. `--min-score` applies to SFT and XTuner and excludes ungraded samples.

For benchmarks, [select an adapter](/roller/docs/benchmarks/catalog/), then run `roller bench report RUN_DIR --format markdown`. Use `--output report.json` to save the underlying JSON alongside the printed report.
