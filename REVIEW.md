# Code Review Guidelines

Review diffs for real failures and excess complexity. Ignore style or formatting nits already enforced by `ruff`.

## Issue triage and PR review

1. Start at `needs triage`. Summarize the user's goal and obstacle. Ask only for missing details. Use `needs reproduction` when you need an example.
2. Mark verified bugs `bug` and `confirmed`. Link duplicates and explain `wontfix` decisions.
3. Write down the scope, starting point and acceptance criteria. On approval, replace triage labels with `ready for PR` to list the issue under [available tasks](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22). Assign it when claimed. After two days without a PR or update, unassign it. Remove `ready for PR` if deferred. Close completed or superseded tasks with a link.

**分流时**先标 `needs triage`，概括目标和困难，只追问缺失的信息。需要示例时标 `needs reproduction`。已复现的故障标 `bug` 和 `confirmed`，重复问题链接原帖，`wontfix` 说明原因。

**[可认领任务](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22)** 写清范围、入手位置和验收方式。获批后将分流标签换成 `ready for PR`，有人认领再分配。两天未提 PR 也未更新进展就解除分配。暂缓时移除 `ready for PR`，已完成或被替代的任务附链接关闭。

Follow the [issue-first policy](CONTRIBUTING.md#issue-first) and its exceptions. Leave PRs already open when the policy took effect under the previous process.

[Report security or privacy concerns privately](SECURITY.md). [安全或隐私问题请私下报告](SECURITY.md#简体中文)。

- Check that the linked issue has `ready for PR`, the work is assigned to the author and the change fits the approved scope. A `confirmed` bug still needs agreement on the fix.
- Ask for a reproducer when the only evidence is a code reading. Check that the author verified the change, including any AI-generated code.
- If a contributor already has two other PRs awaiting review, ask them to finish one first unless a maintainer approved an exception.

### Automatic closures

The workflow explains missing or ineligible issues before closing the PR. Check the proposed scope and the two-PR limit manually. For a typo, a broken link or internal maintainer housekeeping, add `issue-exempt` to the PR and reopen it. A claim in the PR description cannot grant an exemption.

## Block On

- **Architecture layering**: Imports under `src/roller/` must flow downward across the 7 layers in [CONTRIBUTING.md](CONTRIBUTING.md) (`models/redaction/option_specs` → `execution/sandbox` → `wire/capture` → `harnesses` → `benches` → `actf/sft/hf/importer/viewer` → `collector/cli`).
- **Redaction & HF export** (`src/roller/hf_redaction.py`, `src/roller/redaction.py`, `src/roller/hf_dataset.py`):
  - Block leaks of collector credentials, tokens, endpoints, proxies, or internal hosts, and reject any inclusion of `runs/`.
  - Never strip benchmark task fixtures (intentional fake keys, test emails/IPs); fix redaction gaps in export rules, not ad-hoc scripts.
- **CLI, run-lock & `--resume`**:
  - Declare every new `roller collect` flag as an `OptionSpec` (mapped to YAML or in `COLLECT_ONLY_FLAGS`).
  - Put sample-affecting settings into `src/roller/run_lock.py` without changing existing runs' locks when unset; keep `--resume` compatible across patch releases.
- **Minimal code & honest docs**:
  - Flag defensive bloat, duplicated helpers, or redundant CI gates.
  - Commands in README/docs must work on the released version (or state git install pre-release). For behaviour changes, check [CHANGELOG.md](CHANGELOG.md) and handbook updates under the [translation policy](docs/site/README.md).

## Human Approval Required

- `.github/workflows/`, `scripts/prebuilt_images.py`, `docker/`, `src/roller/hf_redaction.py`, `src/roller/redaction.py`, `src/roller/run_lock.py`, and all external-contributor PRs.

## Scope & Output Format

- Skip `unused/`, `assets/`, and `uv.lock`.
- Cite exact `path:line` (no guessed files), group findings by issue class, and tag `Important` vs `Pre-existing`.
- End with issue count (or explicit `No issues`) and unverified scope (e.g., real container/Harness runs).
