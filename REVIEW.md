# Code Review Guidelines

Review diffs for real failures and excess complexity. Ignore style or formatting nits already enforced by `ruff`.

## Issue triage and PR review

Start new reports and proposals at `needs triage`. Use `needs reproduction` when evidence is missing. Mark verified bugs `bug` and `confirmed`. Record the accepted scope on the issue before adding `ready for PR`, then assign the work to the contributor who claims it. Remove outdated status labels as the issue progresses.

Follow the [issue-first policy](CONTRIBUTING.md#issue-first) and its exceptions. Leave PRs already open when the policy took effect under the previous process.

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
