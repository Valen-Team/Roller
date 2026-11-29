# One task list for Codex and OpenCode in a remote sandbox

Run the same single-agent task with Codex and with OpenCode in a remote
sandbox instead of a local Docker container, and find the file the agent wrote
and the trajectory Roller recovered.

[`tasks.jsonl`](tasks.jsonl) holds one task. Its input,
[`files/inputs/checklist.txt`](files/inputs/checklist.txt), is copied into the
sandbox (`files.input_mode: copy`, which remote sandboxes need for explicit
inputs). The agent counts the items in its bulleted list and writes the number
to `outputs/item-count.txt`; [`expected/item-count.txt`](expected/item-count.txt)
holds the answer to compare against.

Remote sandboxes run task lists with one agent per task. A task with a
`user_simulator`, a Docker image of its own or a `--bench` is not supported here.

## Install

Codex and OpenCode run in remote sandboxes from the current Roller source; a
PyPI release does not include it yet. Install from a checkout, which also holds
this task list:

```bash
git clone https://github.com/Valen-Team/Roller.git
cd Roller
python -m pip install -e .
```

For E2B, install the `e2b` extra instead, in Python 3.11 or later:
`python -m pip install -e '.[e2b]'`, or without a checkout
`python -m pip install 'roller-agent[e2b] @ git+https://github.com/Valen-Team/Roller.git@main'`.
A provider package registered under the `roller.sandbox_providers` entry point
works the same way; `roller doctor` lists the providers it finds.

## Dry run

A dry run checks the task list and the options and prints the plan. It starts
no Docker container and no sandbox, and needs no E2B credentials. The
collector still requires the model key variable to be set, so a placeholder
works. Run from the repository root:

```bash
export OPENAI_API_KEY=placeholder

roller collect \
  --tasks examples/cookbook/remote-sandbox-codex-opencode/tasks.jsonl \
  --harness codex --model my-model \
  --codex-api-base https://model.example/v1 \
  --sandbox-provider e2b --sandbox-template my-codex-template \
  --dry-run

roller collect \
  --tasks examples/cookbook/remote-sandbox-codex-opencode/tasks.jsonl \
  --harness opencode --model my-model \
  --opencode-api-base https://model.example/v1 \
  --sandbox-provider e2b --sandbox-template my-opencode-template \
  --dry-run
```

Each prints JSON with `"harness"`, `"sandbox_provider": "e2b"`, the template
name, and one plan entry with `"input_mode": "copy"` and
`"output_dir": "outputs"`. `"docker_image"` is `null` because no image is used.

`placeholder`, `my-model`, `https://model.example/v1`, `my-codex-template` and
`my-opencode-template` are placeholders.

## Run against a prepared template

A real collection needs:

| Setting | Codex | OpenCode |
| --- | --- | --- |
| Sandbox template | `codex` on the `PATH` and the same Roller checkout on the template's Python path, as the [Codex note in the README](../../../README.md#capability-matrix) describes | Built as the [OpenCode runtime guide](../../../docker/opencode/README.md) describes |
| Model endpoint | A Responses API base, `--codex-api-base` | A Chat Completions API base, `--opencode-api-base` |
| Model key | `OPENAI_API_KEY`, or the variable `--codex-api-key-env` names | `OPENAI_API_KEY`, or the variable `--opencode-api-key-env` names |
| Provider | `E2B_API_KEY` for `e2b`, or what your provider package reads | same |

The sandbox has to reach the model endpoint, directly or through the
provider's optional `route_http`.

```bash
export OPENAI_API_KEY=...        # your model key
export MODEL=...                 # the served model ID
export MODEL_API_BASE=...        # reachable from the sandbox
export E2B_API_KEY=...           # for --sandbox-provider e2b

roller collect \
  --tasks examples/cookbook/remote-sandbox-codex-opencode/tasks.jsonl \
  --harness codex --model "$MODEL" \
  --codex-api-base "$MODEL_API_BASE" \
  --sandbox-provider e2b --sandbox-template "$CODEX_TEMPLATE" \
  --output runs --run-name remote-codex

roller collect \
  --tasks examples/cookbook/remote-sandbox-codex-opencode/tasks.jsonl \
  --harness opencode --model "$MODEL" \
  --opencode-api-base "$MODEL_API_BASE" \
  --sandbox-provider e2b --sandbox-template "$OPENCODE_TEMPLATE" \
  --output runs --run-name remote-opencode
```

`CODEX_TEMPLATE` and `OPENCODE_TEMPLATE` are the names of your prepared
templates. Add `--wire-trace full --capture-calls` to record the model
requests and responses as well.

## Where the results are

Each run writes one sample:

```text
runs/remote-codex/
├── info.json                         run configuration and summary
└── samples/<model>/00000000_count_checklist_items/
    ├── results/item-count.txt        the file the agent wrote under outputs/
    ├── trace.jsonl                   the native session (Codex) or journal (OpenCode)
    ├── trace_ACTF.json               the trajectory converted from it
    ├── trace_SFT.json                the training record, for an ok sample
    └── info.json                     status, usage, output_collection, provenance
```

The sample's `info.json` records the provider, template and the template
version it ran in under `provenance`. Compare the recovered output with
[`expected/item-count.txt`](expected/item-count.txt), which holds `3`, and
browse the trajectory:

```bash
cat runs/remote-codex/samples/*/00000000_count_checklist_items/results/item-count.txt
roller view runs/remote-codex
```
