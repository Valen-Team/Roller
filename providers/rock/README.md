# Alibaba ROCK for Roller

This plugin registers `rock` with Roller's `roller.sandbox_providers` entry point.
It uses the [native ROCK sandbox API](https://github.com/alibaba/ROCK/blob/master/rock/admin/entrypoints/sandbox_api.py)
and needs no ROCK SDK or Docker daemon on the collector.

## Install

From the root of this Roller checkout, install both packages into the same
Python 3.10+ environment.

```bash
python -m pip install -e . -e ./providers/rock
roller doctor
```

Look for `rock (roller_rock:RockProvider)` under `Sandbox providers`.
The plugin is installed separately from the main Roller wheel.

## Configure the collector

| Setting | Meaning |
| --- | --- |
| `ROCK_BASE_URL` | Required gateway URL, without the `/apis/envs/sandbox/v1` suffix. Use HTTPS for remote gateways. |
| `ROCK_API_KEY` | Optional gateway credential sent in `X-API-Key`. |
| `ROCK_DEFAULT_CLUSTER` | Optional `X-Cluster` value, default `default`. |
| `--sandbox-template` | Linux image accessible to the ROCK workers, including its immutable `@sha256:` digest. |

Use the digest reported by your registry after pushing the image. ROCK's
status API may return just the supplied image name, so a mutable tag alone
cannot identify the environment for `--resume`. Roller records the digest
as `sandbox_version`. For `--resume`, keep the original gateway and cluster.
Roller checks them before removing leftover sandboxes. If a start response
was lost and the sandbox is still missing, retry `--resume` after the startup
timeout to finish cleanup.

The image needs `python3` (3.10+), the same Roller version as the collector
installed for that interpreter, Bash, standard Linux utilities including `tar`,
and write access to `/tmp` and `/roller`. Install the Harness runtime as
well, such as `codex` on `PATH` for the example below. The gateway must
support `start_async`, `get_status`, `execute`, `upload`, `stop` and `delete`.

## Model access

For Codex, OpenCode and DeepSeek, the sandbox must reach the model endpoint
and receives the model key. Use trusted workers and images. The ROCK gateway
key stays on the collector. Stirrup makes its model calls on the collector.

For Claude Code, pass `--wire-trace off` and set `--claude-api-base` to an
Anthropic Messages endpoint reachable from the sandbox. The default recorder
listens on the collector's loopback interface and this plugin does not relay
HTTP to the collector. Claude Code options that require the recorder, including
call capture, Chat Completions conversion and token IDs, are unavailable.

## Collect one Codex task

Set `OPENAI_API_KEY` and, if required, `ROCK_API_KEY` in your shell. Replace
the gateway, image, model and endpoint placeholders with your own values.

```bash
export ROCK_BASE_URL=https://rock.example
export ROCK_IMAGE='registry.example/roller-codex@sha256:<64 hex digits>'
export MODEL=my-model
export MODEL_API_BASE=https://model.example/v1

roller collect \
  --tasks examples/cookbook/remote-sandbox-codex-opencode/tasks.jsonl \
  --harness codex --model "$MODEL" --codex-api-base "$MODEL_API_BASE" \
  --sandbox-provider rock --sandbox-template "$ROCK_IMAGE" \
  --output runs --run-name rock-codex
```

Append `--dry-run` to inspect the plan without loading the plugin or contacting
ROCK. The [remote sandbox cookbook](../../examples/cookbook/remote-sandbox-codex-opencode/README.md)
describes the expected output and the OpenCode equivalent. Keep
`files.input_mode` set to `copy` for explicit inputs.

## Tests

Install test dependencies with `python -m pip install -e '.[test]'`.
Run `python -m pytest tests/test_rock_sandbox.py tests/test_rock_integration.py`
to exercise the helpers locally and run the collector against a loopback HTTP
gateway. The integration test simulates an image pull failure and verifies
that the CLI records the image digest and releases the allocation.

To exercise a configured gateway, set
`ROCK_TEST_IMAGE` to a prepared image digest and run
`python -m pytest tests/test_rock_sandbox.py -k live`. This creates one real
sandbox and releases it after the test. No model endpoint is needed.

For a full collection test, use a fresh output directory and a ROCK image
with Codex CLI 0.172.0 and the collector's Roller version installed.

```bash
python scripts/test_codex_sandbox_e2e.py --provider rock \
  --template "$ROCK_IMAGE" --output runs/rock-codex-e2e
```

This starts two real sandboxes and runs a deterministic model fixture in each.
It checks a successful turn and a deliberate 50-second timeout, including
recovered output, traces, captured calls, token IDs, and sandbox deletion.
