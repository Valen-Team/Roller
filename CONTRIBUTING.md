# Contributing to Roller

Defects and feature requests go to [Issues](https://github.com/Valen-Team/Roller/issues). New Harnesses, new benches, fixes and documentation improvements are welcome as [pull requests](https://github.com/Valen-Team/Roller/pulls).

## Getting started as a contributor

### Where to go

- Defects and feature requests go to [Issues](https://github.com/Valen-Team/Roller/issues), so they stay searchable.
- Longer questions, including "how would I add X", and design ideas go to [Discussions](https://github.com/Valen-Team/Roller/discussions): [Q&A](https://github.com/Valen-Team/Roller/discussions/categories/q-a) for how something works, [Ideas](https://github.com/Valen-Team/Roller/discussions/categories/ideas) for a direction you would like to talk through before writing code.
- Real-time conversation happens on [Discord](https://discord.gg/TcVX8ks7bw).
- The [roadmap](https://github.com/Valen-Team/Roller/issues/201) lists what the next release is working towards.
- Starter tasks carry the [`good first issue`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) labels. Each one states the goal, where to look in the code and when it is done.

### Claiming an issue

Comment on the issue to take it, and a maintainer assigns it to you. If 2 days pass with no pull request and no update on the issue, it is open to others again.

### What to expect from maintainers

Maintainers give a first response to every new issue, discussion and pull request within 24 hours. They review a small pull request that passes CI within 2 days, and it ships in the next release.

### Credit

The notes of every release name the contributors whose pull requests it includes, and the [Contributors](README.md#contributors) table in the README is updated with each release.

### Contributions that need no knowledge of the core

Three kinds of contribution follow a written contract and leave the rest of Roller untouched:

- A Harness, which runs another agent: [Adding a Harness](#adding-a-harness).
- A bench adapter, which turns a benchmark into task rows: [Adding a Bench adapter](#adding-a-bench-adapter).
- A sandbox provider, which runs a Harness in a remote environment: [Adding a sandbox provider](#adding-a-sandbox-provider).

## Development setup

Roller needs Python 3.10 or later. Docker is needed only to run real rollouts, not for the test suite.

```bash
git clone https://github.com/Valen-Team/Roller.git
cd Roller
python -m pip install -e ".[test]"
```

With uv, `uv sync --extra test` creates the environment and `uv run pytest` runs the tests.

## Checks

CI runs the following on every pull request. Run them locally before you push:

```bash
python -m pytest        # unit tests, about two minutes
ruff check              # lint; install with: python -m pip install ruff
ruff format --check     # formatting; drop --check to apply it
```

`pre-commit install` sets up a hook that runs both ruff commands on every commit, using [.pre-commit-config.yaml](.pre-commit-config.yaml).

The tests run on Linux and macOS without Docker or network access. Tests that execute real containers are skipped unless their environment variables are set.

To check a change against a real Harness, build its image as described in the Harness guide and run a small task list with `roller collect`, or one of the acceptance scripts: `scripts/test_multimodal_e2e.py` for image inputs and `scripts/test_subagents_e2e.py` for subagents. Both need a model endpoint and take the API key from an environment variable.

## Where things live

| Area | Location |
| --- | --- |
| Command line & option specs | `src/roller/cli/` (`parser.py`, `collect.py`, `bench.py`, `harness_setup.py`, `preflight.py`, `commands.py`) and `src/roller/option_specs.py` |
| Execution backends | `src/roller/docker_runtime.py`, `src/roller/execution.py`, `src/roller/sandbox.py`, `src/roller/sandbox_e2b.py` |
| Wire proxy & capture | `src/roller/wire_trace.py`, `src/roller/wire_transforms.py`, `src/roller/capture.py`, `src/roller/messages_bridge.py`, `src/roller/responses_bridge.py` |
| Harness adapters | `src/roller/harnesses/` |
| Code that runs inside the containers | `src/roller/assets/` |
| Bench adapters | `src/roller/benches/` |
| ACTF trace converters | `src/roller/actf/` |
| Session import | `src/roller/importer.py` |
| SFT & XTuner export | `src/roller/sft.py`, `src/roller/compaction_sft.py`, `src/roller/compaction_parsers.py`, `src/roller/sft_dataset.py`, `src/roller/xtuner_dataset.py` |
| Hugging Face export & redaction | `src/roller/hf_dataset.py`, `src/roller/hf_redaction.py`, `src/roller/redaction.py` |
| Viewer | `src/roller/viewer/` |
| Documentation | `roller/` and its Chinese counterpart in the [website repository](https://github.com/Valen-Team/valen-team.github.io) |
| Machine-readable schemas | `schemas/` |

## Architecture layering

Modules under `src/roller/` follow a strict seven-layer dependency order (each layer may import only from itself and earlier layers):

1. **Data, lock, storage & registries**: `models`, `tasks`, `bundles`, `storage`, `artifacts`, `run_lock`, `redaction`, `option_specs`, `sample_metadata`, `thinking`, `harness_registry`, `usage`, `version`
2. **Execution backends**: `docker_runtime`, `execution`, `cleanup`, `image_build`, `sandbox`, `sandbox_e2b`, `sandbox_files`
3. **Wire proxy & protocol capture**: `wire_trace`, `wire_transforms`, `sandbox_wire`, `capture*`, `*_capture`, `messages_bridge`, `responses_bridge`, `token_ids`, `blobs`, `model_protocols`
4. **Harnesses**: `harnesses/*`, `stirrup_agent` (declaring their own `CLI_OPTIONS`, invoking ACTF/usage converters through `harness_registry`)
5. **Benches**: `benches/*` (translating YAML configs directly into structured `OptionSpec` namespaces)
6. **Traces, exports, import & Viewer**: `actf/*`, `sft*`, `compaction_*`, `xtuner_dataset`, `atif`, `hf_dataset`, `hf_redaction`, `integrity`, `importer`, `run_outputs`, `token_dataset`, `viewer/*`
7. **Orchestration & CLI**: `collector`, `sample_lifecycle`, `conversation`, `cli/*`, `roller/__init__`

## Adding a Harness

A Harness adapter runs one agent for one `RunRequest` and leaves two files: the agent's native trace and an ACTF trajectory converted from it. The collector does the rest: retries, the sample directory, SFT export, resume and the run summary.

Start from `src/roller/harnesses/pi.py`, the smallest built-in Harness. Like Hermes, OpenCode, DeepSeek and Stirrup it subclasses `BridgeHarness` and `BridgeSession` from `src/roller/harnesses/bridge.py`, which start the container, run the turns through a runner script, record the model traffic and collect the outputs; Pi only sets the class attributes and overrides `harness_environment`, `turn_options`, `convert_trace`, `extract_usage`, `version_fields` and `settings`. A Harness that does not fit that shape implements `Harness.run` from `src/roller/harnesses/base.py` directly, as below.

1. Add the adapter module under `src/roller/harnesses/` with a frozen config dataclass, the `Harness` subclass and a `CLI_OPTIONS` tuple of `OptionSpec`s, each with a `yaml_key`.
2. Add the converter and usage extractor in `src/roller/actf/<name>.py`.
3. Add a `HarnessCapabilities` entry to `HARNESSES` in `src/roller/harness_registry.py`; `HARNESS_NAMES` follows from it and gives `--harness` its choices.
4. Wire the CLI, as listed under [CLI wiring](#cli-wiring).
5. Add `docker/<name>/Dockerfile` and its image to `scripts/prebuilt_images.py`.
6. Test with a fake runtime or a scripted agent so the suite needs neither Docker nor a model, as `tests/test_pi.py` and the documented Harness in `tests/test_collector.py` do.

### Run lifecycle

For every attempt the collector builds a Harness through the factory in `src/roller/cli/collect.py` (the config and the worker slot), calls `run(request, output_dir, attempt)` and finalizes the sample from the `HarnessResult`. A result that is not `ok` is retried up to `--retries` times in the same `output_dir`, so name per-attempt files after `attempt`. An exception raised by `run` is recorded as an `error` result.

| `HarnessResult` field | Contract |
| --- | --- |
| `status` | `ok`, `error` or `timeout`. Stop the agent at `request.timeout_seconds` and still return what it recorded |
| `elapsed_seconds`, `error` | Wall time of the attempt, and a one-line reason with credentials redacted |
| `trace_path` | The native trace, absolute or relative to `output_dir`. The collector copies it to `trace.jsonl`; an `ok` result without one becomes an error |
| `trajectory_path` | The ACTF file, copied to `trace_ACTF.json`. An `ok` result without one becomes an error, unless the registry sets `allows_raw_only_actf` and `metadata["trajectory_conversion"]` says why ACTF is unavailable |
| `usage` | The seven keys of `ZERO_USAGE` in `src/roller/usage.py`; the run summary adds them up |
| `metadata` | Stored as the sample's `runtime`, except `output_collection` and `provenance`, which get their own keys. The collector reads `raw_trace_schema`, `settings.keep_thinking`, `settings.reasoning_effort`, `trajectory_conversion` and `capture.manifest` |

A task with `output_dir` expects its files under `results/`; `collect_outputs` and `output_collection_metadata` in `src/roller/harnesses/container.py` copy and vet them for a Docker Harness, and `build_provenance` there writes the `provenance` block.

### Native trace, ACTF and usage

A Harness module must not import `roller.actf`, which sits in a later layer. It calls `convert_native_trace(name, ...)` and `extract_native_usage(name, ...)` from `roller.harness_registry`, which import the functions named in its registry entry when they are first used. Most converters translate native messages into the message rows `openclaw_events_to_actf` reads and let it build the steps; `src/roller/actf/hermes.py` does this with tool calls, tool results and images.

| `HarnessCapabilities` field | Needed | Role |
| --- | --- | --- |
| `label` | yes | The name in error messages |
| `trace_converter` | yes | `module:function` that writes ACTF from the native trace and returns it |
| `usage_extractor` | yes | `module:function` that returns the usage totals from the native trace |
| `capture_reader`, `capture_reader_kwargs` | with `--capture-calls` | Reads native evidence for Call capture, as `roller.bridge_capture:read_bridge_native` does for bridge Harnesses |
| `compaction_mode` | no | How the SFT export finds context compaction in the trace; `request` by default |
| `allows_raw_only_actf` | no | Accept an `ok` sample whose ACTF conversion is recorded as unavailable |
| `attach_images` | no | The agent accepts `files.attach_images` on a user message |
| `chat_completions`, `cache_trace` | no | The path `--token-ids` records under the API base, and whether a cache trace is required |

The smallest complete Harness and converter:

```python
# src/roller/harnesses/myagent.py
import subprocess
import time
from dataclasses import dataclass

from roller.harness_registry import convert_native_trace, extract_native_usage
from roller.harnesses.base import Harness
from roller.models import HarnessResult


@dataclass(frozen=True)
class MyAgentConfig:
    docker_image: str = "roller-myagent:1.0.0"
    keep_thinking: bool = True


class MyAgentHarness(Harness):
    name = "myagent"

    def __init__(self, config, worker_slot):
        self.config, self.worker_slot = config, worker_slot

    def run(self, request, output_dir, attempt):
        started = time.monotonic()
        trace = output_dir / "rollout" / f"myagent.attempt-{attempt}.jsonl"
        trajectory = output_dir / "rollout" / f"actf.attempt-{attempt}.json"
        trace.parent.mkdir(parents=True, exist_ok=True)
        status, error = "ok", None
        try:
            self.launch(request, trace)
        except subprocess.TimeoutExpired:
            status, error = "timeout", f"task exceeded {request.timeout_seconds}s"
        if not trace.is_file():
            return HarnessResult.error_result(
                error or "no native trace", time.monotonic() - started
            )
        keep_thinking = self.config.keep_thinking
        convert_native_trace(self.name, trace, trajectory, keep_thinking=keep_thinking)
        return HarnessResult(
            status=status,
            error=error,
            elapsed_seconds=time.monotonic() - started,
            usage=extract_native_usage(self.name, trace),
            trace_path=str(trace),
            trajectory_path=str(trajectory),
            metadata={
                "raw_trace_schema": "myagent-events/v1",
                "settings": {"keep_thinking": keep_thinking},
            },
        )

    def launch(self, request, trace):
        """Start the agent on request.task.prompts with request.model, stop it
        after request.timeout_seconds, and write its journal to trace."""
        raise NotImplementedError
```

```python
# src/roller/actf/myagent.py
import json

from roller.actf import openclaw_events_to_actf
from roller.storage import atomic_write_json
from roller.usage import ZERO_USAGE


def read_myagent_events(source):
    lines = source.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def convert_myagent_trace(source, destination, *, keep_thinking=True):
    rows = []
    for event in read_myagent_events(source):
        message = {"role": event["role"], "content": event["content"]}
        if event["role"] == "assistant":
            usage = event.get("usage", {})
            message["content"] = [{"type": "text", "text": event["content"]}]
            message["usage"] = {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
            }
            message["stopReason"] = event.get("finish_reason", "stop")
        rows.append(
            {"type": "message", "timestamp": event["timestamp"], "message": message}
        )
    trajectory = openclaw_events_to_actf(rows, keep_thinking=keep_thinking)
    atomic_write_json(destination, trajectory)
    return trajectory


def extract_myagent_usage(source):
    totals = dict(ZERO_USAGE)
    for event in read_myagent_events(source):
        if event["role"] == "assistant":
            usage = event.get("usage", {})
            totals["request_count"] += 1
            totals["input_tokens"] += usage.get("prompt_tokens", 0)
            totals["output_tokens"] += usage.get("completion_tokens", 0)
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals
```

```python
# src/roller/harness_registry.py, in HARNESSES
"myagent": HarnessCapabilities(
    "My Agent",
    trace_converter="roller.actf.myagent:convert_myagent_trace",
    usage_extractor="roller.actf.myagent:extract_myagent_usage",
),
```

### CLI wiring

Every Harness is listed by name in these places; follow the `pi` entries:

| File | What to add |
| --- | --- |
| `src/roller/harnesses/__init__.py` | The `CLI_OPTIONS` in `HARNESS_CLI_OPTIONS`, the model protocol in `HARNESS_API_PROTOCOL` (checked by `roller bench run`), and the classes in `__all__` |
| `src/roller/cli/parser.py` | The help group in `_HARNESS_GROUP_LABELS`, and the `--<name>-image`, `--<name>-api-base` and `--<name>-api-key-env` overrides for mixed-Harness task files |
| `src/roller/option_specs.py`, `src/roller/benches/run_config.py` | Those three overrides in `COLLECT_ONLY_FLAGS`, and their defaults in the run configuration namespace |
| `src/roller/cli/harness_setup.py` | In `build_harness_setup`: the API base, the API key variable, the `ROLLER_<NAME>_IMAGE` default, the config built from the parsed options, and the reasoning effort check. In `build_harness_configurations`: the settings recorded in `info.json` and in the run lock, so `--resume` refuses to mix samples collected with different settings |
| `src/roller/cli/collect.py` | The class in the `harness_types` factory |
| `schemas/task.schema.json`, `schemas/bench-run.schema.json` | The name in the `harness` enums |

`tests/test_bench_run_config.py` fails while a `roller collect` flag is neither mapped to a YAML key nor in `COLLECT_ONLY_FLAGS`, and `tests/test_examples.py` fails while the task schema's enum differs from `HARNESS_NAMES`.

### Interactive sessions

`Harness.run` is enough for a task list whose messages the Harness sends itself. Subclass `InteractiveHarness` instead when the Harness should take part in tasks with a `user_simulator`: `ConversationManager` in `src/roller/conversation.py` then opens one session for the agent and one for the simulator through `create_session`, and alternates `send` on them until the simulator stops. An `InteractiveSession` implements `start`, `send` (one user message in, a `TurnResult` with the visible reply out) and `finish`, which returns the same `HarnessResult` as `run`. `reset` is optional and starts a fresh conversation in the same workspace; bridge Harnesses that set `supports_reset` call it for a message with `new_session: true`.

## Adding a Bench adapter

An adapter translates: it reads a checked-out benchmark under `--bench-root` and returns ordinary `roller.task/v1` rows, each carrying its scorer in a `bench` block. The collect path is unchanged, and the adapter never starts a container.

1. Subclass `BenchAdapter` from `src/roller/benches/base.py` in a module under `src/roller/benches/`.
2. Add an instance to the tuple that builds `BENCHES` in `src/roller/benches/__init__.py`, and export the class from `__all__` there.
3. Test `load` against a small synthetic root, as the existing adapters do, so the suite needs neither Docker nor network access.

| Member | Needed | Role |
| --- | --- | --- |
| `name` | yes | The `--bench` value, and the `bench.name` of every row; `BENCHES` is keyed by it |
| `description` | no | The one line `roller bench list` prints |
| `variants`, `default_variant` | no | The `--bench-variant` values `roller bench list` prints; `load` rejects a variant it does not offer |
| `cli_options` | no | `OptionSpec`s the bench adds to `roller collect` and to bench run configs |
| `load(root, *, categories, task_ids, variant, timeout_multiplier)` | yes | Return the selected rows; the selection is the adapter's to apply |
| `categories(root)` | no | Defaults to the `bench.category` values of the loaded rows |
| `required_env(binding)` | no | Groups of alternative variable names, one of which must be set before any container starts; defaults to `bench.grade.env` |
| `aggregate(samples)` | no | The report summary; defaults to the mean score over every sample |

The smallest complete adapter:

```python
import json
import math

from roller.benches.base import BenchAdapter, BenchBinding, BenchFormatError, GradeSpec

# Runs inside the task's container after the agent exits, and returns a dict.
GRADER = """\
import os


def grade(transcript, workspace_path):
    answer = os.path.join(workspace_path, "answer.txt")
    return {"overall_score": 1.0 if os.path.exists(answer) else 0.0}
"""


class MyBenchAdapter(BenchAdapter):
    name = "mybench"
    description = "One JSON task per file under tasks/"

    def load(
        self,
        root,
        *,
        categories=None,
        task_ids=None,
        variant=None,
        timeout_multiplier=1.0,
    ):
        if variant is not None:
            raise BenchFormatError(f"{self.name}: this bench has no variants")
        rows = []
        for path in sorted(root.glob("tasks/*.json")):
            task = json.loads(path.read_text(encoding="utf-8"))
            if task_ids and task["id"] not in task_ids:
                continue
            if categories and task.get("category") not in categories:
                continue
            binding = BenchBinding(
                name=self.name,
                category=task.get("category"),
                grade=GradeSpec(code=GRADER, env_names=("MYBENCH_JUDGE_KEY",)),
            )
            rows.append(
                {
                    "schema_version": "roller.task/v1",
                    "id": task["id"],
                    "prompt": task["prompt"],
                    "timeout_seconds": max(
                        1, math.ceil(task["timeout_seconds"] * timeout_multiplier)
                    ),
                    "bench": binding.as_dict(),
                }
            )
        return rows
```

The grader runs before teardown, so it can read the workspace the agent just wrote. A grader that must run on the collector instead copies its inputs out with `GradeSpec.collector_files`, and an answer key is staged from the host with `GradeSpec.stage` rather than shipped in the task's own seed files.

## Adding a sandbox provider

A sandbox provider runs a Harness in a remote environment instead of a local Docker container. `e2b` ships in `src/roller/sandbox_e2b.py` behind the `e2b` extra; any other provider is a separate package that implements the protocols in `src/roller/sandbox.py` and registers a factory under the `roller.sandbox_providers` entry point, so Roller itself needs no change.

```toml
[project.entry-points."roller.sandbox_providers"]
myprovider = "my_provider:MyProvider"
```

Roller loads that entry point and calls it with no arguments. `--sandbox-provider myprovider --sandbox-template NAME` select the provider and the template it runs in, `roller doctor` lists the providers installed next to Roller, and the template installs the same Roller version because `roller.sandbox_wire` runs inside it.

| Interface | Member | Contract |
| --- | --- | --- |
| `SandboxProvider` | `resolve(template)` | The template's stable version. Roller records it as provenance and hands it back to `create` |
| | `create(template, version, *, name, lifetime, timeout, allocated)` | Report the instance ID through `allocated` before waiting for readiness, so a run that is cancelled or crashes can still release it, then return the box. `e2b` resolves the template again before and after starting it, so a rebuilt template cannot serve a run that preflighted the old one |
| | `remove(instance_id)` | Release a recorded instance and tolerate one that is already gone; a resumed run releases its leftovers through it, and so does one that is stopped |
| `Sandbox` | `version` | The version the box was created from; a box that reports another one makes the Harness refuse it |
| | `run(argv, *, cwd, env, timeout)` | Run a command to completion and return a `subprocess.CompletedProcess` |
| | `spawn(argv, *, cwd, env, log_path)` | Start a background process and return an object with `wait(timeout)` and `kill()` |
| | `upload(source, target, *, contents, timeout)` | Copy a host file or directory in; `contents` copies a directory's contents rather than the directory itself |
| | `download(source, target, *, contents, timeout)` | Copy a sandbox file or directory out to the collector |
| | `close()` | Stop the box and everything it started |
| | `route_http(base, key, timeout)` | Optional. Return the relay's sandbox-accessible base URL as a string. Roller pairs it with the key `sandbox-relay`. Without this method, Roller uses the original base URL and key |

## Pull requests

- Keep a pull request to one change. Describe the problem, the change and how you verified it.
- Keep module imports flowing downward through the seven architecture layers above.
- Add or update tests for behaviour you change.
- When behaviour changes, update the handbook in the [website repository](https://github.com/Valen-Team/valen-team.github.io), in `roller/` and `i18n/zh-Hans/docusaurus-plugin-content-docs-roller/current/`, and the two READMEs when they are affected. The English and Chinese pages mirror each other section by section.
- A new `roller collect` option is declared as an `OptionSpec` (in `src/roller/option_specs.py`, the Harness module's `CLI_OPTIONS`, or the Bench adapter's `cli_options`) and mapped to a YAML key or listed in `COLLECT_ONLY_FLAGS`. A test fails otherwise.
- A setting that changes what a sample contains belongs in the run lock, so that `--resume` refuses to mix samples collected with different settings. A new option must leave the lock of existing runs unchanged when it is not used.
- A run resumes under every patch release of the minor series that created it, so one run can hold samples collected by several patch releases. A change to the SFT projection fits a patch release, because Resume rewrites `trace_SFT.json` from the trace. A change after which new samples no longer belong with those an earlier release of the series collected waits for the next minor release.
- Commit subjects follow the `type(scope): summary` form used in the history, for example `fix(openclaw): turn off heartbeat polls during a rollout`.
- Add a line to the Unreleased section of [CHANGELOG.md](CHANGELOG.md) for a change users will notice.

## Documentation

The handbook is published at [valen-team.github.io/roller](https://valen-team.github.io/roller/) and is built with the website. Its source is in the [website repository](https://github.com/Valen-Team/valen-team.github.io).

## Upgrading pinned Harness images

`scripts/prebuilt_images.py` lists the Harness images published to `ghcr.io/valen-team`. The Images workflow builds them on every release tag and can be started by hand. When upgrading a pinned Harness version:

1. Check upstream CLI/SDK compatibility against the adapter in `src/roller/harnesses/` and any container-side bridge in `src/roller/assets/`.
2. Update the `ARG` or package pin in `docker/<harness>/Dockerfile`, the default image constant in `src/roller/harnesses/`, the pinned version in `src/roller/assets/` (if the Harness uses a bridge), matching scripts (`scripts/prepare-*.sh`), benchmark templates (`examples/benchmarks/*.yaml`), `pyproject.toml`/`uv.lock` (for Python SDK extras), and unit tests. `tests/test_prebuilt_images.py` checks that the Dockerfile pin matches the default image tag.
3. Build each changed non-GHCR Dockerfile on `linux/amd64` and run the version check from `scripts/prebuilt_images.py` plus the container-side bridge `--check` probe (where applicable).

## Releasing

1. Smoke-test both non-conflicting optional extra sets in clean virtual environments:
   - `.[test,swebench-pro,vials,zerobench,pdf,e2b]`
   - `.[test,stirrup]` (Python 3.12+)
2. In the release PR, sync `README.md`, `README_zh-CN.md`, and cookbook READMEs (Harness/Benchmark counts, pinned image tags, capability matrix, and removal of any pre-release `git+https://` install notes; PyPI renders `README.md` from the release tag). Prepare the matching English/Chinese handbook updates in `valen-team.github.io` locally and verify with `npm run build`, but hold off on pushing the website until the release tag has finished publishing.
3. In the release PR, add everyone whose pull request was merged since the previous release to the Contributors table in `README.md` and `README_zh-CN.md`, after the people already listed.
4. Set the version in `src/roller/version.py` and refresh `uv.lock` with `uv lock`.
5. In `CHANGELOG.md`, rename the Unreleased section to `## <version> - <date>` and start a new empty Unreleased section. A test fails while the changelog has no section for the package version.
6. End that version section with a `### Contributors` list naming the GitHub account of everyone whose pull request is in the release. The release workflow copies the section into the GitHub release notes.
7. Run `pytest`, `ruff check`, and `ruff format --check`, merge the release PR, then push the tag `v<version>`. The release workflow builds the package, publishes it to PyPI, creates the GitHub release from that changelog section, and runs the Images workflow to publish the updated `ghcr.io/valen-team/roller-*` images.
8. Once the PyPI release and GHCR images are live, push the prepared handbook updates to `valen-team.github.io` so every install and `docker pull` command in the live documentation works immediately.

## Code of conduct

Participation in this project is covered by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Report vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.
