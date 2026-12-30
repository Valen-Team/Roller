# Contributing to Roller

**Start with an [issue](https://github.com/Valen-Team/Roller/issues).** Wait for a maintainer to mark it `ready for PR` and assign the work to you before opening a pull request. This applies to new PRs. PRs already open when this policy takes effect continue under the previous process.

Report security or privacy vulnerabilities [privately](SECURITY.md). Keep them out of public issues and PRs.

## Getting started as a contributor

### Where to go

- Defects and feature requests go to [Issues](https://github.com/Valen-Team/Roller/issues), so they stay searchable.
- Longer questions, including "how would I add X", and design ideas go to [Discussions](https://github.com/Valen-Team/Roller/discussions): [Q&A](https://github.com/Valen-Team/Roller/discussions/categories/q-a) for how something works, [Ideas](https://github.com/Valen-Team/Roller/discussions/categories/ideas) for a direction you would like to talk through before writing code.
- Real-time conversation happens on [Discord](https://discord.gg/TcVX8ks7bw).
- The [roadmap](https://github.com/Valen-Team/Roller/issues/201) lists what the next release is working towards.
- Starter tasks carry the [`good first issue`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/Valen-Team/Roller/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) labels. Each one states the goal, where to look in the code and when it is done.

### Issue first

1. **Search first.** Add evidence to an existing issue if it covers the same problem. For a new bug report, include the version, minimal steps and sample input, expected and actual results, who is affected and a redacted example of the failure. If you only suspect a problem from reading the code, use the change proposal form and ask for help reproducing it.
2. **Agree on the scope.** A maintainer verifies the bug or reviews the use case and decides which change to accept. This includes new features, Harnesses, benchmarks, performance improvements, refactors and test-only changes.
3. **Claim the work.** Once the issue is marked `ready for PR`, comment with the part you want to take and wait for assignment. If you already claimed a `good first issue`, use that issue. After two days without a PR or an update from the assignee, the work is open to others again.
4. **Open one focused PR.** Link the approved issue with `Closes #123`. Use `Refs #123` for an agreed part of a larger issue. Keep at most **two PRs awaiting review** at a time unless a maintainer agrees to more.

| Issue label | What happens next |
| --- | --- |
| `needs triage` | A maintainer reviews the report or proposal. |
| `needs reproduction` | Add a minimal example, failing test or redacted output. |
| `confirmed` | A maintainer verified the bug. Wait for agreement on the fix. |
| `ready for PR` | A maintainer approved the scope. You can claim the work. |
| `duplicate` or `wontfix` | Follow the linked issue or the maintainer's decision. |

GitHub Actions checks open PRs when the Tests workflow is requested and on a 15-minute schedule. Each PR description must link to an open issue in this repository marked `ready for PR` and assigned to the PR author. If none qualifies, the bot explains why and closes the PR. After approval, update the description and reopen the same PR.

Dependabot updates are exempt. For a typo, broken link or internal maintainer task, explain the exception and ask a maintainer to add `issue-exempt` to the PR before reopening it.

### AI-assisted contributions

AI tools are welcome. Read and understand every line you submit, reproduce the problem yourself and explain how you verified the fix. You are responsible for the entire change. Keep speculative safeguards, unrelated refactors and unnecessary abstractions out of the PR.

### What to expect from maintainers

Maintainers give a first response to every new issue, discussion and pull request within 24 hours. They review small PRs that follow this process and pass CI within 2 days. Accepted changes ship in the next release.

### Credit

The notes of every release name the contributors whose pull requests it includes, and the [Contributors](README.md#contributors) table in the README is updated with each release.

### Contributions that need no knowledge of the core

Three kinds of contribution follow a written contract and leave the rest of Roller untouched:

- A Harness, which runs another agent: [Adding a Harness](#adding-a-harness), starting from `tests/fixture_harness.py` and `tests/fixture_actf.py`.
- A bench adapter, which turns a benchmark into task rows: [Adding a Bench adapter](#adding-a-bench-adapter), starting from `tests/fixture_bench.py`.
- A sandbox provider, which runs a Harness in a remote environment: [Adding a sandbox provider](#adding-a-sandbox-provider), starting from `tests/fixture_sandbox.py`.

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

1. **Data, lock, storage & registries**: `models`, `tasks`, `bundles`, `storage`, `artifacts`, `run_lock`, `redaction`, `option_specs`, `sample_metadata`, `thinking`, `thinking_capabilities`, `harness_registry`, `usage`, `version`
2. **Execution backends**: `docker_runtime`, `execution`, `cleanup`, `image_build`, `sandbox`, `sandbox_e2b`, `sandbox_files`
3. **Wire proxy & protocol capture**: `wire_trace`, `wire_transforms`, `sandbox_wire`, `capture*`, `*_capture`, `messages_bridge`, `responses_bridge`, `token_ids`, `blobs`, `model_protocols`
4. **Harnesses**: `harnesses/*`, `stirrup_agent` (declaring their own `CLI_OPTIONS`, `configure` and `run_settings`, which `harness_registry` names, and invoking ACTF/usage converters through it)
5. **Benches**: `benches/*` (translating YAML configs directly into structured `OptionSpec` namespaces)
6. **Traces, exports, import & Viewer**: `actf/*`, `sft*`, `compaction_*`, `xtuner_dataset`, `atif`, `hf_dataset`, `hf_redaction`, `integrity`, `importer`, `run_outputs`, `token_dataset`, `viewer/*`
7. **Orchestration & CLI**: `collector`, `sample_lifecycle`, `conversation`, `cli/*`, `roller/__init__`

## Adding a Harness

A Harness adapter runs one agent for one `RunRequest` and leaves two files: the agent's native trace and an ACTF trajectory converted from it. The collector does the rest: retries, the sample directory, SFT export, resume and the run summary.

Start from the fixture Harness, the smallest adapter that meets this contract. `tests/fixture_harness.py` runs the agent in a Docker container, one `docker exec` per message, and `tests/fixture_actf.py` converts the agent's journal to ACTF and usage. Their `CHANGE` comments mark where your agent differs. `tests/test_fixtures.py` runs the fixture through collection, bench grading and the report with a fake Docker runtime:

```bash
sed -e 's/fixture/myagent/g' -e 's/Fixture/MyAgent/g' tests/fixture_harness.py > src/roller/harnesses/myagent.py
sed -e 's/fixture/myagent/g' -e 's/Fixture/MyAgent/g' tests/fixture_actf.py > src/roller/actf/myagent.py
python -m pytest tests/test_fixtures.py
```

The fixture leaves out task input files, the `results/` output directory and the `provenance` block, described under [Run lifecycle](#run-lifecycle). An agent that a runner script can drive gets them from `BridgeHarness` and `BridgeSession` in `src/roller/harnesses/bridge.py`, which also record the model traffic. Pi, Hermes, OpenCode, DeepSeek and Stirrup subclass them; `src/roller/harnesses/pi.py` only sets the class attributes and overrides `harness_environment`, `turn_options`, `convert_trace`, `extract_usage`, `version_fields` and `settings`.

1. Add the adapter module under `src/roller/harnesses/` with a frozen config dataclass, the Harness class, a `CLI_OPTIONS` tuple of `OptionSpec`s, each with a `yaml_key`, and the two functions `roller collect` calls, `configure` and `run_settings`, described under [Registration](#registration). A Harness that runs benches subclasses `InteractiveHarness`, as described under [Bench grading](#bench-grading).
2. Add the converter and usage extractor in `src/roller/actf/<name>.py`.
3. Add one `HarnessCapabilities` entry to `HARNESSES` in `src/roller/harness_registry.py`, keyed by the `--harness` value. `roller collect` and bench run configurations take everything else from it.
4. Add the name to the `harness` enums of `schemas/task.schema.json` and `schemas/bench-run.schema.json`; `tests/test_examples.py` fails until both list every registered Harness.
5. Add `docker/<name>/Dockerfile` and its image to `scripts/prebuilt_images.py`.
6. Test with a fake runtime so the suite needs neither Docker nor a model: `HostRuntime` in `tests/test_fixtures.py` and `FakeRuntime` in `tests/test_pi.py` replace `DockerRuntime.run`, the process boundary in `src/roller/docker_runtime.py`. `test_harness_fixture_runs_through_roller_collect` there registers the fixture for one test with `patch.dict(HARNESSES, ...)` and runs `roller collect` end to end.

### Run lifecycle

For every attempt the collector builds a Harness as `harness(config, worker_slot)`, from the class and the config of [Registration](#registration), calls `run(request, output_dir, attempt)` and finalizes the sample from the `HarnessResult`. A result that is not `ok` is retried up to `--retries` times in the same `output_dir`, so name per-attempt files after `attempt`. An exception raised by `run` is recorded as an `error` result.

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

### Registration

The registry entry names its functions and classes as `module:attribute` strings, which Roller imports when it first uses them, so `roller.harness_registry` never imports an adapter and the layer order holds.

| `HarnessCapabilities` field | Needed | Role |
| --- | --- | --- |
| `label` | yes | The name in error messages, and the title of the Harness's help group unless `title` is set |
| `harness` | yes | `module:Class` of the Harness |
| `configure` | yes | `module:function` called as `configure(args, inputs)` for a selected Harness; returns its config |
| `run_settings` | yes | `module:function` called as `run_settings(args, config, inputs)`; returns the settings recorded in `info.json` and the run lock, so that `--resume` refuses to mix samples collected with different settings |
| `default_image` | yes | `module:CONSTANT` of the pinned image; `ROLLER_<NAME>_IMAGE`, `--docker-image` and `--<name>-image` override it |
| `cli_options` | no | `module:CLI_OPTIONS`, listed in the Harness's own help group of `roller collect` and mapped to `harness.extra` in bench run configurations |
| `trace_converter` | yes | `module:function` that writes ACTF from the native trace and returns it |
| `usage_extractor` | yes | `module:function` that returns the usage totals from the native trace |
| `title` | no | The help group title, when it differs from `label` |
| `api_flag` | no | The prefix of `--<api_flag>-api-base` and `--<api_flag>-api-key-env`; the Harness name by default |
| `base_url_env`, `api_key_env` | no | The host variables the API base and key default to; `OPENAI_BASE_URL` and `OPENAI_API_KEY` by default. An empty `api_key_env` means the Harness takes neither flag |
| `api_protocol` | no | The `model.api_protocol` a bench run configuration may name |
| `capture_reader`, `capture_reader_kwargs` | with `--capture-calls` | Reads native evidence for Call capture, as `roller.bridge_capture:read_bridge_native` does for bridge Harnesses |
| `compaction_mode` | no | How the SFT export finds context compaction in the trace; `request` by default |
| `allows_raw_only_actf` | no | Accept an `ok` sample whose ACTF conversion is recorded as unavailable |
| `attach_images` | no | The agent accepts `files.attach_images` on a user message |
| `chat_completions`, `cache_trace` | no | The path `--token-ids` records under the API base, and whether a cache trace is required |

`inputs` is a `HarnessInputs` from `roller.harness_registry`: the image, the API base and key variable Roller resolved for the Harness from `--api-base`, `--<api_flag>-api-base` and the environment, the container user, whether the run uses a remote sandbox, the requests, the `--harness` override, the `--thinking-capabilities` profile, and, for `run_settings`, the sandbox run. The config needs these fields, which `roller collect` reads or replaces:

| Config field | Role |
| --- | --- |
| `docker_image`, `workspace_container_path`, `preflight_image_digest` | Replaced for each task: the task's own image, its workspace, and the image ID the preflight saw |
| `pass_env` | Host variables passed into the container; checked before the first rollout |
| `api_key_env` | The host variable holding the API key, checked before the first rollout unless the entry's `api_key_env` is empty |
| `sandbox_run` | Optional. Set for a remote sandbox |

### CLI wiring

`roller collect` takes the `--harness` choice, the Harness's help group, `--<name>-image`, `--<api_flag>-api-base` and `--<api_flag>-api-key-env`, the image and API defaults, the config, the run lock settings and the Harness class from the registry entry, and bench run configurations take `harness.id`, `harness.extra` and `model.api_protocol` from it. What is left to name by hand:

| File | What to add |
| --- | --- |
| `schemas/task.schema.json`, `schemas/bench-run.schema.json` | The name in the `harness` enums |
| `src/roller/cli/preflight.py` | Only for a Harness that runs in a remote sandbox: its name where `resolve_tasks_and_requests` lists the Harnesses a remote sandbox supports |

`tests/test_bench_run_config.py` fails while a `roller collect` flag is neither mapped to a YAML key nor collect-only, and `tests/test_examples.py` fails while a schema's enum differs from `HARNESSES`.

### Interactive sessions

`Harness.run` is enough for a task list whose messages the Harness sends itself. Subclass `InteractiveHarness` instead when the Harness should run benches or take part in tasks with a `user_simulator`: `ConversationManager` in `src/roller/conversation.py` then opens one session for the agent and one for the simulator through `create_session`, and alternates `send` on them until the simulator stops. An `InteractiveSession` implements `start`, `send` (one user message in, a `TurnResult` with the visible reply out) and `finish`, which returns the same `HarnessResult` as `run`. `reset` is optional and starts a fresh conversation in the same workspace; bridge Harnesses that set `supports_reset` call it for a message with `new_session: true`.

### Bench grading

`roller collect --bench` wraps the Harness in `GradedHarness` from `src/roller/benches/grading.py`. It drives the session itself and runs the bench's grader after the last turn and before `finish`, while the container is still up. Only an `InteractiveHarness` can be wrapped: with any other Harness the run stops at its first sample with `bench grading requires an interactive harness`. The grader reads these from the session:

| Attribute | Role |
| --- | --- |
| `container`, `container_started` | The container the grader runs in, and whether it is up; without one the sample gets no score |
| `harness.runtime` | The `DockerRuntime` the grader's commands go through |
| `harness.config.workspace_container_path` | The directory the grader runs in and receives as `workspace_path` |
| `transcript_container_path` | Optional. The native trace the grader receives as `transcript`, unless the bench sets `GradeSpec.transcript_path` |

The grader runs with the `python3` of the container's image.

## Adding a Bench adapter

An adapter translates: it reads a checked-out benchmark under `--bench-root` and returns ordinary `roller.task/v1` rows, each carrying its scorer in a `bench` block. The collect path is unchanged, and the adapter never starts a container.

Start from `tests/fixture_bench.py`, the smallest adapter that meets this contract; its `CHANGE` comments mark where your bench differs. `tests/test_fixtures.py` loads a synthetic bench root with it, collects the rows with the fixture Harness, grades them and builds the report:

```bash
sed -e 's/fixture-bench/mybench/g' -e 's/FixtureBench/MyBench/g' tests/fixture_bench.py > src/roller/benches/mybench.py
python -m pytest tests/test_fixtures.py
```

1. Subclass `BenchAdapter` from `src/roller/benches/base.py` in a module under `src/roller/benches/`.
2. Add an instance to the tuple that builds `BENCHES` in `src/roller/benches/__init__.py`, and export the class from `__all__` there.
3. Test `load` against a small synthetic root so the suite needs neither Docker nor network access, as `tests/test_fixtures.py` does for the fixture.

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

The grader runs in the task's container with the image's `python3`, after the agent's last turn and before teardown, so it can read the workspace the agent just wrote. A grader that must run on the collector instead copies its inputs out with `GradeSpec.collector_files`, and an answer key is staged from the host with `GradeSpec.stage` rather than shipped in the task's own seed files.

## Adding a sandbox provider

A sandbox provider runs a Harness in a remote environment instead of a local Docker container. `e2b` ships in `src/roller/sandbox_e2b.py` behind the `e2b` extra; any other provider is a separate package that implements the protocols in `src/roller/sandbox.py` and registers a factory under the `roller.sandbox_providers` entry point, so Roller itself needs no change.

```toml
[project.entry-points."roller.sandbox_providers"]
myprovider = "my_provider:MyProvider"
```

Roller loads that entry point and calls it with no arguments. `--sandbox-provider myprovider --sandbox-template NAME` select the provider and the template it runs in, `roller doctor` lists the providers installed next to Roller, and the template installs the same Roller version because `roller.sandbox_wire` runs inside it.

Start from `tests/fixture_sandbox.py`, the smallest provider: it keeps a box's files in memory and runs nothing, and each `CHANGE` comment marks a call to your provider's API. `tests/test_fixtures.py` drives it through `SandboxRun`, which records each instance so that a stopped run can release it:

```bash
sed 's/Fixture/My/g' tests/fixture_sandbox.py > ../my-provider/my_provider.py
python -m pytest tests/test_fixtures.py -k sandbox
```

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

- Follow the [issue-first process](#issue-first). Keep a pull request to one change. Describe the problem, the change and how you verified it.
- Keep module imports flowing downward through the seven architecture layers above.
- Add or update tests for behaviour you change.
- When behaviour changes, update the [handbook](docs/site/README.md) in the same PR and both READMEs when affected. Follow the handbook's translation policy.
- A new `roller collect` option is declared as an `OptionSpec` (in `src/roller/option_specs.py`, the Harness module's `CLI_OPTIONS`, or the Bench adapter's `cli_options`) and mapped to a YAML key or listed in `COLLECT_ONLY_FLAGS`. A test fails otherwise.
- A setting that changes what a sample contains belongs in the run lock, so that `--resume` refuses to mix samples collected with different settings. A new option must leave the lock of existing runs unchanged when it is not used.
- A run resumes under every patch release of the minor series that created it, so one run can hold samples collected by several patch releases. A change to the SFT projection fits a patch release, because Resume rewrites `trace_SFT.json` from the trace. A change after which new samples no longer belong with those an earlier release of the series collected waits for the next minor release.
- Commit subjects follow the `type(scope): summary` form used in the history, for example `fix(openclaw): turn off heartbeat polls during a rollout`.
- Add a line to the Unreleased section of [CHANGELOG.md](CHANGELOG.md) for a change users will notice.

## Documentation

The handbook is published at [valen-team.github.io/roller](https://valen-team.github.io/roller/). Edit its [source in this repository](docs/site/README.md).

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
