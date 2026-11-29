# OpenCode runtime for remote collection

Use a prebuilt Linux sandbox that can write under `/roller` and run commands
with Bash, tar and Python 3.10 or later. Install the Roller version the
collector runs in the sandbox (for example `python3 -m pip install roller-agent==0.8.0`),
so the provider can stage task files and Roller can start its wire recorder
there. Install the pinned OpenCode CLI and its plugin dependencies using the
Docker build scripts from a Roller checkout:

```sh
python3 docker/opencode/install.py 1.19.6 https://registry.npmjs.org
python3 docker/opencode/prepare.py 1.19.6 https://registry.npmjs.org
opencode --version
```

Run these commands when building the template, with write access to
`/usr/local/bin` and `/opt`. The second script populates
`/opt/roller-opencode-deps`. Roller copies its Python runner and journal plugin
into the sandbox for each task and checks the installed OpenCode version.
The [Dockerfile](Dockerfile) lists the native tool dependencies to include
in the template.

On the collector, with the same Roller version, configure the provider and
model credentials in the environment. For E2B, install the `e2b` extra in
Python 3.11 or later and set `E2B_API_KEY`. Use copy mode
(`files.input_mode: copy`) for explicit task inputs.

```sh
roller collect --tasks tasks.jsonl --harness opencode --model "$MODEL" \
  --opencode-api-base "$MODEL_API_BASE" \
  --sandbox-provider e2b --sandbox-template "$SANDBOX_TEMPLATE"
```

Roller downloads the native journal, ACTF trajectory and task outputs.
The sandbox must be able to reach the model endpoint, directly or through
the provider's HTTP route. To capture model requests and responses, add
`--wire-trace full --capture-calls`. For `--token-ids`, use a Chat Completions
endpoint that returns token IDs and is also reachable from the collector
for its logprobs check.
