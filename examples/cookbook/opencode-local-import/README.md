# Import a local OpenCode session

Generate an OpenCode SQLite database with one synthetic session. Import the
session into Roller, repeat the import, and export the trajectory as ATIF.

Use Python 3.10 or later. Once Roller is installed, the example runs offline
without OpenCode, Docker, a model endpoint, or credentials.

## Generate the database

Install Roller 0.8.0 or later from PyPI in a virtual environment. The
generator script lives in the Roller repository, so clone it as well and run
the commands below from its root:

```bash
git clone https://github.com/Valen-Team/Roller.git
cd Roller
python3 -m venv .venv
source .venv/bin/activate
python -m pip install roller-agent
```

Create a scratch directory and generate its `opencode.db`.

```bash
scratch_dir="$(mktemp -d)"
python examples/cookbook/opencode-local-import/generate_db.py "$scratch_dir"
```

The database holds a user message, "Hi", and an assistant reply, "Hello".
The reply uses `demo-model` as its model ID.

## Preview and import the session

Pass the database path to preview the import.

```bash
roller import --dry-run --harness opencode "$scratch_dir/opencode.db"
```

The dry run lists one session under `opencode-demo` and writes no run files.

Import the session into a named run in the scratch directory.

```bash
roller import --harness opencode --output "$scratch_dir/runs" \
  --run-name opencode-local "$scratch_dir/opencode.db"
```

Roller prints four lines. The `<scratch_dir>` placeholder is your temporary directory path.

```text
Imported 1 new, updated 0, unchanged 0, empty 0, failed 0
Skipped 0 subagent sessions
1 samples have an SFT record
Run: <scratch_dir>/runs/opencode-local
```

Repeat the same command to check that Roller skips the unchanged session.

```bash
roller import --harness opencode --output "$scratch_dir/runs" \
  --run-name opencode-local "$scratch_dir/opencode.db"
```

```text
Imported 0 new, updated 0, unchanged 1, empty 0, failed 0
Skipped 0 subagent sessions
1 samples have an SFT record
Run: <scratch_dir>/runs/opencode-local
```

## Inspect and export the traces

The run contains one sample. List its native trace and ACTF trajectory.

```bash
run_dir="$scratch_dir/runs/opencode-local"
sample_dir="$run_dir/samples/demo-model/00000001_demo-session"
ls "$sample_dir/trace.jsonl" "$sample_dir/trace_ACTF.json"
```

Run `roller view "$run_dir"` to browse the run in the Viewer.

Export the sample as ATIF.

```bash
roller export --format atif "$run_dir"
```

Roller reports `Exported 1 ATIF trajectories` and writes
`atif/demo-model/00000001_demo-session/trajectory.json` under the run directory.
