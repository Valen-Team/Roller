# Import a local Pi session

[简体中文](README_zh-CN.md)

Import a Pi v3 session, open its selected branch in the Viewer, and export
verified SFT. Then import the same session without its captured Calls to see
why a viewable trajectory is not always a training sample.

Use Python 3.10 or later and Roller 0.8.0 or later. Run the commands from the
root of the Roller checkout, with `roller` on your PATH. Once Roller and this
checkout are available, the walkthrough runs offline. It does not require Pi,
Node.js, Docker, a model endpoint, or an API key.

## 1. Import and inspect the fixture

The [fixture](fixtures/session.jsonl) is a synthetic Pi v3 session. Its selected
branch asks the assistant to read `note.txt` and includes a `read` call, a tool
result, and the reply `Bring a map.` A sibling reply is stored in the same file.
The final metadata entry points back to the branch with the tool call.

The adjacent [Calls fixture](fixtures/session.jsonl.calls.jsonl) contains two
matching synthetic Chat Completions requests and responses in
`roller.call/v1` format. These are input files, not something that
`roller import` generates. No tool or model runs during import.

```bash
scratch_dir="$(mktemp -d)"
session_file=examples/cookbook/pi-local-import/fixtures/session.jsonl

roller import --harness pi --dry-run "$session_file"
roller import --harness pi "$session_file" \
  --output "$scratch_dir/runs" --run-name pi-with-calls

with_calls_run="$scratch_dir/runs/pi-with-calls"
sample_dir="$with_calls_run/samples/pi-demo-model/00000001_pi-demo-session"
cmp "$session_file" "$sample_dir/trace.jsonl"
```

The dry run lists one session under `pi-demo` and writes nothing. The import
reports one new sample with an SFT record. `cmp` is silent because the raw
files match, including the sibling reply.

```bash
roller view "$with_calls_run"
```

Open the printed URL. In the task list, click **pi-demo-model** under
**Pi local import demo**. Expand step 1 to see the `read` call and its result.
Step 2 shows `Bring a map.` The sibling reply is absent. This is the selected
branch's original history, not Pi's compaction-aware UI. Stop the Viewer with
Ctrl+C before continuing in the same terminal.

## 2. Export the verified SFT segments

```bash
roller export --format sft "$with_calls_run" --output "$scratch_dir/sft-with-calls"
wc -l "$scratch_dir/sft-with-calls/sft_segments.jsonl"
```

The export reports two records in `sft_segments.jsonl`. Only the current
assistant reply is the target in each segment, as marked by
`target_start_index`. The second segment contains the earlier call and the
tool result as input to the final reply. The legacy `sft.jsonl` contains zero
records because it cannot carry that mask.

For your own Pi session, place the separately captured
`roller.call/v1` evidence next to the source as `<session>.jsonl.calls.jsonl`
before importing. Roller matches saved assistant response IDs and checks the
replayed messages, tools, and replies against the captured Calls. The
verified path covers text Chat Completions with ordinary function tools.
Missing evidence or a mismatch makes SFT unavailable.

## 3. Import the same session without Calls

Copy just the native session to a new directory, leaving the original fixture
and its evidence intact.

```bash
mkdir "$scratch_dir/no-calls"
cp "$session_file" "$scratch_dir/no-calls/session.jsonl"
roller import --harness pi "$scratch_dir/no-calls/session.jsonl" \
  --output "$scratch_dir/runs" --run-name pi-without-calls

without_calls_run="$scratch_dir/runs/pi-without-calls"
roller export --format sft "$without_calls_run" --output "$scratch_dir/sft-without-calls"
roller view "$without_calls_run"
```

The import still creates one sample, and the same conversation and tool
result remain viewable. Select **pi-demo-model** again. If the Inspector pane
is hidden, click **Inspector** above the steps. In the **Overview** tab,
**SFT unavailable** reports
`missing captured Pi model Calls for per-call verification`.

The export reports zero records and drops one sample as
`conversion_unavailable`. It does not create `sft_segments.jsonl` for this run.
