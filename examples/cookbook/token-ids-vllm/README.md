# Token ids and logprobs with vLLM

Serve a small open model with vLLM, run three short tasks with Stirrup, and
record the prompt token ids, completion token ids and sampled logprobs of each
Chat Completions call with `--capture-calls --token-ids`. Then join the calls of
each sample into one sequence with `roller export --format tokens`.

Tested with:

- vLLM `0.35.0+cpu` (`vllm-cpu==0.35.0`) on CPU
- `HuggingFaceTB/SmolLM2-135M-Instruct` at revision
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Stirrup `0.2.2`

SmolLM2-135M has no tool-call chat template, so it replies in text and Stirrup
stops at `--stirrup-max-steps 2`. Each task still records two real model calls.
Use a model with tool-call support if you need the agent to call `finish`.

## Setup

Install Roller with the Stirrup extra:

```bash
pip install 'roller-agent[stirrup]'
```

Start vLLM from the tested model revision:

```bash
vllm serve HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --served-model-name HuggingFaceTB/SmolLM2-135M-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 1024 \
  --max-num-seqs 1 --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 161061273 \
  --enforce-eager --logprobs-mode processed_logprobs \
  --enable-auto-tool-choice --tool-call-parser hermes
```

These flags fit a 4 GB CPU host. On a GPU host, remove
`--kv-cache-memory-bytes`, `--max-num-batched-tokens` and `--enforce-eager`.
`--logprobs-mode processed_logprobs` reports logprobs after temperature and
top-p; Roller probes the endpoint and records `"processed"` in the export.

On a small CPU host, vLLM 0.35.0 can run out of memory while compiling its
logprob rank kernel (vLLM issue #73317). The output below was collected after
setting `BLOCK_SIZE` in `vllm/v1/worker/gpu/sample/logprob.py` to `1024` for
CPU; this changes kernel tiling only. GPU hosts do not need this change.

Stirrup uses a Docker container by default. Start Docker, or set
`SANDBOX_PROVIDER` and `SANDBOX_TEMPLATE` to use a registered sandbox provider.

## Run

Run the commands from `examples/cookbook/token-ids-vllm`:

```bash
export MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
export MODEL_BASE=http://127.0.0.1:8000/v1
bash collect.sh --dry-run
bash collect.sh
```

`collect.sh` runs `tasks.jsonl` with `--harness stirrup`, two steps per task, a
256-token output limit, a 2,048-token context, one task at a time and a
180-second timeout. It passes `--capture-calls --token-ids` and writes the run
to `runs/token-ids-vllm`.

The run printed:

```text
Collected 3 trajectories (0 failed).
SFT: 3 included, 0 segmented, 0 excluded. Thinking audit: 0 mismatch; wire 0 unverified, 0 not observable.
Run directory: runs/token-ids-vllm
```

## `token_ids.jsonl`

Each sample has one `token_ids.jsonl` row per model call under
`runs/token-ids-vllm/samples/HuggingFaceTB_SmolLM2-135M-Instruct-b68b303b/`.
The file records the prompt tokens, completion tokens, logprob of each generated
token and the request fields sent to vLLM. Two calls of `01_colour` follow;
array values are shortened with `...`:

```json
{"request_seq":1,"continues":null,"prompt_token_ids":[1,9690,198,2683,359,354,5646,7997,...,1,520,9531,198],"completion_token_ids":[2705,3003,355,7775,355,1895,2380,338,2526,325,...,1222,731,2009,45,2654,2],"logprobs":[-1.6397948265075684,-0.036977142095565796,-8.396195411682129,...,-5.639573574066162,-2.666349172592163,-1.2454562187194824],"finish_reason":"stop","complete":true,"request":{"max_tokens":256,"model":"HuggingFaceTB/SmolLM2-135M-Instruct","tool_choice":"auto","return_token_ids":true,"logprobs":true}}
{"request_seq":2,"continues":1,"prompt_token_ids":[198,1,4093,198,1348,314,260,1596,...,1,520,9531,198],"completion_token_ids":[1348,314,260,1596,1607,30,8765,9199,260,3856,411,8743,253,9199,1763,30,2],"logprobs":[-3.3664584159851074,-0.5501060485839844,-0.22277088463306427,...,-0.0011127954348921776,-0.09673178941011429,-0.2487286776304245],"finish_reason":"stop","complete":true,"request":{"max_tokens":256,"model":"HuggingFaceTB/SmolLM2-135M-Instruct","tool_choice":"auto","return_token_ids":true,"logprobs":true}}
```

The second call sets `continues` to `1`. Its prompt repeats the first call's
prompt and completion, so the row stores only the 26 new prompt tokens. The
first row stores all 96 prompt tokens.

## Export sequences

```bash
roller export runs/token-ids-vllm --format tokens
```

```text
Exported 3 samples as 3 sequences of 529 tokens to runs/token-ids-vllm/tokens/tokens.jsonl
```

`tokens/tokens.jsonl` has one row per sample. Its `sequences` join calls through
`continues`: `token_ids` lists every token once, `generated` is `0` for prompt
tokens and `1` for completion tokens, and `logprobs` is `null` at prompt
positions. The first row, shortened with `...`, is:

```json
{"task_id":"01_colour","model":"HuggingFaceTB/SmolLM2-135M-Instruct","model_label":"HuggingFaceTB/SmolLM2-135M-Instruct","harness":"stirrup","sample":"samples/HuggingFaceTB_SmolLM2-135M-Instruct-b68b303b/00000000_01_colour","sample_index":0,"bench":null,"category":null,"score":null,"score_key":null,"status":"ok","logprobs_mode":"processed","request":{"max_tokens":256,"model":"HuggingFaceTB/SmolLM2-135M-Instruct","tool_choice":"auto","return_token_ids":true,"logprobs":true},"sequences":[{"participant_id":"session:roller-stirrup-0-0cb70ffafe13","request_seqs":[1,2],"finish_reasons":["stop","stop"],"token_ids":[1,9690,198,2683,359,354,5646,7997,...,520,9531,198,2705,3003,355,7775,...,3856,411,8743,253,9199,1763,30,2],"generated":[0,0,0,0,0,0,0,0,...,0,0,0,1,1,1,1,...,0,0,0,0,1,1,1,1],"logprobs":[null,null,null,...,null,null,null,-1.6397948265075684,-0.036977142095565796,...,-0.0011127954348921776,-0.09673178941011429,-0.2487286776304245]}]}
```

The three sequences are:

| Task | Calls | Tokens | Generated tokens |
| --- | --- | --- | --- |
| `01_colour` | 2 | 178 | 56 |
| `02_sum` | 2 | 206 | 80 |
| `03_greeting` | 2 | 145 | 27 |
