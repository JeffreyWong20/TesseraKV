# TesseraKV implementation guide

This repository implements TesseraKV, which the code calls PageKV:
covariance-weighted KV paging in SGLang, with FA4 prefill, asynchronous index construction, and
CUDA-Graph sparse decode. FlashAssign TF32 accelerates the assignment
step of Lloyd clustering. This guide maps the implementation and explains how
to reproduce the RULER accuracy check for this implementation.

Run the commands below from the **repository root**. The top-level
[README](../../README.md) introduces the method; this
directory documents the implementation in detail.

## Architecture

PageKV integrates through SGLang's attention-backend interface. SGLang owns
request scheduling, model execution, and the canonical KV pool. The model's
projection, FFN, and sampling operations are retained; the PageKV backend adds
query statistics and indexing during prefill, then selects KV entries during
global-attention decode.

```mermaid
flowchart TD
    Client["Client"] --> HTTP["SGLang HTTP request handling and scheduler"]
    Offline["Offline RULER / latency harness"] --> Runner["SGLang model runner"]
    HTTP --> Runner
    Runner --> QKV["Model QKV projection"]
    QKV --> Backend["PageKV attention backend"]
    Backend --> Pool["SGLang canonical KV pool: full K/V retained"]

    Backend --> Prefill["Prefill: FA4 attention"]
    Backend --> Stats["NoPE prefill: accumulate context/question query moments"]
    Stats --> Cov["At layer prefill completion: mixed covariance on foreground stream"]
    Cov --> Index["Background worker + CUDA stream: key transform, FlashAssign, summaries, address table"]
    Pool -. "Snapshot context keys and addresses" .-> Index
    Index -. "Can overlap subsequent layers" .-> Later["Later layers' forward computation"]

    Backend --> Gate["NoPE decode: BF16 batched scoring, FP32 gate, address packing"]
    Index -. "Wait for readiness before indexed decode" .-> Gate
    Gate --> Sparse["Triton sparse attention + merge"]
    Pool -. "Direct reads of selected KV, sinks, and tail" .-> Sparse
    Backend --> SWA["SWA decode: inherited Triton attention"]

    Prefill --> Rest["Model output projection and FFN"]
    Sparse --> Rest
    SWA --> Rest
    Rest --> Next["Next layer; sampling after the final layer"]
    Next --> Later
```

Each request owns separate statistics and indices for each NoPE layer. Query
moments merge across prefill chunks, without retaining all historical queries.
Covariance estimation runs on the foreground path; the subsequent index build
runs asynchronously. The overlap opportunity depends on the remaining forward
work and GPU resource contention, so residual index work must be counted before
decode starts.

For decode, a PageKV-specific CUDA Graph runner captures model execution after
indices are ready and invalidates the graph when the request/index state changes.
Offline RULER and latency tests bypass HTTP handling and scheduling but use the
same attention backend. This release covers a contiguous prefill followed by
decode; incremental multi-turn index updates are outside its scope. See the
code map below for the integration points.

## Core code

| File | Contents |
| --- | --- |
| [reference.py](../../python/sglang/srt/layers/attention/pagekv/reference.py) | `PagingConfig`, streamed query moments, covariance mixing, transformed-key Lloyd clustering, spread correction, CSR page construction, and reference selection. |
| [flash_kmeans.py](../../python/sglang/srt/layers/attention/pagekv/flash_kmeans.py) | Tiled assignment kernel adapted from Flash K-means; TF32 dot products and FP32 accumulation. |
| [kernels.py](../../python/sglang/srt/layers/attention/pagekv/kernels.py) | BF16 batched page scoring, FP32 softmax/GQA reduction, budgeted selection/address packing, split sparse attention, and merge. |
| [pagekv_backend.py](../../python/sglang/srt/layers/attention/pagekv_backend.py) | SGLang integration: context/question boundaries, FA4 prefill, request state, background index worker/stream, and decode dispatch. |
| [pagekv_cuda_graph_runner.py](../../python/sglang/srt/model_executor/runner/pagekv_cuda_graph_runner.py) | Request/index-dependent graph capture, invalidation, and persistent-buffer replay. |
| [test/pagekv](../../test/pagekv) | Kernel comparisons, budget/sink invariants, kernel and graph checks, async lifetime handling, and FA4 prefill checks. |
| [quickstart.py](quickstart.py) | Minimal client that asks a running server a question about a document. |
| [make_ruler_prompts.py](make_ruler_prompts.py) | Builds the RULER prompt file from the public dataset. |
| [ruler_kmeans.py](ruler_kmeans.py) | Greedy generation from the prompt file, protocol validation, resumable results, and scoring with the bundled scorer. |
| [RULER scorer](../../third_party/pagekv_reference/README.md) | Unmodified scorer, with its source hash and license. |

The separate [Quest implementation](../../python/sglang/srt/layers/attention/pagekv/quest.py)
is an optional comparison method; it is not used by the RULER command below.

### Implementation contract

- The budget counts selected **context keys per KV head**. Four sink tokens
  and the question/generated tail are attended outside that budget.
- Logical pages are variable-size clusters with a target average size of 64.
  They differ from the physical KV pool's page size (1 for this adapter).
- The canonical KV cache stays resident. Paging reduces attention reads, not
  allocated KV capacity. Selection produces addresses; sparse attention reads
  the selected entries directly, without a compact intermediate KV tensor.
- Empty clusters are reseeded during Lloyd updates; final empty pages are
  masked during scoring and consume no key budget.
- Index construction runs on a background host worker and CUDA stream. Decode
  waits for readiness. Overlap with later layers does not imply all index cost
  is hidden, or that index construction is host-free.
- FA4 handles prefill; global sparse decode uses custom Triton kernels, and
  sliding-window decode uses the inherited Triton backend.

### Current scope

- Each request is one contiguous prefill followed by decode. Incremental
  multi-turn index updates are not implemented.
- TP, PP and DP must be 1, with FP16 or BF16 MHA/GQA KV storage and a full KV
  pool.
- Radix reuse, overlap scheduling, prefill graphs, mixed chunks, speculative
  decoding, and hybrid SWA KV storage must be disabled.
- Batch-invariant generation is not established; recorded RULER accuracy uses
  BS1.
- Every request needs `pagekv_context_length`, so SGLang's built-in warmup and
  generating health checks cannot run. The server command passes
  `--skip-server-warmup` and sets
  `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`, which makes `/health` report
  only that the server is up. `/health_generate` does not work.

Enable the documented configuration explicitly rather than relying on backend
defaults. For serving, use these overrides with the server command in the
[Quick start](../../README.md#quick-start):

```bash
export SGLANG_PAGEKV_CONFIG='{"budget":512,"kmeans_backend":"flash_tf32","async_index_build":true,"prefill_backend":"fa4"}'
```

The RULER command below selects FlashAssign TF32; the harness enables FA4
prefill and asynchronous indexing automatically.

## Run the RULER evaluation

### Environment and inputs

**Start with [INSTALL.md](INSTALL.md)** for the tested hardware/software matrix,
clean-environment installation commands, import checks, small GPU tests, model
download, and scorer setup. The [pinned dependency snapshot](requirements.txt)
recreates the Python packages used by the experiment. In brief, from the repo
root with `uv` installed:

```bash
uv venv --python 3.11.15 .venv-pagekv
source .venv-pagekv/bin/activate
uv pip sync examples/pagekv_bench/requirements.txt
uv pip check
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
```

This loads SGLang directly from the supplied source tree; do not replace it
with a stock `pip install sglang`. Model weights are an external dependency. Set `MODEL`, `PROMPTS`, and
`SCORING` to the local paths prepared in INSTALL.md, then proceed to
**Generate and score** below.

After preparing the inputs using INSTALL.md, use paths relative to your checkout:

```bash
source .venv-pagekv/bin/activate
export MODEL="$PWD/artifacts/inputs/Muse-Glimmer-30B"
export PROMPTS="$PWD/artifacts/inputs/prompts.jsonl"
export SCORING="$PWD/third_party/pagekv_reference/kvpage/scoring.py"
```

Set these three variables to your local copies. Build `prompts.jsonl` with
[make_ruler_prompts.py](make_ruler_prompts.py):

```bash
python examples/pagekv_bench/make_ruler_prompts.py --model "$MODEL" --output "$PROMPTS"
```

The run's key budget is set by `--budget`, and is 512 below.

The scorer is included in this repository. Check both files before running:

```bash
sha256sum "$PROMPTS" "$SCORING"
```

| Input | Expected SHA-256 |
| --- | --- |
| `prompts.jsonl` | `28e9f7c2cd4a6885cb05dabf228fb0c5514a5d4fbb1f901ae839a422de43bd11` |
| `scoring.py` | `12345931f187ee70792e4497210eb4d537b18cfcaf8ffc5702557575c679669d` |

The prompt file contains 130 RULER16K samples (10 for each of 13 tasks). Each JSONL
row supplies `id`, `prompt_ids`, `context_length`, `max_tokens`, and
`source.task`/`source.answer`. The harness uses these exact token IDs and output
caps rather than regenerating or retokenizing prompts. It expects Muse's 13
NoPE layers and a maximum prompt-plus-output length of 32768; it is not a
general North/InfiniteBench evaluation entry point.

### Generate and score

Choose an available GPU; `CUDA_VISIBLE_DEVICES=0` below is an example.

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0

python examples/pagekv_bench/ruler_kmeans.py \
  --model "$MODEL" \
  --prompts "$PROMPTS" \
  --scoring "$SCORING" \
  --kmeans-backend flash_tf32 \
  --budget 512 \
  --output artifacts/ruler-flash-tf32
```

For a smoke run, add `--limit 1` and use a **different output
directory**. A limited run is not the 130-sample benchmark. The harness uses
BS1 greedy generation, EOS stopping, 4096-token prefill chunks, deterministic
PyTorch algorithms, native cuBLASLt, and asserts CUDA-Graph execution for every
decode forward. It runs offline; no HTTP server or judge model is required.

Scoring happens automatically using the bundled `scoring.calculate_metrics`.
`--scoring` may be omitted to use this default; the explicit path above records
the same file. To reproduce the historical comparison, retain its recorded hash.
Each output directory contains:

- `protocol.json`: input/scorer/source hashes and inference settings.
- `results.jsonl`: predictions, output IDs, task/answer, EOS status, prefill-logit
  hashes, and decode graph-step counts.
- `summary.json`: completed count, per-task scores, and the macro score (the
  unweighted mean of task `string_match` scores, populated when the run completes).

Rerun the identical command to resume completed rows. Changed protocols are
rejected; use a new directory after changing inputs, source, budget, or precision.
Before reporting the full result, check `complete=true`, `count=expected=130`,
and all 13 task scores. A `--limit 1` run can also be marked complete, for its
one-row subset only.

### Recorded result and interpretation

FlashAssign TF32 results on Muse-Glimmer-30B, RULER16K, 130 samples, BS1:

| Selected-key budget | Completed samples | RULER macro / 100 |
| ---: | ---: | ---: |
| 64 | 130/130 | 80.3846 |
| 128 | 130/130 | 89.1538 |
| 256 | 130/130 | 94.6154 |
| 512 (previous run) | 130/130 | 95.9615 |

These runs used an earlier prompt file (SHA-256 `634cfbe6...`) that is not
byte-identical to the one `make_ruler_prompts.py` builds. With the rebuilt prompts, an RTX PRO 6000 scored 80.3, 91.6, 94.5 and 95.9 at budgets
64, 128, 256 and 512.

The [budget sweep](results/ruler-budget-sweep-20260925/README.md) includes
reproduction commands, aggregate/per-task CSVs, and validation records for the
fresh B64/B128/B256 runs. The B512 result is retained from the
[previous experiment](results/flash-kmeans-ruler-20260923/README.md).
These are task-accuracy scores on the specified sample set; they do not establish
accuracy at other context lengths, equivalence to dense attention, or bitwise
equivalence to full-precision clustering.

## Tests and performance

Run the test suite on a CUDA GPU:

```bash
python -m pytest -q test/pagekv --confcutdir=test/pagekv
```

GPU tests require CUDA; inspect skips rather than treating a partial run as
complete coverage.

Recorded [Dense FA4 / PageKV FlashAssign TTFT results](results/ttft-flashassign-20260923/README.md)
cover inputs 1K–128K and BS4/8/16/32/64. The export includes both first-token
and index-ready timings, repeated samples, capacity exclusions, and a
[TTFT runner](ttft.py). These are offline prefill measurements, with no decode
forwards; only Dense and the FlashAssign implementation are included.

The [64K / BS32 / OSL512 model and NoPE comparison](results/model-nope-64k-bs32-20260926/README.md)
adds complete generation: prefill-plus-index-ready overhead is 3.82%, decode GPU
time is 22.76% lower, and E2E wall time is 1.92% higher than Dense. It includes
the single-layer breakdown, raw model samples and reproduction commands using
[model_latency.py](model_latency.py). Model timing and isolated components have
separate measurement boundaries.

For speed experiments, start with [decode_grid.py](decode_grid.py),
[nope_layer.py](nope_layer.py), and [nope_decode_sequence.py](nope_decode_sequence.py).
Use `--help` for their arguments. Explicitly select FA4 prefill, asynchronous
indexing, and the assignment backend when benchmarking the optimized path.
Keep cuBLASLt and hardware conditions matched between Dense and PageKV.

Interpret the timing scopes separately:

- Full-model decode throughput excludes prefill. OSL512 includes the first
  prefill-produced token and 511 decode forwards; the grid records both the
  historical `BS*OSL` and strict `BS*(OSL-1)` throughput numerators.
- The isolated NoPE single-step benchmark flushes L2 before each measurement.
  The cumulative benchmark flushes before the entire sequence and permits
  cache reuse between steps. Neither reproduces full-model inter-layer traffic.
- An isolated prefill component sum does not measure asynchronous overlap.
  Residual index-ready wait is not the total index overhead or an overlap ratio.
- Dense uses physical page128 in the model benchmark and page1 in the isolated
  decode comparison. Both use FA4; the allocation/layout conditions differ.

Additional design notes: [FlashAssign](FLASH_KMEANS.md). Raw experiment logs and some later
profiling scripts live under ignored `artifacts/`; only explicitly tracked
results in this directory are distributed with the branch.
