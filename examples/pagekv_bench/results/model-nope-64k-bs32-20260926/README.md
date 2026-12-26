# 64K / BS32 / OSL512: full model and one NoPE layer

Muse-Glimmer-30B, Dense FA4 versus PageKV FlashAssign TF32, key budget 512.
Total input is 65,536 tokens including 256 question tokens. Both methods use
native cuBLASLt. The model runs sequentially on GPU0; isolated NoPE components
run on GPU1 with disjoint CPU cores. Monitoring found no foreign GPU processes.

## Full model

One complete warmup and three measured batches per method; independent medians:

| Metric | Dense (s) | PageKV (s) | Change |
| --- | ---: | ---: | ---: |
| All first tokens ready | 95.034 | 98.600 | +3.75% |
| Prefill + all indices ready | 95.034 | 98.668 | +3.82% |
| Decode GPU forward | 8.539 | 6.595 | -22.76% |
| Decode phase wall | 8.571 | 6.960 | -18.79% |
| Direct end-to-end wall | 103.607 | 105.600 | +1.92% |

All requests share an offline arrival time and prefill serially in 4096-token
chunks. First-token timing ends when all 32 sampled tokens reach the CPU;
index-ready timing also waits for the background index worker. OSL512 contains
one prefill output and 511 decode forwards, all checked for CUDA-Graph execution.
Decode GPU timing excludes graph capture and host preparation. Decode-phase
wall and E2E include request-specific capture, preparation and sampling.
Model loading, prompt generation, tokenization, network and external queues
are excluded. Independently reduced medians need not add exactly.

## Single NoPE layer

All values below cover the entire batch, in milliseconds. Decode rows are
cumulative across 511 forwards, not per-token latency.

| Phase | Component | Dense | PageKV |
| --- | --- | ---: | ---: |
| Prefill | Covariance | — | 105.774 |
| Prefill | Index build | — | 181.438 |
| Prefill | ↳ Key transformation | — | 3.626 |
| Prefill | ↳ K-means | — | 126.790 |
| Prefill | Attention | 836.779 | 832.212 |
| Prefill | FFN | 1386.096 | 1386.096 |
| Decode | Attention | 220.079 | 19.081 |
| Decode | ↳ Sparse attention | — | 9.905 |
| Decode | ↳ Indexer | — | 9.081 |
| Decode | FFN | 66.225 | 66.225 |
| Decode | Attention + FFN, jointly timed | 285.773 | 88.026 |

These are synthetic isolated components, not a trace of a model layer.
Prefill uses median3 after warmup; decode uses median5 full-sequence graph
replays. Cold L2 before each sequence permits reuse within the sequence.
Decode uses identity synthetic covariance and reuses partition shapes across
requests with distinct physical addresses. Dense isolated decode uses FA4/page1;
the full-model Dense path uses page128. PageKV prefill includes its packing/gather.
Components are independently timed and need not add; transformation and k-means
are included in index build. Async overlap, projections, normalization and KV
writes are outside this decomposition. Do not multiply it by the layer count
to reconstruct model wall time.

## Files

- [model-comparison.csv](model-comparison.csv), [model-raw-samples.csv](model-raw-samples.csv)
  and [model-request-timings.csv](model-request-timings.csv): model medians,
  six measured batches and per-request TTFT.
- [nope-breakdown.csv](nope-breakdown.csv) and [nope-decode-sequence.csv](nope-decode-sequence.csv):
  layer components and cumulative decode timings. All CSV times are milliseconds.
- [config.json](config.json), [validation.json](validation.json) and
  [source-manifest.json](source-manifest.json): settings, checks and source hashes.

Original logs and GPU monitoring remain in local archives. The exported
measurement functions match the measured scripts; the NoPE CLI defaults now
select FlashAssign TF32. This export does not represent another GPU run.

## Reproduce

Follow [INSTALL.md](../../INSTALL.md) and set `MODEL` to the pinned Muse snapshot.
Reserve idle GPUs and run from the repository root. CPU affinity below matches
the measured host; adapt it to your GPU/NUMA topology. Both model methods need
the full 2,121,728-token pool, nearly an entire B200.

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
unset SGLANG_INKLING_FA4_USE_PIP
export CUDA_VISIBLE_DEVICES=0

for backend in fa4 pagekv; do
  output="artifacts/model-nope-reproduce/model/$backend"
  mkdir -p "$output"
  taskset -c 0-11,144-155 python examples/pagekv_bench/with_blas.py \
    "$output" examples/pagekv_bench/model_latency.py \
    --model "$MODEL" --backend "$backend" \
    --contexts 65280 --question 256 --batches 32 --output 512 \
    --repeats 3 --budget 512 --chunk 4096 --mem-fraction .93 \
    --max-total-tokens 2121728 --kmeans-backend flash_tf32 \
    --async-index-build --prefill-backend fa4 --output-dir "$output"
done

export CUDA_VISIBLE_DEVICES=1
output=artifacts/model-nope-reproduce/nope
mkdir -p "$output/prefill" "$output/decode"
taskset -c 12-23,156-167 python examples/pagekv_bench/with_blas.py \
  "$output/prefill" examples/pagekv_bench/nope_layer.py \
  --isl 65536 --context 65280 --question 256 --batch 32 --budgets 512 \
  --page 64 --kv-page-size 128 --kmeans-backend flash_tf32 \
  --prefill-only --osl 512 --csv "$output/prefill/prefill.csv"
taskset -c 12-23,156-167 python examples/pagekv_bench/with_blas.py \
  "$output/decode" examples/pagekv_bench/nope_decode_sequence.py \
  --context 65280 --question 256 --batch 32 --output 512 --iters 5 \
  --kmeans-backend flash_tf32 --output-dir "$output/decode"
```

Use fresh output directories. The BLAS wrapper records and verifies cuBLASLt;
keep the GPU free of other processes throughout performance measurements.
