# Dense FA4 versus PageKV FlashAssign: TTFT

Muse-Glimmer-30B on B200, selected-key budget 512. Both methods use FA4 prefill
and native PyTorch cuBLASLt. PageKV uses FlashAssign TF32 and asynchronous
index construction. Only these two methods are included in this export.

The grid covers total input lengths 1K/2K/4K/8K/16K/32K/64K/128K and batch
sizes 4/8/16/32/64. Each feasible method-cell has one full-batch warmup and
three measurements; reported values are medians. All 74 feasible method-cells
completed. Six method-cells exceed the fixed KV pool: 64K/BS64 and
128K/BS32/BS64 for both methods. These are capacity checks, not observed OOMs.

| Input / batch | Dense prefill + index ready (s) | PageKV (s) | Overhead |
| --- | ---: | ---: | ---: |
| 64K / 8 | 23.714 | 24.613 | +3.79% |
| 64K / 32 | 95.685 | 99.067 | +3.54% |
| 128K / 16 | 106.505 | 110.855 | +4.08% |

## Files and measurement scope

- [comparison.csv](comparison.csv): paired timings and signed PageKV overhead.
- [measurements.csv](measurements.csv): medians, ranges and capacity exclusions.
- [raw-samples.csv](raw-samples.csv): all 222 measured repetitions.
- [all_first_tokens_ms-wide.csv](all_first_tokens_ms-wide.csv) and
  [index_ready_ms-wide.csv](index_ready_ms-wide.csv): input-length tables.
- [validation.json](validation.json): model revision, measured inference-source
  hashes, precision policy and validation summary.

All times in the CSVs are milliseconds. `all_first_tokens_ms` ends when every
request's first sampled token is visible on the CPU. `index_ready_ms` additionally
waits for all background indices and GPU work. Per-request TTFT P50/P95/P99
include waiting behind earlier requests in the batch; each reported percentile
is the median of three within-batch percentile measurements. Residual index
wait is not the total indexing cost or a measure of hidden work.

This is offline serial request prefill in 4096-token chunks, with a common
batch arrival time and all KV resident. Inputs are seeded synthetic tokens;
the total length includes 256 question tokens. Model loading, tokenization,
network, external queues and decode are excluded. Decode CUDA Graphs were
configured, but no decode forwards were executed. This is not a continuous
batching or task-accuracy experiment.

Each pair ran on the same GPU and CPU affinity. GPU isolation monitoring found
no foreign processes; parallel shards could still contend for host resources.
Dense uses physical page128 and PageKV page1. Both use the same 2,121,728-token
KV pool. These are archived measurements, not a new run of the current branch.
Original per-request traces and process logs remain in local experiment archives.

## Reproduce

Use the [installation guide](../../INSTALL.md), set `MODEL` to the pinned Muse
snapshot, and reserve an idle B200. The fixed pool requires nearly a full GPU,
even for a small subset. From the repository root:

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
unset SGLANG_INKLING_FA4_USE_PIP

for backend in fa4 pagekv; do
  python examples/pagekv_bench/ttft.py \
    --model "$MODEL" --backend "$backend" \
    --cells examples/pagekv_bench/results/ttft-flashassign-20260923/cells.json \
    --output-dir "artifacts/ttft-reproduce/$backend"
done
```

The runner fixes PageKV to FlashAssign TF32. `cells.json` contains the 37
feasible input/batch pairs; a subset can be supplied for a shorter run. Use
fresh output directories. The archived experiment distributed pairs across
eight GPUs and rotated method order; the command above runs both methods
sequentially on one GPU. Match CPU affinity and verify GPU exclusivity when
comparing timings. The runner retains the measured timing procedure; its
CLI and output-directory setup have been adapted for this repository.
