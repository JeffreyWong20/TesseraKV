# Muse Dense / PageKV comparison baseline

This historical decode-throughput snapshot predates FlashAssign. It is not a
TTFT result for the current configuration; use the
[FlashAssign TTFT results](../ttft-flashassign-20260923/README.md) for that comparison.

Validated results from GPU7 (B200), with native PyTorch cuBLASLt preferred for
both methods. This snapshot is the baseline for future backend comparisons.
It contains 40 measured TPS cells, 20 explicit capacity limits, and eight
NoPE-layer decomposition cases. All measured decode steps used CUDA Graph.

`config.json` records the model revision and measurement settings;
`source-manifest.json` records the SHA256 of the measured implementation.
`tables.md` renders the CSV files. Raw per-case measurements, contention logs,
the complete-grid controller and source snapshots remain in the local ignored
`artifacts/speed-muse-cublaslt-20260921/` directory.

The three priority TPS pairs reuse verified measurements from the preceding
native-BLAS runs; all other cells were measured in the unified-grid run.
Capacity-limited cells retain the requested batch size rather than substituting
a smaller one. PageKV retains full KV storage and reduces attention reads only.

## Reproduce one whole-model TPS cell

Use a fresh output directory and an idle GPU. The example is 64K/BS32. Set
`MODEL` to the Muse-Glimmer-30B snapshot recorded in config.json and `PYTHON`
to a Python environment with this checkout's SGLang dependencies installed.

```bash
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

"$PYTHON" -c 'import torch; print(torch.backends.cuda.preferred_blas_library())'
# Must report _BlasBackend.Cublaslt.

for backend in fa4 pagekv; do
  "$PYTHON" examples/pagekv_bench/decode_grid.py \
    --model "$MODEL" --backend "$backend" \
    --contexts 65536 --batches 32 --budget 512 --question 256 \
    --output 512 --chunk 4096 --mem-fraction .93 \
    --max-total-tokens 2130176 \
    --output-dir "artifacts/reproduce-cublaslt/64k-bs32-$backend"
done
```

For another cell, use `max_total_tokens = BS * (context + 256 + 512) + BS * 256 + 256`.
The original TPS numerator is BS*512 over 511 decode forward calls; the strict
CSV instead counts BS*511. Prefill, index construction, capture, HTTP and
sampling outside forward are excluded. This is fixed-batch execution without
continuous batching. Dense uses FA4/page128; PageKV uses page1, Triton sliding
attention and custom Triton NoPE attention. The 256K cells are speed tests past
this model's native 128K limit, not quality evaluations.

## Reproduce one NoPE decomposition case

With the same environment:

```bash
"$PYTHON" examples/pagekv_bench/nope_layer.py \
  --isl 65536 --batch 32 --budgets 512,128 \
  --csv artifacts/reproduce-cublaslt/nope-64k-bs32.csv
```

Each component is independently measured with cold L2; decode uses CUDA Graph.
The parts need not sum to combined attention time. This harness uses synthetic
tensors, one-shot query moments, and its existing FFN weight layout; it is not
a full-model TBT decomposition or the adapter's streamed-prefill timing.
No downstream quality equivalence is claimed by these speed results.
