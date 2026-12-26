# RULER selected-key budget sweep

Fresh Muse-Glimmer-30B generations using FlashAssign TF32, FA4 prefill,
asynchronous index construction, and CUDA-Graph decode. All three runs completed
130/130 RULER16K samples (13 tasks, 10 samples per task) and exited successfully.

| Selected-key budget | RULER macro / 100 |
| ---: | ---: |
| 64 | 80.3846 |
| 128 | 89.1538 |
| 256 | 94.6154 |

`comparison.csv` contains aggregate scores and decode graph-step counts;
`per-task.csv` contains the thirteen task scores. `validation.json` records
inference settings, model revision, input/scorer/source hashes, completion
counts, per-task scores, and hashes of the raw generation files. All 390 rows
were re-scored with the bundled scorer before exporting these records.
Host paths and process identifiers are omitted. Raw predictions remain in the
local run artifacts and are not included in this summary export.

## Configuration and reproduction

Follow the [installation guide](../../INSTALL.md) and
[RULER input instructions](../../README.md#environment-and-inputs) to set
`MODEL` and `PROMPTS`. The model revision and exact prompt-file hash are recorded
in `validation.json`; model weights must be downloaded separately.

From the repository root, select a GPU with sufficient available memory:

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
unset SGLANG_INKLING_FA4_USE_PIP

for budget in 64 128 256; do
  python examples/pagekv_bench/ruler_kmeans.py \
    --model "$MODEL" \
    --prompts "$PROMPTS" \
    --kmeans-backend flash_tf32 \
    --budget "$budget" \
    --output "artifacts/ruler-budget-sweep/B${budget}"
done
```

The harness uses the bundled scorer by default, BS1 greedy generation, EOS
stopping, the archived per-sample output limits, 4096-token prefill chunks,
deterministic PyTorch operations, and native cuBLASLt. Logical pages have average
size 64; clustering uses ten Lloyd updates, mix 0.55, and spread coefficient 6.
The selected-key budget excludes four resident sinks and the question/generated
tail. Every decode forward is checked for CUDA-Graph execution.

The reported macro is the unweighted mean of the thirteen task string-match
scores. These measurements assess accuracy only: GPUs were shared with existing
workloads, so elapsed times are not performance results. This sweep does not
include a dense baseline or establish quality on other models/context lengths.
The separate B512 result in the main guide comes from an earlier run, not this
three-budget sweep.
