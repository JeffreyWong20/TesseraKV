# Installing TesseraKV

The code calls the method PageKV. This recipe runs it from this source tree, including its offline
RULER harness and bundled RULER scorer. Start in the repository root (the directory containing `python/`,
`test/`, and `examples/`).

## 1. Machine requirements and tested versions

The following is the **tested configuration**, not a claim of minimum versions
or support for every GPU platform:

| Component | Experiment configuration |
| --- | --- |
| OS / architecture | Linux x86_64, RHEL 9.7 |
| GPU | One NVIDIA B200, 183359 MiB reported memory; TP=1 |
| NVIDIA driver | 590.48.01 |
| Python | CPython 3.11.15 |
| Installer | uv 0.11.2 |
| PyTorch / runtime | 2.13.0+cu130 / CUDA 13.0 |
| Triton | 3.7.1 |
| Transformers / tokenizers | 5.12.1 / 0.22.2 |
| FA4 package / CUTLASS DSL | flash-attn-4 4.0.0b19 / nvidia-cutlass-dsl 4.6.2 |
| SGLang kernels / FlashInfer | sglang-kernel 0.4.7 / flashinfer-python 0.6.18 |
| pandas / pytest | 3.0.6 / 9.1.1 |

An NVIDIA driver capable of running the CUDA 13 wheels must already be installed
by the machine administrator. The package commands below do not install a GPU
driver. Verify GPU access with `nvidia-smi`. Have `git`, a C/C++ compiler, and
space for the model weights, Python packages, download cache, and kernel cache.
FA4/B200 execution is required for reproducing this experiment; CPU-only or
other-GPU execution is not a validated replacement.

The experiment host's system `nvcc` is 12.8, while PyTorch uses its CUDA 13.0
runtime and the pinned packages supply additional CUDA components. These are
different version numbers. Keep the DeepGEMM environment settings below: the
experiment disables that optional JIT path and uses the Triton MoE runner.
Do not point `LD_LIBRARY_PATH` at an older CUDA runtime to override the wheels.

The dependency file records **all 206 installed Python packages**, including
transitive dependencies, rather than relying on the current upstream SGLang
dependency resolver. It targets the platform above; it is a version snapshot,
not a cross-platform or wheel-hash lockfile.

## 2. Create a clean Python environment

If `uv` is not already available, bootstrap it in its own environment using a
system Python with `venv` support:

```bash
python3 -m venv .venv-uv
.venv-uv/bin/python -m pip install 'uv==0.11.2'
export PATH="$PWD/.venv-uv/bin:$PATH"
```

Then create the experiment environment. `uv` can download the requested Python
if it is not installed. Package installation requires network access or a
prepopulated package cache.

```bash
uv venv --python 3.11.15 .venv-pagekv
source .venv-pagekv/bin/activate
uv pip sync examples/pagekv_bench/requirements.txt
uv pip check
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
```

Use a **dedicated** environment: `uv pip sync` makes its packages match the
snapshot. The exact prerelease versions are already pinned in the file; no
`--prerelease` option is needed for `sync`. A normal successful dependency check
ends with `All installed packages are compatible`.

SGLang itself is deliberately loaded from `python/` through `PYTHONPATH`, as in
the experiment. This avoids installing a different release or building unrelated
Rust extensions. `pip show sglang` need not find an installed distribution.
Do not run a second, unpinned `pip install sglang` or upgrade Torch afterward.
The source snapshot works without an editable installation.

## 3. Configure and verify the inference environment

Choose an available GPU. All subsequent commands should run in the same shell:

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
unset SGLANG_INKLING_FA4_USE_PIP
```

The last line keeps FA4 on this checkout's default vendored implementation.
The FA4 package and CUTLASS dependencies are still part of the pinned environment.

```bash
python - <<'PY'
from pathlib import Path
import torch
import sglang
from sglang.benchmark import one_batch
from sglang.srt.layers.attention.pagekv_backend import PageKVBackend
from sglang.kernels.ops.attention.flash_attention_v4 import is_flash_attention_v4_available

assert Path(sglang.__file__).resolve().is_relative_to(Path('python').resolve()), sglang.__file__
assert torch.cuda.is_available(), 'CUDA device unavailable'
assert is_flash_attention_v4_available(), 'FA4 dependencies failed to import'
print('SGLang source:', sglang.__file__)
print('Torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(), 'capability:', torch.cuda.get_device_capability())
print('PageKV, offline runner, and FA4 imports passed')
PY
```

Before downloading/loading the model, run the small GPU tests for FA4 prefill
and FlashAssign. These check execution and numerical invariants, not just imports:

```bash
python -m pytest -q \
  test/pagekv/test_fa4_prefill.py \
  test/pagekv/test_flash_kmeans.py \
  --confcutdir=test/pagekv
```

They require no model weights or RULER data. First
use may take longer because kernels compile. Tests skipped for lack of CUDA
do not validate the GPU environment. Compilation caches must be writable.

## 4. Prepare the model, prompts, and scorer

The evaluated model is `meta-models/Muse-Glimmer-30B`, revision
`a4e59da52a7bc87ae7251dd5545c0dd437c44b68`. Supply a complete local snapshot
(weights, config, tokenizer, and generation config). If the model is available
to your Hugging Face account, download the pinned revision with:

```bash
mkdir -p artifacts/inputs
# Run hf auth login first if the model requires your account's access.
hf download meta-models/Muse-Glimmer-30B \
  --revision a4e59da52a7bc87ae7251dd5545c0dd437c44b68 \
  --local-dir artifacts/inputs/Muse-Glimmer-30B
export MODEL="$PWD/artifacts/inputs/Muse-Glimmer-30B"
```

Model access and licensing are managed by the model provider. This repository does
not supply credentials or redistribute weights. If download access is absent,
the kernel tests above still run, but the exact model evaluation cannot proceed.

Build the 130 RULER prompts from the public dataset:

```bash
export PROMPTS="$PWD/artifacts/inputs/prompts.jsonl"
python examples/pagekv_bench/make_ruler_prompts.py --model "$MODEL" --output "$PROMPTS"
export SCORING="$PWD/third_party/pagekv_reference/kvpage/scoring.py"
sha256sum "$PROMPTS" "$SCORING"
```

Compare both hashes against the [implementation guide](README.md). The scorer is
included in `third_party/pagekv_reference/`. There is no judge API key: this
evaluation uses the supplied string-match scorer.

Now run the [generation/scoring commands](README.md#generate-and-score), first
with `--limit 1` in a separate smoke output directory, then all 130 rows.

## Troubleshooting and validation scope

| Symptom | Check |
| --- | --- |
| `No module named sglang`, or PageKV is missing | Activate `.venv-pagekv`, run from the source root, and set `PYTHONPATH` as above. The import check must point inside this snapshot. |
| `No module named pip` in the experiment environment | Use `uv pip ...`; a uv-created environment need not contain pip. |
| Missing `ninja` executable | Reactivate the environment so its `bin/` is on `PATH`; Ninja is in the pinned dependency snapshot. |
| Missing CUDA libraries / unavailable GPU | Check the NVIDIA driver, container GPU passthrough if applicable, and conflicting library paths. The Python environment does not install the driver. |
| FA4 import or compilation failure | Check the pinned Torch, CUTLASS DSL, and FA4 versions and the B200 platform. Do not silently switch the experiment to a different attention backend. |
| CUDA OOM during model evaluation | Use an available B200 and the documented BS1 configuration; stop the run if another workload consumes the required capacity. Do not silently change precision or budget. |
| `Resume protocol changed` | Use a new output directory after changing source, dependencies, input paths, or evaluation settings. |

The installation verification is separate from the historical 130-row RULER
result. Recreating the environment and passing the small tests does not itself
reproduce that result. Keep `protocol.json`, `summary.json`, and `results.jsonl`
from your actual evaluation when reporting a reproduced score.

On 2026-09-25, we created a fresh CPython 3.11.15 environment, installed the
206 pinned packages using the local package cache, passed `uv pip check`,
verified the source/runner/FA4 imports on B200, and passed all **37** tests in
the two-file command above. The sole pytest warning was an unused upstream
`asyncio_mode` setting because the optional pytest-asyncio plugin is absent;
these synchronous GPU tests do not require it. This check did not redownload
the model or rerun the 130-sample evaluation, and did not validate every wheel's
availability from an empty public download cache.

For installer/environment mechanics, see the official
[uv environment documentation](https://docs.astral.sh/uv/pip/environments/).
