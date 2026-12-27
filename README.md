<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tesserakv-logo-dark.png">
  <img src="assets/tesserakv-logo.png" alt="TesseraKV" width="480">
</picture>

<!-- # [ICLR'2027] TesseraKV: KV Paging via Co-retrieval -->

[![Paper](https://img.shields.io/badge/ArXiv-Paper-brown)](https://arxiv.org/abs/2611.38220)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Paper-FFD21E)](https://huggingface.co/papers/2611.38220)
[![DeepWok Lab](https://img.shields.io/badge/Imperial-DeepWokLab-0D80D8)](https://deepwok.github.io/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/downloads/)

This is the official implementation of
[TesseraKV: KV Paging via Co-retrieval](https://arxiv.org/abs/2611.38220)
</div>


## News
- **[2026/12]** TesseraKV is accepted at ICLR 2027! 🎉
- **[2026/11]** The paper is available on [arXiv](https://arxiv.org/abs/2611.38220).

## Overview

TesseraKV accelerates long-context decoding by reading only the KV entries needed at each step. At the same key budget, it gives substantially better generation quality than state-of-the-art KV retrieval methods.

It partitions the cached keys into pages. At each decoding step, it scores and ranks the pages, then attends to keys from the top-ranked pages until a fixed key budget is filled.

Unlike prior work, TesseraKV uses a single statistical principle, *co-retrieval*, to both group and score keys: keys belong together when their attention logits tend to vary together under a head's query distribution.

- **Partitioning:** keys are transformed by the query covariance, then
  clustered with k-means.
- **Scoring:** each page's centroid score is corrected for the spread of the
  keys inside it.
- **Covariance estimation:** decoding queries don't exist yet when the pages are
  built, so their covariance is estimated from context and question queries
  seen during prefill.

This repository implements TesseraKV as an attention backend in
[SGLang](https://github.com/sgl-project/sglang), with FlashAttention 4 prefill,
asynchronous index construction, and sparse decode under CUDA Graphs.

> **Naming:** the code calls the method **PageKV**. The backend is `pagekv`, and
> environment variables start with `SGLANG_PAGEKV_`.

### Where to find things

Everything not listed here comes from SGLang.

| I want to... | Go to |
| --- | --- |
| Run TesseraKV | [Installation](#installation) and [Quick start](#quick-start) |
| Read the method's code | [`python/sglang/srt/layers/attention/pagekv/`](python/sglang/srt/layers/attention/pagekv) |
| See how it fits into SGLang | [Architecture diagram](examples/pagekv_bench/README.md#architecture) and [code map](#code-map) |
| Reproduce the results | [`examples/pagekv_bench/`](examples/pagekv_bench) and [the experiment list](#reproducing-the-experiments) |
| Check what is supported | [Current scope](examples/pagekv_bench/README.md#current-scope) |

## Results

All results use Muse-Glimmer-30B on one NVIDIA B200. The budget is the number of
context keys selected per KV head. It excludes four sink tokens, the question,
and the generated tokens, which are always attended.

**Accuracy** on RULER 16K (130 samples, batch size 1):

| Key budget | RULER score (/100) |
| ---: | ---: |
| 64 | 80.4 |
| 128 | 89.2 |
| 256 | 94.6 |
| 512 | 96.0 |

Details:
[budgets 64–256](examples/pagekv_bench/results/ruler-budget-sweep-20260925/README.md),
[budget 512](examples/pagekv_bench/results/flash-kmeans-ruler-20260923/README.md).

**Decode throughput** at budget 512 with 512 output tokens, excluding prefill
and index construction:

| Context | Batch size | Dense (tok/s) | TesseraKV (tok/s) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 64 | 3634.7 | 4481.2 | 1.23× |
| 64K | 32 | 1914.5 | 2541.2 | 1.33× |
| 128K | 16 | 1048.5 | 1343.4 | 1.28× |

The gain grows with context length and batch size; see
[throughput at every context and batch size](examples/pagekv_bench/results/muse-cublaslt-20260921/tables.md).

**Prefill and decode time** at 64K context, batch size 32, budget 512, and 512
output tokens:

| Metric | Dense (s) | TesseraKV (s) | Change |
| --- | ---: | ---: | ---: |
| Prefill, including index construction | 95.034 | 98.668 | +3.82% |
| Decode, GPU time | 8.539 | 6.595 | −22.76% |

See the [time per component at 64K](examples/pagekv_bench/results/model-nope-64k-bs32-20260926/README.md)
and the [time-to-first-token results](examples/pagekv_bench/results/ttft-flashassign-20260923/README.md).

## Installation

The tested setup is Linux x86_64 with one NVIDIA B200, Python 3.11.15, and
PyTorch 2.13.0 with CUDA 13.0. Other GPUs haven't been validated. From the
repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv venv --python 3.11.15 .venv-pagekv
source .venv-pagekv/bin/activate
uv pip sync examples/pagekv_bench/requirements.txt
uv pip check
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
```

SGLang is loaded from this source tree. Don't run `pip install sglang`, which
would install a version without TesseraKV. The
[installation guide](examples/pagekv_bench/INSTALL.md) covers driver
requirements, import checks, model download, and troubleshooting.

## Quick start

Set `MODEL` to a local copy of `meta-models/Muse-Glimmer-30B`, then start a
server:

```bash
export TORCH_BLAS_PREFER_CUBLASLT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_DEEPGEMM_PDL=0
unset SGLANG_INKLING_FA4_USE_PIP
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
export SGLANG_PAGEKV_CONFIG='{"budget":512,"kmeans_backend":"flash_tf32","async_index_build":true,"prefill_backend":"fa4"}'

python -m sglang.launch_server --model-path "$MODEL" \
  --attention-backend pagekv --page-size 1 \
  --disable-radix-cache --disable-overlap-schedule \
  --disable-hybrid-swa-memory \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --skip-server-warmup --chunked-prefill-size 4096 \
  --context-length 32768 --max-running-requests 4 --port 18281
```

When the server log says it is ready, ask a question about a document. In a
second terminal, activate the environment, set `MODEL`, and run:

```bash
python examples/pagekv_bench/quickstart.py --model "$MODEL" \
  --document LICENSE --question "Who can grant patent rights under this license?"
```

The model prints its reasoning before the answer.

To send your own requests, post token IDs to `/generate` and set
`pagekv_context_length` to the number of tokens that belong to the document:

```json
{
  "input_ids": [...],
  "sampling_params": {
    "max_new_tokens": 1024,
    "custom_params": {"pagekv_context_length": 2308}
  }
}
```

Only those tokens are paged; the rest are always attended. The document must be
longer than four tokens, and at least two tokens must follow it.
[`quickstart.py`](examples/pagekv_bench/quickstart.py) shows how to find the
boundary when using the chat template.

## Reproducing the experiments

| Experiment | Script | Instructions |
| --- | --- | --- |
| RULER accuracy | [`make_ruler_prompts.py`](examples/pagekv_bench/make_ruler_prompts.py), [`ruler_kmeans.py`](examples/pagekv_bench/ruler_kmeans.py) | [Guide](examples/pagekv_bench/README.md#run-the-ruler-evaluation) |
| Time to first token | [`ttft.py`](examples/pagekv_bench/ttft.py) | [Guide](examples/pagekv_bench/results/ttft-flashassign-20260923/README.md#reproduce) |
| Decode throughput | [`decode_grid.py`](examples/pagekv_bench/decode_grid.py) | [Guide](examples/pagekv_bench/results/muse-cublaslt-20260921/README.md#reproduce-one-whole-model-tps-cell) |
| End-to-end latency and layer breakdown | [`model_latency.py`](examples/pagekv_bench/model_latency.py), [`nope_layer.py`](examples/pagekv_bench/nope_layer.py), [`nope_decode_sequence.py`](examples/pagekv_bench/nope_decode_sequence.py) | [Guide](examples/pagekv_bench/results/model-nope-64k-bs32-20260926/README.md#reproduce) |

Run the tests on a CUDA GPU with:

```bash
python -m pytest -q test/pagekv --confcutdir=test/pagekv
```

## Code map

| Path | Contents |
| --- | --- |
| [`pagekv/reference.py`](python/sglang/srt/layers/attention/pagekv/reference.py) | Covariance estimation, key clustering, and page construction |
| [`pagekv/flash_kmeans.py`](python/sglang/srt/layers/attention/pagekv/flash_kmeans.py) | FlashAssign, the GPU kernel for k-means assignment |
| [`pagekv/kernels.py`](python/sglang/srt/layers/attention/pagekv/kernels.py) | Page scoring, selection, and sparse attention |
| [`pagekv_backend.py`](python/sglang/srt/layers/attention/pagekv_backend.py) | SGLang attention backend and background index worker |
| [`pagekv_cuda_graph_runner.py`](python/sglang/srt/model_executor/runner/pagekv_cuda_graph_runner.py) | CUDA Graph capture and replay for decode |
| [`examples/pagekv_bench/`](examples/pagekv_bench) | Benchmarks, recorded results, and the detailed [implementation guide](examples/pagekv_bench/README.md) |
| [`test/pagekv/`](test/pagekv) | Tests |

## Roadmap

This release supports single-turn requests on models whose global-attention
layers don't use rotary position embeddings (RoPE). We plan to add:

- [ ] RoPE models
- [ ] Multi-turn conversations
- [ ] CPU offloading of the KV cache

See [Current scope](examples/pagekv_bench/README.md#current-scope) for details.

## Acknowledgments

TesseraKV is built on [SGLang](https://github.com/sgl-project/sglang). The
FlashAssign kernel is adapted from
[Flash K-means](https://github.com/svg-project/flash-kmeans), and prefill uses
[FlashAttention](https://github.com/Dao-AILab/flash-attention).

## License

Released under the [Apache License 2.0](LICENSE). Bundled third-party code keeps
its own license and copyright notices.

## Citation

If you find TesseraKV useful, please cite our paper:

```bibtex
@misc{wong2026tesserakvkvpagingcoretrieval,
      title={TesseraKV: KV Paging via Co-retrieval},
      author={Jeffrey T. H. Wong and Taowen Liu and Can Xiao and Cheng Zhang and Qian Zuo and Bryan Tan and Davide Buffelli and Alberto Bernacchia and Yiren Zhao},
      year={2026},
      eprint={2611.38220},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.38220},
}
```
