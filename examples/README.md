# TesseraKV Examples

TesseraKV's examples, benchmarks and results are in
[`pagekv_bench/`](pagekv_bench); the code calls the method PageKV. The other
directories here are inherited SGLang examples. For an introduction, see the
[top-level README](../README.md).

## Where to start

| Task | Entry point |
| --- | --- |
| Try it on a document | [Quick start](../README.md#quick-start) and [client script](pagekv_bench/quickstart.py) |
| Understand the integration with SGLang | [Architecture diagram](pagekv_bench/README.md#architecture) |
| Locate the implementation | [Core code map](pagekv_bench/README.md#core-code) |
| Install a clean environment | [Installation guide](pagekv_bench/INSTALL.md) and [pinned dependencies](pagekv_bench/requirements.txt) |
| Reproduce RULER accuracy | [RULER instructions](pagekv_bench/README.md#run-the-ruler-evaluation) and [runner](pagekv_bench/ruler_kmeans.py) |
| Compare Dense and PageKV TTFT | [FlashAssign TTFT results and reproduction](pagekv_bench/results/ttft-flashassign-20260923/README.md) |
| Compare complete generation and layer costs | [64K / BS32 / OSL512 model and NoPE results](pagekv_bench/results/model-nope-64k-bs32-20260926/README.md) |
| Compare latency and throughput | [Measurement scope](pagekv_bench/README.md#tests-and-performance) and [model benchmark](pagekv_bench/decode_grid.py) |
| Check correctness | [PageKV tests](../test/pagekv) and [RULER scorer](../third_party/pagekv_reference/README.md) |

Run commands from the **repository root**, one directory above `examples/`.
Install the environment first, run the small GPU checks, then follow the RULER
instructions, which build the prompts from the public dataset. Model weights must
be downloaded separately.

The documented configuration uses `flash_tf32`, FA4 prefill, asynchronous index
construction, and CUDA-Graph decode. This implementation covers one contiguous
prefill followed by decode. Incremental multi-turn index updates are outside
its scope. Full-model timing and isolated NoPE-layer microbenchmarks have
different measurement boundaries; use the linked scope notes when comparing
their results.
