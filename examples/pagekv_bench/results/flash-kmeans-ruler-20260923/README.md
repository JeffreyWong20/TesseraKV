# FlashAssign TF32: RULER B512

Muse-Glimmer-30B, RULER16K, 130 samples (13 tasks × 10), BS1 and selected-key
budget 512: **95.9615 / 100**. This directory retains only the FlashAssign TF32
result from the archived experiment.

Generation uses FA4 prefill, asynchronous indexing, CUDA-Graph decode,
4096-token prefill chunks, greedy sampling and EOS stopping. Logical pages
target 64 keys; four sink tokens and the question/generated tail are outside
the selected-key budget. The exact model revision, prompt/scorer hashes and
measured source hashes are recorded in [validation.json](validation.json).

- [comparison.csv](comparison.csv): the single-method aggregate score.
- [per-task.csv](per-task.csv): thirteen task scores.
- [per-sample.csv](per-sample.csv): scores for all 130 samples.

The macro is the unweighted mean of task string-match scores. Raw generation
files remain in local experiment archives. This is task accuracy on the
specified samples, not equivalence to dense attention or a latency result.
Use the [RULER instructions](../../README.md#run-the-ruler-evaluation) to reproduce
B512; [B64/B128/B256 results](../ruler-budget-sweep-20260925/README.md) are
recorded separately.
