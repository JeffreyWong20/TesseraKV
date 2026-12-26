# FlashAssign implementation

The documented PageKV configuration uses `kmeans_backend: "flash_tf32"`.
Its assignment kernel uses TF32 dot products with FP32 accumulation; input
features and stored centroids remain FP32.

The kernel in [flash_kmeans.py](../../python/sglang/srt/layers/attention/pagekv/flash_kmeans.py)
is adapted from [Flash K-means](https://github.com/svg-project/flash-kmeans/blob/b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0/flash_kmeans/assign_euclid_triton.py).
The Apache-2.0 license is included alongside the source; no extra package is
required. Assignment uses 64×64×64 tiles, four warps and two stages.

This is a selective assignment-kernel port. It retains Qmix's score
`x @ c - ||c||² / 2` and returns labels and scores. Seeded initialization,
centroid updates, worst-score empty-cluster repair, ten Lloyd updates and the
final assignment remain in `reference.lloyd`. Reduced dot precision can change
partitions; bitwise equivalence to FP32 clustering is not claimed.

[Kernel tests](../../test/pagekv/test_flash_kmeans.py) cover indexing, ties,
repair, key preservation and full-budget selection.
See the [implementation guide](README.md) for configuration and RULER commands,
and the [TTFT results](results/ttft-flashassign-20260923/README.md) for measured
prefill overhead. RULER task scores and synthetic latency results measure
different properties.
