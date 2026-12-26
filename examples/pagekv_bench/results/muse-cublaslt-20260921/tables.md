# Muse: Dense and PageKV with native PyTorch cuBLASLt

GPU7, BF16, fixed batch, CUDA Graph, OSL512. Decode TPS excludes prefill.
Both methods use TORCH_BLAS_PREFER_CUBLASLT=1. PageKV budget is 512.

## Whole-model decode throughput (tokens/s)

| Context(k) | Method | B=4 | B=8 | B=16 | B=32 | B=64 | B=128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | Dense | 366.7 | 745.7 | 1445.2 | 2549.7 | 4634.3 | 7049.1 |
| 8 | Ours | 341.4 | 700.2 | 1380.7 | 2515.6 | 4514.5 | 7484.4 |
| 32 | Dense | 361.1 | 721.8 | 1348.4 | 2251.2 | 3634.7 | capacity_exceeded |
| 32 | Ours | 340.2 | 695.9 | 1373.4 | 2501.1 | 4481.2 | capacity_exceeded |
| 64 | Dense | 353.4 | 691.3 | 1238.8 | 1914.5 | capacity_exceeded | capacity_exceeded |
| 64 | Ours | 337.6 | 692.6 | 1364.7 | 2541.2 | capacity_exceeded | capacity_exceeded |
| 128 | Dense | 337.7 | 638.8 | 1048.5 | capacity_exceeded | capacity_exceeded | capacity_exceeded |
| 128 | Ours | 333.6 | 681.9 | 1343.4 | capacity_exceeded | capacity_exceeded | capacity_exceeded |
| 256 | Dense | 314.2 | 547.8 | capacity_exceeded | capacity_exceeded | capacity_exceeded | capacity_exceeded |
| 256 | Ours | 335.0 | 681.9 | capacity_exceeded | capacity_exceeded | capacity_exceeded | capacity_exceeded |

The original numerator includes the first prefill-produced token; decode-throughput-strict.csv uses only the 511 decode-produced tokens. capacity_exceeded means the full retained KV alone exceeds GPU capacity.

## One NoPE layer decomposition (ms)

| Context(k) | Batch | Phase | Metric | Dense(ms) | B512(ms) | B128(ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 1 | Prefill | covariance estimation | - | 1.996 | 1.996 |
| 32 | 1 | Prefill | index build | - | 7.392 | 7.392 |
| 32 | 1 | Prefill | - key transformation | - | 0.084 | 0.084 |
| 32 | 1 | Prefill | - k-mean | - | 6.078 | 6.078 |
| 32 | 1 | Prefill | attn | 6.117 | 6.117 | 6.117 |
| 32 | 1 | Prefill | FFN | 19.699 | 19.699 | 19.699 |
| 32 | 1 | Decode | attention | 0.028 | 0.031 | 0.028 |
| 32 | 1 | Decode | - sparse attention | - | 0.016 | 0.015 |
| 32 | 1 | Decode | - all others inside attention | - | 0.021 | 0.021 |
| 32 | 1 | Decode | ffn | 0.152 | 0.152 | 0.152 |
| 32 | 32 | Prefill | covariance estimation | - | 61.912 | 61.912 |
| 32 | 32 | Prefill | index build | - | 234.914 | 234.914 |
| 32 | 32 | Prefill | - key transformation | - | 1.861 | 1.861 |
| 32 | 32 | Prefill | - k-mean | - | 187.204 | 187.204 |
| 32 | 32 | Prefill | attn | 221.878 | 221.878 | 221.878 |
| 32 | 32 | Prefill | FFN | 677.029 | 677.029 | 677.029 |
| 32 | 32 | Decode | attention | 0.201 | 0.046 | 0.042 |
| 32 | 32 | Decode | - sparse attention | - | 0.030 | 0.026 |
| 32 | 32 | Decode | - all others inside attention | - | 0.024 | 0.024 |
| 32 | 32 | Decode | ffn | 0.151 | 0.151 | 0.151 |
| 32 | 64 | Prefill | covariance estimation | - | 123.514 | 123.514 |
| 32 | 64 | Prefill | index build | - | 445.722 | 445.722 |
| 32 | 64 | Prefill | - key transformation | - | 3.692 | 3.692 |
| 32 | 64 | Prefill | - k-mean | - | 371.603 | 371.603 |
| 32 | 64 | Prefill | attn | 442.937 | 442.937 | 442.937 |
| 32 | 64 | Prefill | FFN | 1339.476 | 1339.476 | 1339.476 |
| 32 | 64 | Decode | attention | 0.364 | 0.061 | 0.054 |
| 32 | 64 | Decode | - sparse attention | - | 0.042 | 0.036 |
| 32 | 64 | Decode | - all others inside attention | - | 0.025 | 0.025 |
| 32 | 64 | Decode | ffn | 0.156 | 0.156 | 0.156 |
| 64 | 32 | Prefill | covariance estimation | - | 111.923 | 111.923 |
| 64 | 32 | Prefill | index build | - | 648.124 | 648.124 |
| 64 | 32 | Prefill | - key transformation | - | 3.637 | 3.637 |
| 64 | 32 | Prefill | - k-mean | - | 601.511 | 601.511 |
| 64 | 32 | Prefill | attn | 874.684 | 874.684 | 874.684 |
| 64 | 32 | Prefill | FFN | 1331.260 | 1331.260 | 1331.260 |
| 64 | 32 | Decode | attention | 0.365 | 0.048 | 0.044 |
| 64 | 32 | Decode | - sparse attention | - | 0.029 | 0.025 |
| 64 | 32 | Decode | - all others inside attention | - | 0.025 | 0.026 |
| 64 | 32 | Decode | ffn | 0.150 | 0.150 | 0.150 |
| 128 | 1 | Prefill | covariance estimation | - | 6.717 | 6.717 |
| 128 | 1 | Prefill | index build | - | 64.209 | 64.209 |
| 128 | 1 | Prefill | - key transformation | - | 0.223 | 0.223 |
| 128 | 1 | Prefill | - k-mean | - | 62.698 | 62.698 |
| 128 | 1 | Prefill | attn | 110.943 | 110.943 | 110.943 |
| 128 | 1 | Prefill | FFN | 79.650 | 79.650 | 79.650 |
| 128 | 1 | Decode | attention | 0.051 | 0.037 | 0.036 |
| 128 | 1 | Decode | - sparse attention | - | 0.017 | 0.015 |
| 128 | 1 | Decode | - all others inside attention | - | 0.025 | 0.026 |
| 128 | 1 | Decode | ffn | 0.151 | 0.151 | 0.151 |
| 128 | 16 | Prefill | covariance estimation | - | 106.439 | 106.439 |
| 128 | 16 | Prefill | index build | - | 1023.988 | 1023.988 |
| 128 | 16 | Prefill | - key transformation | - | 3.199 | 3.199 |
| 128 | 16 | Prefill | - k-mean | - | 997.554 | 997.554 |
| 128 | 16 | Prefill | attn | 1806.443 | 1806.443 | 1806.443 |
| 128 | 16 | Prefill | FFN | 1356.050 | 1356.050 | 1356.050 |
| 128 | 16 | Decode | attention | 0.362 | 0.045 | 0.042 |
| 128 | 16 | Decode | - sparse attention | - | 0.022 | 0.019 |
| 128 | 16 | Decode | - all others inside attention | - | 0.028 | 0.030 |
| 128 | 16 | Decode | ffn | 0.149 | 0.149 | 0.149 |
| 128 | 32 | Prefill | covariance estimation | - | 212.768 | 212.768 |
| 128 | 32 | Prefill | index build | - | 2053.384 | 2053.384 |
| 128 | 32 | Prefill | - key transformation | - | 6.376 | 6.376 |
| 128 | 32 | Prefill | - k-mean | - | 1995.916 | 1995.916 |
| 128 | 32 | Prefill | attn | 3615.337 | 3615.337 | 3615.337 |
| 128 | 32 | Prefill | FFN | 2700.989 | 2700.989 | 2700.989 |
| 128 | 32 | Decode | attention | 0.715 | 0.057 | 0.053 |
| 128 | 32 | Decode | - sparse attention | - | 0.030 | 0.026 |
| 128 | 32 | Decode | - all others inside attention | - | 0.033 | 0.033 |
| 128 | 32 | Decode | ffn | 0.151 | 0.151 | 0.151 |
| 256 | 32 | Prefill | covariance estimation | - | 414.748 | 414.748 |
| 256 | 32 | Prefill | index build | - | 7542.316 | 7542.316 |
| 256 | 32 | Prefill | - key transformation | - | 12.524 | 12.524 |
| 256 | 32 | Prefill | - k-mean | - | 7452.887 | 7452.887 |
| 256 | 32 | Prefill | attn | 14893.237 | 14893.237 | 14893.237 |
| 256 | 32 | Prefill | FFN | 5445.848 | 5445.848 | 5445.848 |
| 256 | 32 | Decode | attention | 1.426 | 0.090 | 0.083 |
| 256 | 32 | Decode | - sparse attention | - | 0.030 | 0.026 |
| 256 | 32 | Decode | - all others inside attention | - | 0.065 | 0.065 |
| 256 | 32 | Decode | ffn | 0.155 | 0.155 | 0.155 |

Each component is timed independently with cold L2; components need not sum to the combined attention row. These are synthetic one-layer timings, not a whole-model TBT decomposition. See README.md for the exact methods.
