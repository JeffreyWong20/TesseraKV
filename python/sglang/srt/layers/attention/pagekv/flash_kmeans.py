# SPDX-License-Identifier: Apache-2.0
# Adapted from svg-project/flash-kmeans, commit
# b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0, assign_euclid_triton.py.
# See FLASH_KMEANS_LICENSE.txt. Changes: explicit dot precision, score-form
# argmax and best-score output for kvpage's empty-cluster repair, fixed tiles.
"""FlashAssign-style streaming assignment; the reference owns Lloyd updates.

Use x.c - ||c||^2/2 directly instead of upstream's clamped squared distance.
The omitted point norm is constant over centers but NOT over points: ranking
distances for empty-cluster repair would change kvpage's algorithm.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _assign(X, C, Bias, Labels, Best, N: tl.constexpr, K: tl.constexpr,
            D: tl.constexpr, X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr,
            C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
            PRECISION: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            BD: tl.constexpr):
    pid = tl.program_id(0)
    head = (pid // tl.cdiv(N, BN)).to(tl.int64)
    row = ((pid % tl.cdiv(N, BN)) * BN + tl.arange(0, BN)).to(tl.int64)
    best = tl.full((BN,), -float('inf'), tl.float32)
    label = tl.zeros((BN,), tl.int32)
    for start in range(0, K, BK):
        col = start + tl.arange(0, BK)
        dot = tl.zeros((BN, BK), tl.float32)
        for offset in range(0, D, BD):
            dim = offset + tl.arange(0, BD)
            x = tl.load(X + head*X0 + row[:, None]*X1 + dim[None, :]*X2,
                        (row[:, None] < N) & (dim[None, :] < D), 0)
            c = tl.load(C + head*C0 + col[None, :]*C1 + dim[:, None]*C2,
                        (col[None, :] < K) & (dim[:, None] < D), 0)
            dot += tl.dot(x, c, input_precision=PRECISION)
        bias = tl.load(Bias + head*K + col, col < K, 0)
        score = tl.where(col[None, :] < K, dot + bias[None, :], -float('inf'))
        value = tl.max(score, 1)
        # Leftmost tie, both within and across center tiles, matches torch.max.
        index = tl.min(tl.where(score == value[:, None], col[None, :], 0x7fffffff), 1)
        update = value > best
        label = tl.where(update, index, label)
        best = tl.maximum(value, best)
    tl.store(Labels + head*N + row, label, row < N)
    tl.store(Best + head*N + row, best, row < N)


def flash_assign(features, centers, *, precision='tf32x3', spherical=False):
    """Return int64 labels and FP32 scores; finite CUDA FP32 inputs required."""
    if precision not in ('tf32', 'tf32x3'):
        raise ValueError('Flash assignment precision must be tf32 or tf32x3')
    if (features.ndim != 3 or centers.ndim != 3
            or features.shape[0] != centers.shape[0]
            or features.shape[2] != centers.shape[2]
            or features.dtype != torch.float32 or centers.dtype != torch.float32
            or not features.is_cuda or centers.device != features.device
            or min(*features.shape, centers.shape[1]) < 1):
        raise ValueError('Flash assignment requires nonempty CUDA FP32 [H,N,D]/[H,K,D]')
    h, n, d = features.shape
    k = centers.shape[1]
    bias = (centers.new_zeros(h, k) if spherical
            else -0.5 * centers.square().sum(-1))
    labels = torch.empty(h, n, dtype=torch.int64, device=features.device)
    best = torch.empty(h, n, dtype=torch.float32, device=features.device)
    _assign[(h * tr.cdiv(n, 64),)](
        features, centers, bias, labels, best, n, k, d,
        *features.stride(), *centers.stride(), precision, 64, 64, 64,
        num_warps=4, num_stages=2, enable_fp_fusion=False)
    return labels, best
