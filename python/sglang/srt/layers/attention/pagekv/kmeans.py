"""Fuse Lloyd's FP32 score bias and argmax; retain the reference GEMM/update.

This avoids materializing another [head, token, cluster] score tensor.
Initialization, iterations, mean updates and empty-cluster repair are unchanged.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _score_max(S, Bias, Values, Labels, N: tl.constexpr, M: tl.constexpr,
               S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
               B0: tl.constexpr, B1: tl.constexpr, PM: tl.constexpr):
    head, block = tl.program_id(0), tl.program_id(1)
    row = block*4 + tl.arange(0, 4)
    col = tl.arange(0, PM)
    score = tl.load(S+head*S0+row[:, None]*S1+col[None, :]*S2,
                    (row[:, None]<N)&(col[None, :]<M), -float('inf'))
    bias = tl.load(Bias+head*B0+col*B1, col<M, 0)
    score = score+bias[None, :]
    nan = (score != score)&(col[None, :]<M)
    any_nan = tl.sum(nan.to(tl.int32), 1)>0
    best = tl.max(tl.where(nan, -float('inf'), score), 1)
    chosen = tl.where(any_nan[:, None], nan, score == best[:, None])
    label = tl.min(tl.where(chosen&(col[None, :]<M), col[None, :], 0x7fffffff), 1)
    value = tl.load(S+head*S0+row*S1+label*S2, row<N, 0)
    value += tl.load(Bias+head*B0+label*B1, row<N, 0)
    tl.store(Values+head*N+row, value, row<N)
    tl.store(Labels+head*N+row, label, row<N)


def score_max(scores, bias):
    h, n, m = scores.shape
    if scores.dtype != torch.float32 or not scores.is_cuda or bias.shape != (h, m):
        raise ValueError('Lloyd fusion requires CUDA FP32 scores and per-head cluster bias')
    values = torch.empty(h, n, device=scores.device, dtype=scores.dtype)
    labels = torch.empty(h, n, device=scores.device, dtype=torch.int64)
    _score_max[(h, tr.cdiv(n, 4))](scores, bias, values, labels, n, m,
        *scores.stride(), *bias.stride(), tr.next_power_of_2(m),
        num_warps=8 if m>=2048 else 4)
    return values, labels
