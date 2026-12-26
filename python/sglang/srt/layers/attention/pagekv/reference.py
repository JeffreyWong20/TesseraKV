# Qmix subset adapted from the reference implementation at 1814262.
# Upstream stats.py, kmeans.py and partition.py:
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qmix partitioning with optional resident attention sinks.

Inputs use token-major [N, H, D] layout. B is a *clustered key* budget:
The first four keys are excluded from clustering; the backend reads them as
resident sinks by default. resident_sinks=False is an explicit sink ablation.
The question/generated tail remains readable. During selection,
empty ranked pages are skipped, matching kvpage; unused slots contain -1.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PagingConfig:
    budget: int = 512
    page_size: int = 64
    sinks: int = 4
    mix: float = 0.55
    iterations: int = 10
    coefficient: float = 6.0
    resident_sinks: bool = True
    # True: skip the Sigma^(1/2) map and cluster raw keys -- the Sigma = I baseline.
    identity: bool = False
    # True: cluster on the unit sphere (cosine), the objective LouisKV uses.
    spherical: bool = False
    # True: the derived log-normal bonus k*s_p^2/2 instead of the linear k'*s_p.
    square: bool = False
    method: str = 'pagekv'
    kmeans_backend: str = 'torch'
    async_index_build: bool = False
    prefill_backend: str = 'triton'

    def __post_init__(self):
        if self.prefill_backend not in ('triton', 'fa4'):
            raise ValueError('prefill_backend must be triton or fa4')
        if self.method not in ('pagekv', 'quest'):
            raise ValueError('method must be pagekv or quest')
        if self.kmeans_backend not in ('torch', 'triton', 'flash_tf32', 'flash_tf32x3'):
            raise ValueError('kmeans_backend must be torch, triton, flash_tf32 or flash_tf32x3')
        if self.method == 'quest' and (self.kmeans_backend != 'torch' or self.async_index_build):
            raise ValueError('K-means build experiments apply only to PageKV')
        if self.budget < 0 or self.sinks < 0:
            raise ValueError("budget and sinks must be nonnegative")
        if self.page_size < 1 or self.iterations < 1:
            raise ValueError("page_size and iterations must be positive")
        if self.method == 'quest' and self.budget % self.page_size:
            raise ValueError('Quest budget must be a multiple of its logical page size')
        if self.method == 'quest' and (self.identity or self.spherical or self.square):
            raise ValueError('PageKV clustering ablations do not apply to Quest')
        if not 0 <= self.mix <= 1:
            raise ValueError("mix must be in [0, 1]")
        if not math.isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError("coefficient must be finite and nonnegative")


@dataclass
class Moments:
    """Centered, mergeable per-query-head statistics; no raw-query pooling across GQA."""

    count: int
    mean: torch.Tensor
    m2: torch.Tensor

    @classmethod
    def from_queries(cls, q: torch.Tensor):
        x = q.float().transpose(0, 1)
        n, h, d = q.shape
        mean = x.mean(1) if n else x.new_zeros(h, d)
        z = x - mean[:, None, :]
        return cls(n, mean, torch.einsum("and,ane->ade", z, z))

    def merge(self, other: "Moments") -> "Moments":
        if self.count == 0:
            return other
        if other.count == 0:
            return self
        n = self.count + other.count
        delta = other.mean - self.mean
        m2 = self.m2 + other.m2 + delta[:, :, None] * delta[:, None, :] * (
            self.count * other.count / n
        )
        return Moments(n, self.mean + delta * (other.count / n), m2)

    def covariance(self, shrinkage=1e-3):
        sigma = self.m2 / max(self.count - 1, 1)
        trace = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
        eye = torch.eye(sigma.shape[-1], device=sigma.device, dtype=sigma.dtype)
        return sigma + shrinkage * (trace / sigma.shape[-1])[:, None, None] * eye


def mixed_covariance(context: Moments, question: Moments, mix: float, kv_heads: int):
    """kvpage: ridge context only, trace-match question, mix, then pool within GQA."""
    ctx, qst = context.covariance(), question.covariance(shrinkage=0)
    if ctx.shape != qst.shape or ctx.shape[0] % kv_heads:
        raise ValueError("incompatible query statistics or GQA group size")
    tc = ctx.diagonal(dim1=-2, dim2=-1).sum(-1)
    tq = qst.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    matched = qst * (tc / tq)[:, None, None]
    cov = ctx if mix <= 0 else mix * matched + (1 - mix) * ctx
    return cov.reshape(kv_heads, -1, *cov.shape[1:]).mean(1)


@dataclass
class PageIndex:
    centroids: torch.Tensor  # [Hkv, M, D], original key coordinates
    spread2: torch.Tensor  # [Hkv, M], Eq. 10
    bonus: torch.Tensor  # [Hkv, M]
    offsets: torch.Tensor  # [Hkv, M+1], CSR offsets
    slots: torch.Tensor  # [Hkv, Ncluster], physical KV addresses
    labels: torch.Tensor  # [Hkv, Ncluster], retained for construction diagnostics
    context_length: int
    sinks: int  # prefix excluded from the clustered budget

    @property
    def sizes(self):
        return self.offsets[:, 1:] - self.offsets[:, :-1]


def _bucket_mean(values, labels, pages):
    h, n, d = values.shape
    totals = values.new_zeros(h, pages, d)
    totals.scatter_add_(1, labels[..., None].expand(-1, -1, d), values)
    counts = values.new_zeros(h, pages)
    counts.scatter_add_(1, labels, values.new_ones(h, n))
    return totals / counts.clamp_min(1)[..., None], counts


def lloyd(features, pages, iterations=10, spherical=False, backend='torch'):
    """kvpage's batched assignment, seed and empty-cluster repair.

    `spherical` switches Euclidean for cosine: the -||c||^2/2 bias drops and the centroid is
    renormalised, which per kvpage/kmeans.py is the only difference between the two flavours.
    """
    if backend not in ('torch', 'triton', 'flash_tf32', 'flash_tf32x3'):
        raise ValueError(f'Unknown kmeans backend: {backend}')
    h, n, d = features.shape
    if spherical:
        features = torch.nn.functional.normalize(features, dim=-1)
    generator = torch.Generator(device=features.device).manual_seed(0)
    chosen = torch.multinomial(features.new_ones(h, n), pages,
                               replacement=False, generator=generator)
    centers = features.gather(1, chosen[..., None].expand(-1, -1, d))
    chunk = max(min(8192, (1 << 26) // (h * pages)), 1)

    def assign():
        if backend.startswith('flash_'):
            from .flash_kmeans import flash_assign
            return flash_assign(features, centers, precision=backend[6:], spherical=spherical)
        bias = (torch.zeros_like(centers[..., 0]) if spherical
                else -0.5 * centers.pow(2).sum(-1))
        labels, best = [], []
        for start in range(0, n, chunk):
            scores = torch.bmm(features[:, start:start + chunk], centers.transpose(1, 2))
            if backend == 'triton':
                from .kmeans import score_max
                value, index = score_max(scores, bias)
            else:
                value, index = (scores + bias[:, None]).max(-1)
            labels.append(index)
            best.append(value)
        return torch.cat(labels, 1), torch.cat(best, 1)

    for _ in range(iterations):
        labels, best = assign()
        centers, counts = _bucket_mean(features, labels, pages)
        if spherical:
            centers = torch.nn.functional.normalize(centers, dim=-1)
        empty = counts == 0
        if bool(empty.any()):
            worst = best.argsort(dim=1)
            for head in empty.any(1).nonzero().flatten().tolist():
                targets = empty[head].nonzero().flatten()
                centers[head, targets] = features[head, worst[head, :targets.numel()]]
    return assign()[0]


def build_index(keys, covariance, config, physical_ids=None) -> PageIndex:
    """Build the kvpage Qmix partition and pack its logical slots into physical CSR."""
    n, h, d = keys.shape
    if covariance.shape != (h, d, d):
        raise ValueError('covariance must have shape [KV heads, head_dim, head_dim]')
    if n <= config.sinks:
        raise ValueError('qmix requires at least one context key after the excluded prefix')
    nc = n - config.sinks
    m = math.ceil(nc / config.page_size)
    if physical_ids is None:
        physical_ids = torch.arange(n, dtype=torch.int32, device=keys.device)
    if physical_ids.shape != (n,):
        raise ValueError('physical_ids must contain one address per context key')
    covariance = covariance.float()
    # The transform has one consumer: the keys go through it and are clustered by
    # Euclidean distance, which sees the factor only as `M @ M.T`, since
    # `||x @ M - y @ M||^2 == (x - y) @ M @ M.T @ (x - y).T`. Any factor of the
    # covariance therefore poses the same problem, and a Cholesky factor is one
    # triangular pass where cuSOLVER's small-batch eigh is dispatch bound: 0.15
    # ms against 8.3 for two 128x128 on a B200. A covariance too near singular
    # to factor keeps the eigenvalue route, which tolerates a zero.
    root, failed = torch.linalg.cholesky_ex(covariance)
    if bool(failed.any()):
        eig, vectors = torch.linalg.eigh(covariance)
        root = vectors * eig.clamp_min(0).sqrt()[:, None, :]
    raw = keys.transpose(0, 1).float()
    # Transform the full key axis before removing sinks, as the reference does.
    features = raw if config.identity else torch.bmm(raw, root)
    labels = lloyd(features[:, config.sinks:], m, config.iterations, config.spherical,
                   config.kmeans_backend)
    m = int(labels.max().item()) + 1
    raw = raw[:, config.sinks:]
    centroids, sizes = _bucket_mean(raw, labels, m)
    delta = raw - centroids.gather(1, labels[..., None].expand(-1, -1, d))
    square = (delta * torch.einsum('rnd,rde->rne', delta, covariance)).sum(-1)
    totals = square.new_zeros(h, m).scatter_add_(1, labels, square)
    spread = (totals / sizes.clamp_min(1)).clamp_min(0).sqrt()
    # Keep the reference's sqrt-then-divide order in the gate bonus.
    s_p = spread / math.sqrt(d)
    bonus = config.coefficient * (s_p.square() / 2.0 if config.square else s_p)
    slots = []
    for head in range(h):
        order = labels[head].flip(0).argsort(stable=True)
        logical = (nc - 1 - order) + config.sinks
        slots.append(physical_ids[logical])
    offsets = torch.nn.functional.pad(sizes.cumsum(-1).to(torch.int32), (1, 0))
    return PageIndex(centroids, spread.square() / d, bonus, offsets,
                     torch.stack(slots).int(), labels, n, config.sinks)


def page_order(q, index):
    h, m, d = index.centroids.shape
    if q.shape[-1] != d or q.shape[0] % h:
        raise ValueError('query heads must form whole KV groups')
    grouped = q.float().reshape(h, -1, d)
    scores = torch.einsum('rgd,rpd->rgp', grouped, index.centroids) / math.sqrt(d)
    scores = scores + index.bonus[:, None, :]
    scores = scores.masked_fill(index.sizes[:, None, :] == 0, -torch.inf)
    # Use the same device's PyTorch tie ordering as the source, including empty pages.
    return scores.softmax(-1).mean(1).argsort(dim=-1, descending=True)


def select_keys(q, index, budget):
    """Spend B on ranked pages, skipping empty pages. -1 is padding."""
    if budget < 0:
        raise ValueError('budget must be nonnegative')
    wanted = min(budget, index.slots.shape[1])
    output = index.slots.new_full((index.slots.shape[0], wanted), -1)
    if not wanted:
        return output
    rank = page_order(q, index)
    for head in range(len(output)):
        spent = 0
        for page in rank[head].tolist():
            start, end = index.offsets[head, page:page + 2].tolist()
            take = min(end - start, wanted - spent)
            if spent == wanted:
                break
            if take == 0:
                continue
            output[head, spent:spent + take] = index.slots[head, start:start + take]
            spent += take
    return output


def sparse_attention(q, k_pool, v_pool, selected, resident, tail):
    """Attention on selected context keys plus resident sinks and the open tail."""
    h = k_pool.shape[1]
    group = q.shape[0] // h
    output = []
    for head in range(h):
        ids = torch.cat((resident, selected[head][selected[head] >= 0], tail)).long()
        if not len(ids):
            raise ValueError("attention working set cannot be empty")
        queries = q[head * group : (head + 1) * group].float()
        logits = queries @ k_pool[ids, head].float().T / math.sqrt(q.shape[-1])
        output.append(logits.softmax(-1).to(v_pool.dtype) @ v_pool[ids, head])
    return torch.cat(output).to(q.dtype)
