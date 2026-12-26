"""Quest min/max page summaries with the shared softmax-mean GQA adaptation.

Algorithm: https://arxiv.org/abs/2406.10774, section 3.4.
Logical pages start after resident sinks. Only context is indexed; the complete
question/generated tail stays resident, matching this backend's PageKV policy.
"""
from dataclasses import dataclass
import math

import torch
import triton as tr
import triton.language as tl

from . import kernels


@dataclass
class QuestIndex:
    minimum: torch.Tensor
    maximum: torch.Tensor
    offsets: torch.Tensor
    slots: torch.Tensor
    context_length: int
    sinks: int
    page_size: int

    @property
    def sizes(self):
        return self.offsets[:, 1:] - self.offsets[:, :-1]


def build_index(keys, config, physical_ids=None):
    n, h, d = keys.shape
    if n <= config.sinks:
        raise ValueError('Quest requires context keys after the sink prefix')
    if physical_ids is None:
        physical_ids = torch.arange(n, device=keys.device, dtype=torch.int32)
    if physical_ids.shape != (n,):
        raise ValueError('physical_ids must have one address per context token')
    raw = keys[config.sinks:].transpose(0, 1)
    count = n - config.sinks
    pages = math.ceil(count / config.page_size)
    pad = pages * config.page_size - count
    shape = (h, pages, config.page_size, d)
    minimum = torch.nn.functional.pad(raw, (0, 0, 0, pad), value=float('inf')).reshape(shape).amin(2)
    maximum = torch.nn.functional.pad(raw, (0, 0, 0, pad), value=-float('inf')).reshape(shape).amax(2)
    offsets = (torch.arange(pages+1, device=keys.device, dtype=torch.int32)
               * config.page_size).clamp_max(count).expand(h, -1).contiguous()
    slots = physical_ids[config.sinks:].int().expand(h, -1).contiguous()
    return QuestIndex(minimum, maximum, offsets, slots, n, config.sinks, config.page_size)


def page_scores(q, index):
    """FP32 mathematical reference, before attention scaling or softmax."""
    h, _, d = index.minimum.shape
    grouped = q.float().reshape(h, -1, d)
    return (torch.bmm(grouped.clamp_min(0), index.maximum.float().transpose(1, 2))
            + torch.bmm(grouped.clamp_max(0), index.minimum.float().transpose(1, 2)))


def select_keys(q, index, budget):
    """Readable reference: select whole pages, padding incomplete pages with -1."""
    if budget < 0 or budget % index.page_size:
        raise ValueError('Quest requires a nonnegative whole-page budget')
    h, pages, d = index.minimum.shape
    output = index.slots.new_full((h, budget), -1)
    count = min(budget // index.page_size, pages)
    probability = (page_scores(q, index) / math.sqrt(d)).softmax(-1).mean(1)
    order = probability.argsort(dim=-1, descending=True, stable=True)[:, :count]
    for head in range(h):
        for rank, page in enumerate(order[head].tolist()):
            start, end = index.offsets[head, page:page+2].tolist()
            output[head, rank*index.page_size:rank*index.page_size+end-start] = index.slots[head, start:end]
    return output


@tr.jit
def _split_queries(Q, Packed, N: tl.constexpr, HEADS: tl.constexpr,
                   D: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                   S2: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, dim = pos // D, pos % D
    q = tl.load(Q + row // HEADS * S0 + row % HEADS * S1 + dim * S2, pos < N, 0)
    tl.store(Packed + row * (2 * D) + dim, tl.maximum(q, 0), pos < N)
    tl.store(Packed + row * (2 * D) + D + dim, tl.minimum(q, 0), pos < N)


def gate_plan(q, indexes, budget, *, dtype=torch.bfloat16):
    bs, heads, d = q.shape
    h = indexes[0].minimum.shape[0]
    page_size = indexes[0].page_size
    if bs != len(indexes) or heads % h or budget < 0 or budget % page_size:
        raise ValueError('Invalid Quest batch, GQA group or whole-page budget')
    if any(i.minimum.shape[0] != h or i.minimum.shape[-1] != d
           or i.page_size != page_size for i in indexes):
        raise ValueError('Quest batch must share head geometry and logical page size')
    group = heads // h
    # top-16 packing also works for small indices when padded to at least 16.
    width = max(16, tr.next_power_of_2(max(i.minimum.shape[1] for i in indexes)))
    summaries = torch.zeros(bs*h, width, 2*d, device=q.device, dtype=dtype)
    bonuses = []
    for row, idx in enumerate(indexes):
        m = idx.minimum.shape[1]
        summaries[row*h:(row+1)*h, :m, :d] = idx.maximum
        summaries[row*h:(row+1)*h, :m, d:] = idx.minimum
        bonuses.append(torch.zeros(h, m, device=q.device, dtype=torch.float32))
    vector = lambda values: torch.tensor(values, device=q.device, dtype=torch.int32)
    return dict(
        summaries=summaries,
        queries=torch.empty(bs*h, group, 2*d, device=q.device, dtype=dtype),
        scores=torch.empty(bs*h, group, width, device=q.device, dtype=dtype),
        probabilities=(torch.empty(bs*h, group, width, device=q.device, dtype=torch.float32)
                       if kernels.SPLIT_GATE_MIN_PAGES <= width <= kernels.MAX_FUSED_PAGES else None),
        bonuses=bonuses,  # Own the zero-bonus buffers referenced by the shared gate.
        pointers=torch.tensor([[bonus.data_ptr(), idx.offsets.data_ptr(), idx.slots.data_ptr()]
                               for bonus, idx in zip(bonuses, indexes)], device=q.device, dtype=torch.int64),
        pages=vector([i.minimum.shape[1] for i in indexes]),
        slotted=vector([i.slots.shape[1] for i in indexes]),
        limit=vector([min(budget, i.minimum.shape[1]*page_size) for i in indexes]),
    )


def batched_select_keys(q, indexes, budget, *, output=None, summaries=None, queries=None,
                        scores=None, probabilities=None, bonuses=None, pointers=None,
                        pages=None, slotted=None, limit=None):
    if summaries is None:
        plan = gate_plan(q, indexes, budget)
        return batched_select_keys(q, indexes, budget, output=output, **plan)
    bs, heads, d = q.shape
    h = indexes[0].minimum.shape[0]
    page_size = indexes[0].page_size
    if output is None:
        output = torch.empty(bs, h, budget, device=q.device, dtype=torch.int32)
    if budget == 0:
        return output
    if output.shape != (bs, h, budget):
        raise ValueError('Quest output must match batch, KV heads and token budget')
    _split_queries[(tr.cdiv(q.numel(), 256),)](
        q, queries, q.numel(), heads, d, *q.stride(), 256)
    torch.bmm(queries, summaries.transpose(1, 2), out=scores)
    if scores.shape[-1] <= kernels.MAX_FUSED_PAGES:
        return kernels.select_from_scores(scores, pointers, pages, slotted, limit,
            output, d, probabilities=probabilities, page_size=page_size)
    # Large-index fallback stays entirely on device and keeps Quest's scoring
    # and whole-page semantics. It never calls PageKV's centroid reference.
    output.fill_(-1)
    for row, idx in enumerate(indexes):
        m = idx.minimum.shape[1]
        prob = (scores[row*h:(row+1)*h, :, :m].float()/math.sqrt(d)).softmax(-1).mean(1)
        count = min(budget//page_size, m)
        order = prob.argsort(dim=-1, descending=True, stable=True)[:, :count]
        start = idx.offsets.gather(1, order)
        length = idx.sizes.gather(1, order)
        local = torch.arange(page_size, device=q.device)
        positions = start[..., None] + local
        address = idx.slots.gather(1, positions.flatten(1).clamp_max(idx.slots.shape[1]-1)).reshape(h, count, page_size)
        address.masked_fill_(local >= length[..., None], -1)
        output[row, :, :count*page_size] = address.flatten(1)
    return output
