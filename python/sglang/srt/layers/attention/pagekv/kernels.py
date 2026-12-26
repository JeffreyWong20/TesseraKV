"""GPU budget packing and decode kernels. No gathered K/V intermediate is written."""

import torch
import triton as tr
import triton.language as tl


from .reference import page_order

# The fused rank resolves ties toward the lower page id. That is exactly what
# this device's `torch.argsort(descending=True)` does from 33 elements up; below
# that its order is an artefact of a bitonic network and is not reproducible, so
# short indices keep using torch. Above the upper bound the ranking tile stops
# fitting in registers.
MIN_FUSED_PAGES = 33
MAX_FUSED_PAGES = 4096
SPLIT_GATE_MIN_PAGES = 4096


@tr.jit
def _pack_top_pages(key, Offsets, Slots, Selected, budget,
                    W: tl.constexpr, PB: tl.constexpr, PM: tl.constexpr,
                    PAGE_SIZE: tl.constexpr = 0):
    """Select 16 ranked pages at a time, stopping once their keys fill B.

    Packed keys are unique (score, inverse page id), so removing each selected
    prefix preserves full-sort order, including ties and a partial final page.
    Empty pages consume no budget and can be excluded before selection.
    """
    spent = tl.arange(0, PB)
    tl.store(Selected + spent, -1, spent < W)
    used = 0
    while used < budget:
        ranked = tl.topk(key, 16)
        live = ranked >= 0
        order = tl.where(live, PM - 1 - (ranked & 0xFFFFFFFF), 0).to(tl.int32)
        starts = tl.load(Offsets + order, live, 0)
        valid_sizes = tl.load(Offsets + order + 1, live, 0) - starts
        # Quest spends one full page of budget even for the partial final page.
        # Invalid positions remain -1; they must not buy an additional page.
        sizes = tl.where(live, PAGE_SIZE, 0) if PAGE_SIZE else valid_sizes
        cumulative = tl.cumsum(sizes)
        count = tl.sum(sizes, 0)
        local = spent - used
        lo = tl.full((PB,), 0, tl.int32)
        hi = tl.full((PB,), 16, tl.int32)
        for _ in range(5):
            mid = (lo + hi) // 2
            right = (mid < 16) & (tl.gather(cumulative, tl.minimum(mid, 15), 0) <= local)
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(right, hi, mid)
        page = tl.minimum(lo, 15)
        active = (spent < budget) & (local >= 0) & (local < count)
        within = local - tl.gather(cumulative - sizes, page, 0)
        readable = active
        if PAGE_SIZE:
            readable = active & (within < tl.gather(valid_sizes, page, 0))
        address = tl.load(Slots + tl.gather(starts, page, 0) + within,
                          readable, -1)
        tl.store(Selected + spent, address, active & (spent < W))
        used += count
        key = tl.where(key < tl.min(ranked, 0), key, -1)


@tr.jit
def _select(Order, Offsets, Slots, Selected, M: tl.constexpr, N: tl.constexpr,
            B: tl.constexpr, W: tl.constexpr, PM: tl.constexpr, PB: tl.constexpr,
            LOGM: tl.constexpr):
    h = tl.program_id(0)
    rank = tl.arange(0, PM)
    order = tl.load(Order + h * M + rank, rank < M, 0)
    begin = tl.load(Offsets + h * (M + 1) + order)
    end = tl.load(Offsets + h * (M + 1) + order + 1)
    sizes = tl.where(rank < M, end - begin, 0)
    # Empty pages cost zero; later live pages still receive remaining budget.
    cumulative = tl.cumsum(sizes)
    b = tl.arange(0, PB)
    lo = tl.full((PB,), 0, tl.int32)
    hi = tl.full((PB,), PM, tl.int32)
    for _ in range(LOGM):
        mid = (lo + hi) // 2
        count = tl.gather(cumulative, tl.minimum(mid, PM - 1), 0)
        right = (mid < PM) & (count <= b)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    page = tl.minimum(lo, PM - 1)
    page_begin = tl.gather(begin, page, 0)
    prior = tl.gather(cumulative - sizes, page, 0)
    address = tl.load(Slots + h * N + page_begin + b - prior,
                      (b < B) & (b < tl.sum(sizes, 0)), -1)
    tl.store(Selected + h * W + b, address, b < W)


@tr.jit
def _gate(Scores, Bonus, Offsets, Slots, Selected,
          G: tl.constexpr, D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
          B: tl.constexpr, W: tl.constexpr, PM: tl.constexpr, PB: tl.constexpr,
          BG: tl.constexpr, LOGM: tl.constexpr):
    """Select ranked page prefixes and spend the budget in one launch.

    Reproduces `page_order` followed by `_select`: the bonus, the empty-page
    mask, a per-query-head softmax, the mean over the GQA group, and a
    descending prefix. Ties go to the lower page id, which is the order
    `torch.argsort(descending=True)` itself produces.
    """
    h = tl.program_id(0)
    g, page = tl.arange(0, BG), tl.arange(0, PM)
    live = page < M
    begin = tl.load(Offsets + h * (M + 1) + page, live, 0)
    end = tl.load(Offsets + h * (M + 1) + page + 1, live, 0)
    logits = tl.load(Scores + (h * G + g[:, None]) * M + page[None, :],
                     (g[:, None] < G) & live[None, :], 0.).to(tl.float32) / (D ** 0.5)
    logits += tl.load(Bonus + h * M + page, live, 0.)[None, :]
    logits = tl.where((g[:, None] < G) & (live & (end > begin))[None, :],
                      logits, -float('inf'))
    # Rows padding BG out to a power of two are all -inf; keep them from
    # turning the shift and the normalisation into NaN.
    top = tl.where(g < G, tl.max(logits, 1), 0.)
    weights = tl.exp(logits - top[:, None])
    prob = tl.sum(weights / tl.maximum(tl.sum(weights, 1), 1.)[:, None], 0) / G
    # Probabilities are nonnegative, so their bit patterns order as unsigned
    # integers; the complemented page id in the low word breaks ties.
    key = (prob.to(tl.uint32, bitcast=True).to(tl.int64) << 32) | (PM - 1 - page).to(tl.int64)
    _pack_top_pages(tl.where(live & (end > begin), key, -1), Offsets + h * (M + 1),
                    Slots + h * N, Selected + h * W, B, W, PB, PM)


def select_keys(q, index, budget, *, output=None, workspace=None):
    """Rank pages against `q` and pack the budget into physical addresses.

    The float32 page product stays in cuBLAS, so the ranked scores are the
    reference's own; everything after it is one kernel instead of seven torch
    launches and a full argsort, which at these sizes are all launch bound.
    """
    if budget < 0:
        raise ValueError('budget must be nonnegative')
    h, m, d = index.centroids.shape
    b = min(budget, index.slots.shape[1])
    # A caller batching several requests gives one row per KV head, as wide as
    # the budget; a request whose index is shorter pads the rest with -1.
    width = b if output is None else output.shape[-1]
    if output is None:
        output = torch.empty((h, width), device=q.device, dtype=torch.int32)
    if not width:
        return output
    if q.shape[-1] != d or q.shape[0] % h:
        raise ValueError('query heads must form whole KV groups')
    if width < b:
        raise ValueError('selection buffer is narrower than the budget it must hold')
    pm, pb = tr.next_power_of_2(m), tr.next_power_of_2(width)
    if not (MIN_FUSED_PAGES <= m and pm <= MAX_FUSED_PAGES):
        order = page_order(q, index)
        _select[(h,)](order, index.offsets, index.slots, output, m, index.slots.shape[1],
                      b, width, pm, pb, pm.bit_length(),
                      num_warps=4 if m <= 1024 else 8)
        return output
    group = q.shape[0] // h
    scores = workspace
    if scores is None:
        scores = torch.empty((h, group, m), device=q.device, dtype=torch.float32)
    torch.bmm(q.float().reshape(h, group, d), index.centroids.transpose(1, 2), out=scores)
    _gate[(h,)](scores, index.bonus, index.offsets, index.slots, output,
                group, d, m, index.slots.shape[1], b, width, pm, pb,
                tr.next_power_of_2(group), pm.bit_length(), num_warps=8)
    return output


@tr.jit
def _batched_gate(Scores, Pointers, Selected, Pages, Slotted, Limit,
                  H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                  W: tl.constexpr, PM: tl.constexpr, PB: tl.constexpr,
                  BG: tl.constexpr, LOGM: tl.constexpr, PAGE_SIZE: tl.constexpr = 0):
    """`_gate` for a whole decode batch. Page counts differ per request, so the
    index tensors arrive as one pointer per request rather than as a stack."""
    b, h = tl.program_id(0), tl.program_id(1)
    m = tl.load(Pages + b)
    n = tl.load(Slotted + b)
    budget = tl.load(Limit + b)
    # Scores come from one product into a padded buffer, so they are reached by
    # stride; the index tensors keep their own page counts and stay pointers.
    scores = Scores + (b * H + h) * G * PM
    bonus = tl.load(Pointers + b * 3).to(tl.pointer_type(tl.float32))
    offsets = tl.load(Pointers + b * 3 + 1).to(tl.pointer_type(tl.int32))
    slots = tl.load(Pointers + b * 3 + 2).to(tl.pointer_type(tl.int32))
    g, page = tl.arange(0, BG), tl.arange(0, PM)
    live = page < m
    begin = tl.load(offsets + h * (m + 1) + page, live, 0)
    end = tl.load(offsets + h * (m + 1) + page + 1, live, 0)
    logits = tl.load(scores + g[:, None] * PM + page[None, :],
                     (g[:, None] < G) & live[None, :], 0.).to(tl.float32) / (D ** 0.5)
    logits += tl.load(bonus + h * m + page, live, 0.)[None, :]
    logits = tl.where((g[:, None] < G) & (live & (end > begin))[None, :],
                      logits, -float('inf'))
    top = tl.where(g < G, tl.max(logits, 1), 0.)
    weights = tl.exp(logits - top[:, None])
    prob = tl.sum(weights / tl.maximum(tl.sum(weights, 1), 1.)[:, None], 0) / G
    key = (prob.to(tl.uint32, bitcast=True).to(tl.int64) << 32) | (PM - 1 - page).to(tl.int64)
    _pack_top_pages(tl.where(live & (end > begin), key, -1), offsets + h * (m + 1),
                    slots + h * n, Selected + (b * H + h) * W, budget, W, PB, PM, PAGE_SIZE)


@tr.jit
def _gate_softmax(Scores, Pointers, Pages, Prob,
                H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                PM: tl.constexpr):
    bh, g = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    m = tl.load(Pages + b)
    bonus = tl.load(Pointers + b * 3).to(tl.pointer_type(tl.float32))
    offsets = tl.load(Pointers + b * 3 + 1).to(tl.pointer_type(tl.int32)) + h * (m + 1)
    p = tl.arange(0, PM)
    begin = tl.load(offsets + p, p < m, 0)
    end = tl.load(offsets + p + 1, p < m, 0)
    logits = tl.load(Scores + (bh * G + g) * PM + p, p < m, 0).to(tl.float32) / (D ** 0.5)
    logits += tl.load(bonus + h * m + p, p < m, 0)
    logits = tl.where((p < m) & (end > begin), logits, -float('inf'))
    weights = tl.exp(logits - tl.max(logits, 0))
    prob = weights / tl.sum(weights, 0)
    tl.store(Prob + (bh * G + g) * PM + p, prob)


@tr.jit
def _gate_select(Prob, Pointers, Selected, Pages, Slotted, Limit,
                H: tl.constexpr, G: tl.constexpr, W: tl.constexpr,
                PM: tl.constexpr, PB: tl.constexpr, BG: tl.constexpr,
                PAGE_SIZE: tl.constexpr = 0):
    b, h = tl.program_id(0), tl.program_id(1)
    m, n, budget = tl.load(Pages + b), tl.load(Slotted + b), tl.load(Limit + b)
    offsets = tl.load(Pointers + b * 3 + 1).to(tl.pointer_type(tl.int32)) + h * (m + 1)
    slots = tl.load(Pointers + b * 3 + 2).to(tl.pointer_type(tl.int32)) + h * n
    g, p = tl.arange(0, BG), tl.arange(0, PM)
    prob = tl.load(Prob + ((b * H + h) * G + g[:, None]) * PM + p[None, :],
                   g[:, None] < G, 0).to(tl.float32)
    prob = tl.sum(prob, 0) / G
    begin = tl.load(offsets + p, p < m, 0)
    end = tl.load(offsets + p + 1, p < m, 0)
    key = (prob.to(tl.uint32, bitcast=True).to(tl.int64) << 32) | (PM - 1 - p).to(tl.int64)
    _pack_top_pages(tl.where((p < m) & (end > begin), key, -1), offsets, slots,
                    Selected + (b * H + h) * W, budget, W, PB, PM, PAGE_SIZE)


def gate_plan(q, indexes, budget, *, dtype=torch.float32):
    """The device-side schedule of `batched_select_keys`, and the buffers it
    reads. Valid while this exact set of indexes is running.

    Page counts differ per request, so the centroids are copied once into one
    padded buffer that a single product can score. The copy happens here, when
    the running set changes, not on the decode path.
    FP32 is the oracle path. Serving uses BF16 centroids and GEMM output,
    followed by FP32 gate arithmetic; long indices split softmax by query head.
    """
    rows = len(indexes)
    h, _, d = indexes[0].centroids.shape
    group = q.shape[1] // h
    # Padded to the power of two the ranking tile already needs, so one stride
    # serves both the product and the kernel.
    width = tr.next_power_of_2(max(index.centroids.shape[1] for index in indexes))
    centroids = torch.zeros((rows * h, width, d), device=q.device, dtype=dtype)
    for row, index in enumerate(indexes):
        centroids[row * h:(row + 1) * h, :index.centroids.shape[1]] = index.centroids
    where = lambda pick: torch.tensor([pick(i) for i in indexes], dtype=torch.int32,
                                      device=q.device)
    return {
        'centroids': centroids,
        'scores': torch.empty((rows * h, group, width), device=q.device,
                              dtype=dtype),
        'probabilities': (torch.empty((rows * h, group, width), device=q.device,
                                     dtype=torch.float32)
                          if dtype == torch.bfloat16 and SPLIT_GATE_MIN_PAGES <= width <= MAX_FUSED_PAGES
                          else None),
        'pointers': torch.tensor(
            [[indexes[r].bonus.data_ptr(), indexes[r].offsets.data_ptr(),
              indexes[r].slots.data_ptr()] for r in range(rows)],
            dtype=torch.int64, device=q.device),
        'pages': where(lambda i: i.centroids.shape[1]),
        'slotted': where(lambda i: i.slots.shape[1]),
        'limit': where(lambda i: min(budget, i.slots.shape[1])),
    }


def batched_select_keys(q, indexes, budget, *, output=None, pointers=None,
                        pages=None, slotted=None, limit=None, scores=None,
                        centroids=None, probabilities=None):
    """Score pages and pack each request's budget with a fused or split gate.

    `q` is [batch, query heads, head dim] and `indexes` one `PageIndex` per row.
    One cuBLAS batched matmul uses the dtype chosen by `gate_plan`. Gate
    arithmetic stays FP32, including when scores are stored in BF16.
    """
    bs = len(indexes)
    h, _, d = indexes[0].centroids.shape
    group = q.shape[1] // h
    width = budget if output is None else output.shape[-1]
    if output is None:
        output = torch.empty((bs, h, width), device=q.device, dtype=torch.int32)
    if not width:
        return output
    counts = [index.centroids.shape[1] for index in indexes]
    pm = tr.next_power_of_2(max(counts))
    if pm > MAX_FUSED_PAGES or min(counts) < MIN_FUSED_PAGES:
        for row, index in enumerate(indexes):
            select_keys(q[row], index, budget, output=output[row])
        return output
    if pointers is None:
        plan = gate_plan(q, indexes, budget)
        centroids, scores, pointers = plan['centroids'], plan['scores'], plan['pointers']
        pages, slotted, limit = plan['pages'], plan['slotted'], plan['limit']
        probabilities = plan['probabilities']
    torch.bmm(q.to(centroids.dtype).reshape(bs * h, group, d), centroids.transpose(1, 2), out=scores)
    return select_from_scores(scores, pointers, pages, slotted, limit, output, d,
                              probabilities=probabilities)


def select_from_scores(scores, pointers, pages, slotted, limit, output, dim,
                       *, probabilities=None, page_size=0):
    """Shared FP32 softmax/GQA mean/top-k for PageKV and whole-page Quest."""
    bs, group, pm = pages.numel(), scores.shape[1], scores.shape[2]
    h, width = scores.shape[0] // bs, output.shape[-1]
    if probabilities is None:
        _batched_gate[(bs, h)](scores, pointers, output, pages, slotted, limit, h, group,
                               dim, width, pm, tr.next_power_of_2(width),
                               tr.next_power_of_2(group), pm.bit_length(), page_size, num_warps=8)
    else:
        _gate_softmax[(bs * h, group)](scores, pointers, pages, probabilities,
                                       h, group, dim, pm, num_warps=4)
        _gate_select[(bs, h)](probabilities, pointers, output, pages, slotted, limit,
                              h, group, width, pm, tr.next_power_of_2(width),
                              tr.next_power_of_2(group), page_size, num_warps=8)
    return output


@tr.jit
def _attention(Q, K, V, Selected, Table, Rows, Context, Length, Part, Lse,
               H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, TS: tl.constexpr,
               B: tl.constexpr, SINKS: tl.constexpr, QB: tl.constexpr,
               QH: tl.constexpr, QS: tl.constexpr, BD: tl.constexpr,
               BG: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr,
               BN: tl.constexpr = 64):
    h, split, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq = tl.load(Length + b)
    # A runtime context boundary also stops the kernel recompiling per request:
    # as a constexpr every distinct prompt length was its own specialization.
    context = tl.maximum(0, seq - WINDOW) if WINDOW else tl.load(Context + b)
    total = SINKS + B + seq - context
    table = Table + tl.load(Rows + b).to(tl.int64) * TS
    g, d = tl.arange(0, BG), tl.arange(0, BD)
    q = tl.load(Q + b * QB + (h * G + g[:, None]) * QH + d[None, :] * QS,
                (g[:, None] < G) & (d[None, :] < D), 0)
    maximum = tl.full((BG,), -float('inf'), tl.float32)
    denom = tl.full((BG,), 0., tl.float32)
    acc = tl.full((BG, BD), 0., tl.float32)
    for start in range(split * BN, total, SPLITS * BN):
        n = start + tl.arange(0, BN)
        selected = tl.load(Selected + (b * H + h) * B + n - SINKS,
                           (n >= SINKS) & (n < SINKS + B) & (n < total), 0)
        logical = tl.where(n < SINKS, n, context + n - SINKS - B)
        dense = tl.load(table + logical, ((n < SINKS) | (n >= SINKS + B)) & (n < total), 0)
        # Physical token IDs fit int32; large KV element offsets may not.
        address = tl.where((n >= SINKS) & (n < SINKS + B), selected, dense).to(tl.int64)
        k = tl.load(K + (address[None, :] * H + h) * D + d[:, None],
                    (n[None, :] < total) & (address[None, :] >= 0) & (d[:, None] < D), 0)
        logits = tl.dot(q, k) * (D ** -0.5)
        logits = tl.where((n[None, :] < total) & (address[None, :] >= 0), logits, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        correction = tl.exp(maximum - safe_max)
        weights = tl.exp(logits - safe_max[:, None])
        v = tl.load(V + (address[:, None] * H + h) * D + d[None, :],
                    (n[:, None] < total) & (address[:, None] >= 0) & (d[None, :] < D), 0)
        acc = acc * correction[:, None] + tl.dot(weights.to(v.dtype), v)
        denom = denom * correction + tl.sum(weights, 1)
        maximum = new_max
    out = acc / tl.maximum(denom[:, None], 1.e-30)
    row = (b * H + h) * G + g
    tl.store(Part + (row[:, None] * SPLITS + split) * D + d[None, :],
             out, (g[:, None] < G) & (d[None, :] < D))
    tl.store(Lse + row * SPLITS + split,
             tl.where(denom > 0, maximum + tl.log(denom), -float('inf')), g < G)


@tr.jit
def _merge(Part, Lse, Out, D: tl.constexpr, SPLITS: tl.constexpr,
           BD: tl.constexpr, BS: tl.constexpr):
    head = tl.program_id(0)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    lse = tl.load(Lse + head * SPLITS + s, s < SPLITS, -float('inf'))
    weight = tl.exp(lse - tl.max(lse, 0))
    part = tl.load(Part + (head * SPLITS + s[:, None]) * D + d[None, :],
                   (s[:, None] < SPLITS) & (d[None, :] < D), 0)
    out = tl.sum(part * weight[:, None], 0) / tl.sum(weight, 0)
    tl.store(Out + head * D + d, out, d < D)


def batched_sparse_attention(q, k_pool, v_pool, selected, table, rows, context,
                             length, sinks, *, output=None, workspace=None,
                             splits=16, window=0):
    """Split-K GQA attention for a whole decode batch in one pair of launches.

    `q` is [batch, query heads, head dim] and `selected` [batch, KV heads,
    budget]. `table` is the shared page table, `rows` each request's row in it,
    and `context` and `length` its boundary and its sequence length. With
    supplied buffers this path is allocation-free and CUDA-graph compatible;
    `rows`, `context` and `length` may change between replays.
    """
    bs, hq, d = q.shape
    h = k_pool.shape[1]
    group = hq // h
    if output is None:
        output = torch.empty_like(q, memory_format=torch.contiguous_format)
    if workspace is None:
        workspace = (torch.empty((bs * hq, splits, d), dtype=torch.float32, device=q.device),
                     torch.empty((bs * hq, splits), dtype=torch.float32, device=q.device))
    partial, lse = workspace
    _attention[(h, splits, bs)](
        q, k_pool, v_pool, selected, table, rows, context, length, partial, lse,
        h, group, d, table.stride(0) if table.ndim > 1 else 0,
        selected.shape[-1], sinks,
        q.stride(0), q.stride(1), q.stride(2), tr.next_power_of_2(d),
        max(16, tr.next_power_of_2(group)), splits, window, num_warps=4)
    _merge[(bs * hq,)](partial, lse, output, d, splits, tr.next_power_of_2(d),
                       tr.next_power_of_2(splits))
    return output


def sparse_attention(q, k_pool, v_pool, selected, table, context_length, sinks,
                     *, length=None, output=None, workspace=None, splits=16, window=0):
    """One request, through the batched path."""
    if length is None:
        length = torch.tensor([len(table)], dtype=torch.int32, device=q.device)
    rows = torch.zeros(1, dtype=torch.int32, device=q.device)
    context = torch.full((1,), context_length, dtype=torch.int32, device=q.device)
    out = batched_sparse_attention(
        q[None], k_pool, v_pool, selected[None], table, rows, context, length,
        sinks, output=None if output is None else output[None],
        workspace=workspace, splits=splits, window=window)
    return out[0]
