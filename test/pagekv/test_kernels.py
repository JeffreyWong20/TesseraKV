import pytest
import torch

from pagekv_port import kernels
from pagekv_port.reference import (
    PagingConfig, build_index, select_keys, sparse_attention,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('budget', [0, 1000])
def test_resident_sinks_survive_graph_replay_and_full_budget_recovers_dense(budget):
    # A permuted page table catches accidentally reading physical slots 0..3.
    torch.manual_seed(153)
    n, context = 149, 131
    table = torch.randperm(n, device='cuda').int()
    keys = torch.randn(n, 2, 64, device='cuda', dtype=torch.bfloat16)
    values = torch.zeros_like(keys)
    query = torch.randn(8, 64, device='cuda', dtype=keys.dtype)
    cfg = PagingConfig(budget=budget)
    assert cfg.resident_sinks
    index = build_index(keys[table[:context]], torch.eye(64, device='cuda').repeat(2, 1, 1),
                        cfg, table[:context])
    selected = kernels.select_keys(query, index, budget)
    assert not torch.isin(selected, table[:cfg.sinks]).any(), 'sinks must not consume B'
    output = torch.empty_like(query)
    length = torch.tensor([n], device='cuda', dtype=torch.int32)
    def run():
        kernels.sparse_attention(query, keys, values, selected, table, context, cfg.sinks,
                                 length=length, output=output)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    values[table[:cfg.sinks]] = 10
    graph.replay()
    ids = table if budget >= context else torch.cat((table[:cfg.sinks], table[context:]))
    k = keys[ids].repeat_interleave(4, dim=1).transpose(0, 1)
    v = values[ids].repeat_interleave(4, dim=1).transpose(0, 1)
    expected = torch.nn.functional.scaled_dot_product_attention(query[:, None], k, v)[:, 0]
    torch.testing.assert_close(output, expected, atol=.004, rtol=.02)
    assert (output > 0).all(), 'masking sinks would erase the only nonzero values'


@pytest.mark.parametrize('group,budget,dtype', [
    (1, 0, torch.float16), (3, 17, torch.float16), (4, 129, torch.bfloat16),
    (8, 1000, torch.bfloat16), (16, 31, torch.bfloat16),
])
def test_sparse_decode_matches_reference_with_gqa_partial_pages_and_open_tail(group, budget, dtype):
    torch.manual_seed(8)
    h, d, n, ctx = 2, 64, 389, 311
    k = torch.randn(n, h, d, device='cuda', dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(h * group, d * 2, device='cuda', dtype=dtype)[:, ::2]
    table = torch.randperm(n, device='cuda').int()
    idx = build_index(k[table[:ctx]], torch.eye(d, device='cuda').repeat(h, 1, 1),
                      PagingConfig(page_size=23), table[:ctx])
    selected = kernels.select_keys(q, idx, budget)
    torch.testing.assert_close(selected, select_keys(q, idx, budget))
    result = kernels.sparse_attention(q, k, v, selected, table, ctx, 0)
    expected = sparse_attention(q, k, v, selected, table[:0], table[ctx:])
    torch.testing.assert_close(result, expected, atol=0.004, rtol=0.02)


def test_empty_pages_and_ties_follow_torch_source_order():
    k = torch.ones(91, 1, 64, device='cuda', dtype=torch.float16)
    idx = build_index(k, torch.eye(64, device='cuda')[None], PagingConfig(page_size=4))
    q = torch.ones(4, 64, device='cuda', dtype=torch.float16)
    torch.testing.assert_close(kernels.select_keys(q, idx, 19), select_keys(q, idx, 19))
    idx.bonus.zero_()
    idx.centroids.zero_()  # all nonempty pages tie exactly
    torch.testing.assert_close(kernels.select_keys(q, idx, 31), select_keys(q, idx, 31))


def test_graph_replay_reads_new_query_and_newly_appended_tail_tokens():
    torch.manual_seed(2)
    k = torch.randn(219, 2, 64, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(8, 64, device='cuda', dtype=k.dtype)
    table = torch.randperm(219, device='cuda').int()
    idx = build_index(k[table[:151]], torch.eye(64, device='cuda').repeat(2, 1, 1),
                      PagingConfig(page_size=13), table[:151])
    length = torch.tensor([177], device='cuda', dtype=torch.int32)
    selected = kernels.select_keys(q, idx, 23)
    output = torch.empty_like(q)
    workspace = (torch.empty(8, 16, 64, device='cuda'), torch.empty(8, 16, device='cuda'))
    def run():
        kernels.select_keys(q, idx, 23, output=selected)
        kernels.sparse_attention(q, k, v, selected, table, 151, 0,
                                 length=length, output=output, workspace=workspace)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.copy_(torch.randn_like(q))
    length.fill_(219)
    graph.replay()
    expected_ids = select_keys(q, idx, 23)
    expected = sparse_attention(q, k, v, expected_ids, table[:0], table[151:])
    torch.testing.assert_close(selected, expected_ids)
    torch.testing.assert_close(output, expected, atol=0.004, rtol=0.02)


def test_long_page_ranking_and_128_dimension_attention_match_reference():
    torch.manual_seed(82)
    k = torch.randn(2401, 2, 128, device='cuda', dtype=torch.bfloat16)
    v, q = torch.randn_like(k), torch.randn(8, 128, device='cuda', dtype=k.dtype)
    table = torch.randperm(len(k), device='cuda').int()
    idx = build_index(k[table[:2053]], torch.eye(128, device='cuda').repeat(2, 1, 1),
                      PagingConfig(page_size=7, iterations=2), table[:2053])
    selected = kernels.select_keys(q, idx, 513)
    torch.testing.assert_close(selected, select_keys(q, idx, 513))
    out = kernels.sparse_attention(q, k, v, selected, table, 2053, 0)
    expected = sparse_attention(q, k, v, selected, table[:0], table[2053:])
    torch.testing.assert_close(out, expected, atol=0.004, rtol=0.02)


def test_local_attention_preserves_its_original_window():
    torch.manual_seed(26)
    k = torch.randn(111, 2, 64, device='cuda', dtype=torch.bfloat16)
    v, q = torch.randn_like(k), torch.randn(8, 64, device='cuda', dtype=k.dtype)
    table = torch.randperm(len(k), device='cuda').int()
    empty = torch.empty(2, 0, device='cuda', dtype=torch.int32)
    result = kernels.sparse_attention(q, k, v, empty, table, 0, 0, window=37)
    expected = sparse_attention(q, k, v, empty, table[:0], table[-37:])
    torch.testing.assert_close(result, expected, atol=0.004, rtol=0.02)


@pytest.mark.parametrize('context', [5, 22])
@pytest.mark.parametrize('budget', [7, 100])
def test_short_context_masks_sinks_and_keeps_tail_and_partial_single_page(context, budget):
    torch.manual_seed(61)
    k = torch.randn(71, 2, 128, device='cuda', dtype=torch.bfloat16)
    v, q = torch.randn_like(k), torch.randn(8, 128, device='cuda', dtype=k.dtype)
    table = torch.randperm(len(k), device='cuda').int()
    idx = build_index(k[table[:context]], torch.eye(128, device='cuda').repeat(2, 1, 1),
                      PagingConfig(page_size=64), table[:context])
    selected = kernels.select_keys(q, idx, budget)
    torch.testing.assert_close(selected, select_keys(q, idx, budget))
    actual = kernels.sparse_attention(q, k, v, selected, table, context, 0)
    expected = sparse_attention(q, k, v, selected, table[:0], table[context:])
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.02)




def test_graph_empty_page_does_not_starve_later_pages_or_poison_tail():
    from test_reference import empty_page_index
    index = empty_page_index('cuda', 64)
    # CUDA argsort can order equal probabilities differently from CPU. Place
    # the empty page at the first zero-probability rank on this device.
    tie_order = torch.tensor([[1., 0., 0.]], device='cuda').argsort(-1, descending=True)
    if int(tie_order[0, 1]) == 2:
        index.centroids[:, [1, 2]] = index.centroids[:, [2, 1]]
        index.offsets[0] = torch.tensor([0, 64, 129, 129], device='cuda')
    q = torch.zeros(1, 64, device='cuda', dtype=torch.bfloat16)
    q[:, 0] = 1
    k = torch.zeros(140, 1, 64, device='cuda', dtype=q.dtype)
    v = torch.zeros_like(k)
    v[:4] = 100
    v[133:] = 1
    table = torch.arange(140, device='cuda').int()
    selected = kernels.select_keys(q, index, 100)
    length = torch.tensor([137], device='cuda', dtype=torch.int32)
    output = torch.empty_like(q)
    def run():
        kernels.select_keys(q, index, 100, output=selected)
        kernels.sparse_attention(q, k, v, selected, table, 133, 0, length=length, output=output)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    length.fill_(140)
    graph.replay()
    assert (selected >= 0).all()
    assert selected.unique().numel() == 100
    torch.testing.assert_close(output.float(), torch.full_like(output.float(), 7 / 107), atol=.001, rtol=.01)


@pytest.mark.parametrize('group', [1, 3, 4, 5, 8])
@pytest.mark.parametrize('page_size,budget', [(9, 61), (7, 512), (3, 128)])
def test_fused_gate_matches_reference_for_every_gqa_group_width(group, page_size, budget):
    # A group that is not a power of two pads the ranking tile with all -inf
    # rows; they must not reach the softmax normalisation.
    torch.manual_seed(37)
    h, d, n, ctx = 2, 64, 419, 353
    k = torch.randn(n, h, d, device='cuda', dtype=torch.bfloat16)
    q = torch.randn(h * group, d, device='cuda', dtype=k.dtype)
    table = torch.randperm(n, device='cuda').int()
    idx = build_index(k[table[:ctx]], torch.eye(d, device='cuda').repeat(h, 1, 1),
                      PagingConfig(page_size=page_size), table[:ctx])
    assert idx.centroids.shape[1] >= kernels.MIN_FUSED_PAGES, 'meant to exercise the fused rank'
    torch.testing.assert_close(kernels.select_keys(q, idx, budget), select_keys(q, idx, budget))


def test_fused_rank_breaks_exact_ties_the_way_torch_argsort_does():
    torch.manual_seed(31)
    k = torch.randn(400, 1, 64, device='cuda', dtype=torch.float16)
    idx = build_index(k, torch.eye(64, device='cuda')[None], PagingConfig(page_size=4))
    q = torch.ones(4, 64, device='cuda', dtype=torch.float16)
    assert idx.centroids.shape[1] >= kernels.MIN_FUSED_PAGES
    idx.bonus.zero_()
    idx.centroids.zero_()  # every nonempty page ties exactly
    torch.testing.assert_close(kernels.select_keys(q, idx, 97), select_keys(q, idx, 97))


def test_torch_descending_argsort_is_stable_at_the_fused_page_threshold():
    # The fused rank sends ties to the lower page id. `select_keys` may only
    # take it where torch agrees, so pin the size at which torch starts to.
    for m in (kernels.MIN_FUSED_PAGES, kernels.MIN_FUSED_PAGES + 1, 512):
        scores = torch.zeros(1, m, device='cuda')
        scores[0, 0] = 1.
        tied = scores.argsort(-1, descending=True)[0, 1:].tolist()
        assert tied == sorted(tied), f'torch ties are no longer stable at {m} pages'


def test_fused_gate_survives_graph_replay_against_a_new_query():
    torch.manual_seed(11)
    h, d, n, ctx = 2, 64, 613, 501
    k = torch.randn(n, h, d, device='cuda', dtype=torch.bfloat16)
    q = torch.randn(h * 4, d, device='cuda', dtype=k.dtype)
    table = torch.randperm(n, device='cuda').int()
    idx = build_index(k[table[:ctx]], torch.eye(d, device='cuda').repeat(h, 1, 1),
                      PagingConfig(page_size=5), table[:ctx])
    assert idx.centroids.shape[1] >= kernels.MIN_FUSED_PAGES
    selected = kernels.select_keys(q, idx, 73)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kernels.select_keys(q, idx, 73, output=selected)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.select_keys(q, idx, 73, output=selected)
    q.copy_(torch.randn_like(q))
    graph.replay()
    torch.testing.assert_close(selected, select_keys(q, idx, 73))


@pytest.mark.parametrize('window', [0, 41])
def test_batched_decode_equals_one_call_per_request(window):
    # Requests differ in context boundary, sequence length and page table row,
    # which is everything the batched launch has to read per program.
    torch.manual_seed(5)
    h, d, group, rows, pool = 2, 64, 4, 5, 997
    k = torch.randn(pool, h, d, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(rows, h * group, d, device='cuda', dtype=k.dtype)
    table = torch.stack([torch.randperm(pool, device='cuda')[:401].int() for _ in range(rows)])
    context = torch.tensor([151, 200, 97, 301, 151], device='cuda', dtype=torch.int32)
    length = torch.tensor([233, 305, 141, 401, 190], device='cuda', dtype=torch.int32)
    budget = 0 if window else 37
    selected = torch.stack([
        torch.stack([torch.randperm(90, device='cuda')[:budget].int() for _ in range(h)])
        for _ in range(rows)]) if budget else torch.empty((rows, h, 0), dtype=torch.int32, device='cuda')
    sinks = 0 if window else 4
    batched = kernels.batched_sparse_attention(
        q, k, v, selected, table, torch.arange(rows, device='cuda', dtype=torch.int32),
        context, length, sinks, window=window)
    for r in range(rows):
        one = kernels.sparse_attention(q[r], k, v, selected[r], table[r], int(context[r]),
                                       sinks, length=length[r:r + 1], window=window)
        torch.testing.assert_close(batched[r], one, rtol=0, atol=0)


def test_batched_gate_equals_one_call_per_request():
    # Page counts differ per request, which is what the batched gate has to
    # carry as a pointer per row rather than as a stack.
    torch.manual_seed(19)
    h, d, group = 2, 64, 4
    contexts = [401, 613, 397, 509]
    q = torch.randn(len(contexts), h * group, d, device='cuda', dtype=torch.bfloat16)
    indexes = []
    for n in contexts:
        k = torch.randn(n, h, d, device='cuda', dtype=torch.bfloat16)
        indexes.append(build_index(k, torch.eye(d, device='cuda').repeat(h, 1, 1),
                                   PagingConfig(page_size=5)))
    assert min(i.centroids.shape[1] for i in indexes) >= kernels.MIN_FUSED_PAGES
    assert len(set(i.centroids.shape[1] for i in indexes)) > 1, 'meant to be ragged'
    batched = kernels.batched_select_keys(q, indexes, 71)
    for row, index in enumerate(indexes):
        torch.testing.assert_close(batched[row], select_keys(q[row], index, 71))



def test_fused_and_batched_gate_skip_empty_pages_without_losing_budget():
    from pagekv_port.reference import PageIndex
    # Force the fused path: zero-probability empty pages rank before a live
    # underflowed page. That final page still owns the remaining 36 keys.
    pages, dim = 40, 64
    centers = torch.zeros(1, pages, dim, device='cuda')
    centers[0, 0, 0], centers[0, -1, 0] = 8000., -8000.
    sizes = torch.zeros(1, pages, dtype=torch.int32, device='cuda')
    sizes[0, 0], sizes[0, -1] = 64, 65
    offsets = torch.nn.functional.pad(sizes.cumsum(-1).int(), (1, 0))
    index = PageIndex(centers, torch.zeros_like(sizes).float(), torch.zeros_like(sizes).float(),
        offsets, torch.arange(4, 133, device='cuda', dtype=torch.int32)[None],
        torch.zeros(1, 129, device='cuda', dtype=torch.long), 133, 4)
    q = torch.zeros(1, dim, device='cuda', dtype=torch.bfloat16)
    q[0, 0] = 1
    expected = select_keys(q, index, 100)
    assert expected.unique().numel() == 100 and (expected >= 0).all()
    torch.testing.assert_close(kernels.select_keys(q, index, 100), expected)
    actual = kernels.batched_select_keys(q[None].repeat(2, 1, 1), [index, index], 100)
    torch.testing.assert_close(actual, expected[None].repeat(2, 1, 1))


@pytest.mark.parametrize('case,budget', [
    ('balanced', 512), ('tiny_pages', 129), ('ties_and_empty', 137),
    ('underflow', 137), ('overbudget', 3000),
])
def test_partial_rank_preserves_budget_membership_order_and_graph_replay(case, budget):
    # A token budget is not a page count: tiny pages require repeated selection,
    # empty/underflowed pages must not starve the budget, and the final page is
    # truncated in its original slot order. Check the whole address sequence.
    from pagekv_port.reference import PageIndex
    torch.manual_seed(207)
    h, d, group = 2, 64, 3
    indexes = []
    for m in (65, 257):
        sizes = torch.full((h, m), 64 if case == 'balanced' else 1,
                           device='cuda', dtype=torch.int32)
        if case in ('ties_and_empty', 'underflow'):
            sizes[:, ::3] = 0
            sizes[:, -1] = 257
        centers = torch.zeros(h, m, d, device='cuda')
        centers[:, :, 0] = torch.linspace(-1, 1, m, device='cuda')
        if case == 'ties_and_empty':
            centers.zero_()
        if case == 'underflow':
            centers[:, :, 0] *= 8000
        offsets = torch.nn.functional.pad(sizes.cumsum(-1).int(), (1, 0))
        n = int(sizes[0].sum())
        slots = torch.stack([torch.randperm(n, device='cuda').int() + 4 for _ in range(h)])
        zeros = torch.zeros(h, m, device='cuda')
        indexes.append(PageIndex(centers, zeros, zeros.clone(), offsets, slots,
                                torch.zeros(h, n, device='cuda', dtype=torch.long), n + 4, 4))
    q = torch.zeros(2, h * group, d, device='cuda', dtype=torch.bfloat16)
    q[:, :, 0] = 1
    plan = kernels.gate_plan(q, indexes, budget)
    output = torch.empty(2, h, budget, device='cuda', dtype=torch.int32)

    def run():
        kernels.batched_select_keys(q, indexes, budget, output=output, **plan)

    def check():
        for row, index in enumerate(indexes):
            expected = select_keys(q[row], index, budget)
            torch.testing.assert_close(output[row, :, :expected.shape[-1]], expected, rtol=0, atol=0)
            assert (output[row, :, expected.shape[-1]:] == -1).all()
            single = kernels.select_keys(q[row], index, budget)
            torch.testing.assert_close(single, expected, rtol=0, atol=0)

    run()
    check()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.neg_()  # Replay must select the opposite end, not reuse the captured IDs.
    graph.replay()
    check()





def test_large_physical_kv_offsets_survive_int32_boundary_and_graph_replay():
    # BS32 * (256K + tail) * 2 KV heads * 128 dimensions exceeds 2^31.
    # Token slots still fit int32, but multiplying them into element offsets
    # must happen in int64 for sinks, selected keys and the generated tail.
    h, d = 2, 128
    boundary = (1 << 31) // (h * d)
    k = torch.empty(boundary + 64, h, d, device='cuda', dtype=torch.bfloat16)
    v = torch.empty_like(k)
    physical = torch.tensor([boundary + 1, boundary - 2, boundary + 3,
                             boundary + 4, boundary - 1, boundary + 5], device='cuda', dtype=torch.int32)
    torch.manual_seed(391)
    k[physical.long()] = torch.randn(6, h, d, device='cuda', dtype=k.dtype)
    v[physical.long()] = torch.randn(6, h, d, device='cuda', dtype=v.dtype)
    q = torch.randn(4, d, device='cuda', dtype=k.dtype)
    selected = physical[1:3].repeat(h, 1)
    out = torch.empty_like(q)
    length = torch.tensor([len(physical)], device='cuda', dtype=torch.int32)
    def run():
        kernels.sparse_attention(q, k, v, selected, physical, 3, 1, length=length, output=out)
    def check():
        expected = sparse_attention(q, k, v, selected, physical[:1], physical[3:])
        torch.testing.assert_close(out, expected, atol=.004, rtol=.02)
    run()
    check()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.copy_(torch.randn_like(q))
    v[physical[-1].long()] = 3
    graph.replay()
    check()
