"""Quest-GQA must keep whole-page budgets and the shared attention contract."""
import math

import pytest
import torch

from pagekv_port import kernels, quest
from pagekv_port.reference import PagingConfig


def test_summary_excludes_sinks_and_masks_the_partial_page():
    torch.manual_seed(12)
    keys = torch.randn(15, 2, 8)
    keys[:4] = 1e6  # Resident sinks must not contaminate the page bounds.
    ids = torch.randperm(100)[:15].int()
    cfg = PagingConfig(method='quest', budget=8, page_size=4)
    index = quest.build_index(keys, cfg, ids)
    for p, start in enumerate(range(4, len(keys), 4)):
        part = keys[start:start+4]
        torch.testing.assert_close(index.minimum[:, p], part.amin(0))
        torch.testing.assert_close(index.maximum[:, p], part.amax(0))
    torch.testing.assert_close(index.slots[0], ids[4:])
    assert index.sizes.tolist() == [[4, 4, 3], [4, 4, 3]]


def test_signed_score_is_a_per_page_upper_bound_before_rounding():
    torch.manual_seed(71)
    keys = torch.randn(77, 2, 8)
    q = torch.randn(6, 8)  # GQA=3; both signs are essential to the bound.
    idx = quest.build_index(keys, PagingConfig(method='quest', budget=32, page_size=16))
    grouped = q.reshape(2, 3, 8)
    expected = torch.maximum(grouped[:, :, None] * idx.minimum[:, None],
                             grouped[:, :, None] * idx.maximum[:, None]).sum(-1)
    actual = quest.page_scores(q, idx)
    torch.testing.assert_close(actual, expected)
    for p, start in enumerate(range(4, len(keys), 16)):
        exact = torch.einsum('hgd,nhd->hgn', grouped, keys[start:start+16]).amax(-1)
        assert torch.all(actual[:, :, p] >= exact - 1e-5)


def test_gqa_normalizes_each_query_head_before_averaging():
    # Averaging raw scores would choose page 0; mean per-head probabilities
    # chooses page 1. This protects the agreed GQA adaptation, including scale.
    keys = torch.tensor([[[100., 0., 0., 0.]], [[0., 3., 0., 0.]]])
    cfg = PagingConfig(method='quest', sinks=0, budget=1, page_size=1)
    idx = quest.build_index(keys, cfg)
    q = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 1., 0., 0.]])
    expected = (quest.page_scores(q, idx) / math.sqrt(4)).softmax(-1).mean(1)
    assert expected.argmax(-1).item() == 1
    assert quest.page_scores(q, idx).mean(1).argmax(-1).item() == 0
    torch.testing.assert_close(quest.select_keys(q, idx, 1), torch.tensor([[1]], dtype=torch.int32))


def test_partial_page_does_not_buy_an_extra_page_with_unused_budget():
    keys = torch.zeros(13, 1, 8)
    keys[8:12] = 1
    keys[12] = 10
    ids = torch.randperm(100)[:13].int()
    idx = quest.build_index(keys, PagingConfig(method='quest', budget=8, page_size=4), ids)
    selected = quest.select_keys(torch.ones(2, 8), idx, 8)[0]
    assert (selected >= 0).sum().item() == 5  # Two pages: 1 token + 4 tokens.
    assert set(selected[selected >= 0].tolist()) == set(ids[8:].tolist())
    assert not set(ids[:8].tolist()) & set(selected[selected >= 0].tolist())


def test_invalid_method_and_fractional_page_budget_are_rejected():
    with pytest.raises(ValueError):
        PagingConfig(method='unknown')
    with pytest.raises(ValueError):
        PagingConfig(method='quest', budget=65, page_size=64)
    PagingConfig(method='pagekv', budget=65)  # PageKV still allows partial clusters.
    PagingConfig(method='quest', budget=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('pages,group,page,budget',
    [(pages, group, 4, 8) for pages in [3, 64, 4096, 4097] for group in [3, 16]]
    # Production budgets cover one, two, and four top-16 rounds. Equal page
    # scores below verify that later rounds cannot reselect earlier pages.
    + [(64, 16, 64, 1024), (64, 16, 64, 2048), (128, 16, 64, 4096)])
def test_gpu_gate_matches_rounded_reference_and_changed_graph_inputs(pages, group, page, budget):
    torch.manual_seed(27)
    h, g, d = 2, group, 32
    indexes = []
    for m in [pages-1, pages]:
        n = (m-1)*page + 1  # Include a partial last page in every request.
        keys = torch.randn(n+4, h, d, device='cuda', dtype=torch.bfloat16)
        ids = torch.randperm(n+4, device='cuda').int() + 100
        indexes.append(quest.build_index(keys, PagingConfig(method='quest', budget=budget, page_size=page), ids))
    packed = torch.randn(2, h*g+1, d, device='cuda', dtype=torch.bfloat16)
    q = packed[:, :h*g]  # Deliberately noncontiguous between batch members.
    plan = quest.gate_plan(q, indexes, budget)
    output = torch.empty(2, h, budget, device='cuda', dtype=torch.int32)

    def run():
        quest.batched_select_keys(q, indexes, budget, output=output, **plan)

    def check():
        x = torch.cat([q.clamp_min(0), q.clamp_max(0)], -1).reshape(2*h, g, 2*d)
        scores = torch.bmm(x, plan['summaries'].transpose(1, 2))
        torch.testing.assert_close(plan['scores'], scores, atol=0, rtol=0)
        for row, idx in enumerate(indexes):
            m = idx.minimum.shape[1]
            prob = (scores[row*h:(row+1)*h, :, :m].float()/math.sqrt(d)).softmax(-1).mean(1)
            order = prob.argsort(dim=-1, descending=True, stable=True)[:, :budget//page]
            expected = torch.full_like(output[row], -1)
            for head in range(h):
                for rank, p in enumerate(order[head].tolist()):
                    a, z = idx.offsets[head, p:p+2].tolist()
                    expected[head, rank*page:rank*page+z-a] = idx.slots[head, a:z]
            torch.testing.assert_close(output[row], expected, atol=0, rtol=0)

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
    q.neg_()
    graph.replay()
    check()
    if budget >= 1024:
        q.zero_()  # Ties must keep stable page order across top-16 rounds.
        graph.replay()
        check()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_full_budget_and_resident_tail_recover_dense_attention():
    torch.manual_seed(31)
    context, total, h, g, d = 31, 39, 2, 3, 32
    keys = torch.randn(total, h, d, device='cuda', dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    ids = torch.randperm(total, device='cuda').int()
    kpool, vpool = torch.empty_like(keys), torch.empty_like(values)
    kpool[ids], vpool[ids] = keys, values
    cfg = PagingConfig(method='quest', budget=32, page_size=8)
    idx = quest.build_index(keys[:context], cfg, ids[:context])
    q = torch.randn(1, h*g, d, device='cuda', dtype=torch.bfloat16)
    plan = quest.gate_plan(q, [idx], cfg.budget)
    selected = quest.batched_select_keys(q, [idx], cfg.budget, **plan)
    actual = kernels.batched_sparse_attention(q, kpool, vpool, selected, ids[None],
        torch.tensor([0],device='cuda',dtype=torch.int32),
        torch.tensor([context],device='cuda',dtype=torch.int32),
        torch.tensor([total],device='cuda',dtype=torch.int32),cfg.sinks)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[0, :, None], keys.repeat_interleave(g, 1).transpose(0, 1),
        values.repeat_interleave(g, 1).transpose(0, 1))[:, 0]
    torch.testing.assert_close(actual[0], expected, atol=.006, rtol=.02)
