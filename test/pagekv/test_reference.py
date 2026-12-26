import dataclasses

import pytest
import torch

from pagekv_port.reference import (
    Moments, PagingConfig, PageIndex, build_index, mixed_covariance, select_keys, sparse_attention,
)


def empty_page_index(device='cpu', dim=1):
    # Underflow ties an empty page with a live page; selection must still spend the budget.
    centers = torch.zeros(1, 3, dim, device=device)
    centers[0, :, 0] = torch.tensor([1000., 0., -1000.], device=device) * dim**.5
    return PageIndex(centers, torch.zeros(1, 3, device=device), torch.zeros(1, 3, device=device),
                     torch.tensor([[0, 64, 64, 129]], dtype=torch.int32, device=device),
                     torch.arange(4, 133, dtype=torch.int32, device=device)[None],
                     torch.zeros(1, 129, dtype=torch.long, device=device), 133, 4)


def test_empty_ranked_page_does_not_discard_remaining_budget():
    selected = select_keys(torch.ones(1, 1), empty_page_index(), 100)[0].tolist()
    # Page 0 (keys 4-67) ranks first; page 1 is empty; page 2 supplies the other 36 keys.
    assert len(set(selected)) == 100
    assert set(range(4, 68)) <= set(selected) <= set(range(4, 133))


def test_full_budget_recovers_dense_attention_with_sinks_and_open_tail():
    torch.manual_seed(31)
    ctx, question = torch.randn(132, 4, 8), torch.randn(7, 4, 8)
    keys, values = torch.randn(145, 2, 8), torch.zeros(145, 2, 8)
    values[:4] = 100  # Full budget must recover the sink contribution as well as the tail.
    query = torch.randn(4, 8)
    index = build_index(keys[:132], mixed_covariance(Moments.from_queries(ctx),
                        Moments.from_queries(question), .55, 2), PagingConfig())
    selected = select_keys(query, index, 512)
    tail = torch.arange(132, 145)
    for changed_tail in (False, True):
        if changed_tail:
            values[-1] = 10
        result = sparse_attention(query, keys, values, selected, torch.arange(4), tail)
        dense = sparse_attention(query, keys, values, selected[:, :0], torch.arange(145), tail[:0])
        torch.testing.assert_close(result, dense)
        assert (result > 0).any()


def test_invalid_configuration_and_unsupported_context_fail_explicitly():
    cfg = PagingConfig()
    assert (cfg.budget, cfg.mix, cfg.page_size, cfg.sinks, cfg.iterations, cfg.coefficient) == (512, .55, 64, 4, 10, 6)
    for kwargs in ({'mix': 2}, {'budget': -1}, {'page_size': 0}, {'iterations': 0}):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg, **kwargs)
    for n in (0, 1, 4):
        with pytest.raises(ValueError, match='context key'):
            build_index(torch.ones(n, 1, 8), torch.eye(8)[None], cfg)
