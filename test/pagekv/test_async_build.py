"""Async build must preserve numerical semantics and survive pool-slot reuse."""
import threading

import pytest
import torch

from pagekv_port.kmeans import score_max
from pagekv_port.reference import PagingConfig, build_index, lloyd
from test_adapter import adapter


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('pages', [1, 17, 512, 1024, 2048, 4096])
def test_fused_assignment_preserves_bias_ties_and_noncontiguous_inputs(pages):
    torch.manual_seed(81)
    scores = torch.randn(2, 37, pages+3, device='cuda')[:, :, :pages]
    bias = torch.randn(2, pages*2, device='cuda')[:, ::2]
    # Constant scores create ties after adding bias, including non-power-of-two
    # widths where padded clusters must not win.
    scores[:, 0] = -bias
    scores[:, 2] = -float('inf')
    scores[:, 3] = float('inf')
    expected = (scores+bias[:, None]).max(-1)
    actual = score_max(scores, bias)
    torch.testing.assert_close(actual[0], expected.values, atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected.indices, atol=0, rtol=0)
    if pages > 2:
        scores[:, 1, 1:3] = float('nan')
        expected = (scores+bias[:, None]).max(-1)
        actual = score_max(scores, bias)
        torch.testing.assert_close(actual[0], expected.values, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(actual[1], expected.indices, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('duplicates', [False, True])
@pytest.mark.parametrize('spherical', [False, True])
def test_fusion_keeps_seed_lloyd_updates_and_empty_cluster_repair(duplicates, spherical):
    torch.manual_seed(53)
    features = torch.randint(-4, 5, (2, 1025, 32), device='cuda').float()
    if duplicates:
        features[:, 8:] = features[:, :1]
    expected = lloyd(features, 33, spherical=spherical)
    actual = lloyd(features, 33, spherical=spherical, backend='triton')
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_async_snapshot_survives_pool_reuse_and_waits_for_complete_index(adapter, monkeypatch):
    backend = adapter.__new__(adapter)
    backend.options = PagingConfig(page_size=8, kmeans_backend='triton', async_index_build=True)
    torch.manual_seed(23)
    pool = torch.randint(-3, 4, (512, 2, 32), device='cuda').float()
    ids = torch.randperm(512, device='cuda')[:259].int()
    covariance = torch.eye(32, device='cuda').expand(2,-1,-1).contiguous()
    expected = build_index(pool[ids], covariance, PagingConfig(page_size=8), ids.clone())
    started, release = threading.Event(), threading.Event()
    original = adapter._submit_index.__globals__['build_index']
    def gated(*args):
        started.set()
        assert release.wait(30), 'Worker did not receive test release'
        return original(*args)
    monkeypatch.setitem(adapter._submit_index.__globals__, 'build_index', gated)
    entry = {}
    backend._submit_index(pool, covariance, ids, entry)
    try:
        assert started.wait(30)
        assert 'index' not in entry and not entry['index_future'].done()
        # Overwrite both canonical keys and address mapping before the worker
        # proceeds. Correctness requires snapshots, not just stream waits.
        pool.fill_(float('nan'))
        ids.zero_()
        release.set()
        backend.finish_indexes()
        assert not backend._pending_indices and 'index_future' not in entry
        actual = entry['index']
        for name in ['labels', 'offsets', 'slots', 'centroids']:
            torch.testing.assert_close(getattr(actual,name),getattr(expected,name),atol=0,rtol=0)
        torch.testing.assert_close(actual.bonus, expected.bonus, atol=1e-5, rtol=1e-5)
        backend.finish_indexes()  # Subsequent decode/graph preparation is a no-op.
    finally:
        release.set()
        backend._index_executor.shutdown(wait=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_async_worker_failure_is_not_silently_used_by_decode(adapter, monkeypatch):
    backend = adapter.__new__(adapter)
    backend.options = PagingConfig(async_index_build=True)
    def fail(*args):
        raise RuntimeError('deliberate build failure')
    monkeypatch.setitem(adapter._submit_index.__globals__, 'build_index', fail)
    keys = torch.randn(20, 1, 8, device='cuda')
    cov = torch.eye(8, device='cuda')[None]
    entry = {}
    backend._submit_index(keys, cov, torch.arange(20, device='cuda').int(), entry)
    try:
        with pytest.raises(RuntimeError, match='deliberate build failure'):
            backend.finish_indexes()
        assert 'index' not in entry
    finally:
        backend._index_executor.shutdown(wait=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_future_completion_does_not_replace_gpu_completion_event(adapter, monkeypatch):
    # A Python future can finish while the last GPU writes are still queued.
    # The consuming stream must wait for the device event before reading them.
    backend = adapter.__new__(adapter)
    backend.options = PagingConfig(async_index_build=True)
    original = adapter._submit_index.__globals__['build_index']

    def delayed_write(*args):
        index = original(*args)
        torch.cuda._sleep(100_000_000)
        index.bonus.fill_(37)
        return index

    monkeypatch.setitem(adapter._submit_index.__globals__, 'build_index', delayed_write)
    keys = torch.randn(20, 1, 8, device='cuda')
    covariance = torch.eye(8, device='cuda')[None]
    entry = {}
    backend._submit_index(keys, covariance, torch.arange(20, device='cuda').int(), entry)
    try:
        backend.finish_indexes()
        observed = entry['index'].bonus.clone()
        torch.testing.assert_close(observed, torch.full_like(observed, 37), atol=0, rtol=0)
    finally:
        backend._index_executor.shutdown(wait=True)
