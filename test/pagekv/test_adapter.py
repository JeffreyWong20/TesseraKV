"""Exercise the real adapter with a small GPU pool and an isolated dense parent.

These are adapter contract tests, not a substitute for a SGLang server run.
"""
import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from weakref import WeakKeyDictionary

import pytest
import torch

from pagekv_port import kernels
from pagekv_port.reference import Moments, PagingConfig, mixed_covariance


@pytest.fixture
def adapter(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    # Import only the adapter under test; GPU kernels and algorithm are real.
    names = ['sglang', 'sglang.srt', 'sglang.srt.layers', 'sglang.srt.layers.attention',
             'sglang.srt.mem_cache', 'sglang.srt.model_executor']
    for name in names:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    import pagekv_port
    import pagekv_port.reference
    monkeypatch.setitem(sys.modules, 'sglang.srt.layers.attention.pagekv', pagekv_port)
    monkeypatch.setitem(sys.modules, 'sglang.srt.layers.attention.pagekv.reference', pagekv_port.reference)
    class Dense:
        def init_forward_metadata(self, batch): pass
        def forward_extend(self, q, k, v, layer, batch, *args):
            self.token_to_kv_pool.set_kv_buffer(layer, SimpleNamespace(loc=batch.out_cache_loc), k, v)
            return q
    for name, attrs in {
        'sglang.srt.layers.attention.triton_backend': dict(TritonAttnBackend=Dense),
        'sglang.srt.mem_cache.memory_pool': dict(KVWriteLoc=lambda loc: SimpleNamespace(loc=loc)),
        'sglang.srt.model_executor.cuda_graph_config': dict(
            Backend=SimpleNamespace(DISABLED='disabled', FULL='full'), Phase=SimpleNamespace(PREFILL='prefill', DECODE='decode'),
            check_cuda_graph_backend=lambda *args: True),
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = root / 'python/sglang/srt/layers/attention/pagekv_backend.py'
    spec = importlib.util.spec_from_file_location('pagekv_adapter_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PageKVBackend


class Request:
    def __init__(self, row, total, boundary):
        self.origin_input_ids = list(range(total))
        self.sampling_params = SimpleNamespace(custom_params=dict(pagekv_context_length=boundary))


class Pool:
    def __init__(self, size, device):
        self.k = torch.zeros(size, 2, 32, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros_like(self.k)
    def set_kv_buffer(self, layer, where, k, v):
        self.k[where.loc] = k.view(-1, 2, 32)
        self.v[where.loc] = v.view(-1, 2, 32)
    def get_key_buffer(self, layer): return self.k
    def get_kv_buffer(self, layer): return self.k, self.v


def mode(extend):
    return SimpleNamespace(is_extend=lambda: extend, is_decode=lambda: not extend)


@pytest.mark.parametrize('scale', [32**-0.5, 3.87 / 32])
@pytest.mark.parametrize('prefill_backend', ['triton', 'fa4'])
def test_prefill_statistics_are_bounded_and_keep_each_requests_boundary(adapter, monkeypatch, scale, prefill_backend):
    # Chunked prefill must not retain O(context * query_heads * dim) raw queries.
    # Unequal request boundaries and changing chunk means catch incorrect splits
    # and covariance merges that forget the between-chunk mean correction.
    torch.manual_seed(913)
    backend = adapter.__new__(adapter)
    backend.options = PagingConfig(budget=32, prefill_backend=prefill_backend)
    backend._fa4 = lambda **kwargs: kwargs['q']
    backend.states = WeakKeyDictionary()
    backend.plan_key, backend.plans = None, {}
    backend.token_to_kv_pool = Pool(320, 'cpu')
    backend.req_to_token = torch.randperm(320).reshape(2, 160).int()
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, qk_head_dim=32, v_head_dim=32,
                             is_cross_attention=False, logit_cap=0, k_scale=None, v_scale=None,
                             scaling=scale, sliding_window_size=-1)
    boundaries = [73, 99]
    requests = [Request(i, 131, boundary) for i, boundary in enumerate(boundaries)]
    q = (torch.randn(2, 131, 4, 32) + torch.linspace(-3, 4, 131)[None, :, None, None]).bfloat16()
    k = torch.randn(2, 131, 2, 32).bfloat16()
    v = torch.randn_like(k)
    built = []

    def capture_index(keys, covariance, config, physical_ids):
        built.append((keys.clone(), covariance.clone(), physical_ids.clone()))
        return SimpleNamespace(covariance=covariance)

    monkeypatch.setitem(adapter.forward_extend.__globals__, 'build_index', capture_index)
    for start, end in [(0, 29), (29, 67), (67, 90), (90, 131)]:
        batch = SimpleNamespace(forward_mode=mode(True), spec_info=None, pagekv_requests=requests,
                                 extend_prefix_lens_cpu=[start]*2, extend_seq_lens_cpu=[end-start]*2,
                                 seq_lens=torch.tensor([end]*2),
                                 req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                                 out_cache_loc=backend.req_to_token[:, start:end].flatten())
        backend.init_forward_metadata(batch)
        backend.forward_extend(q[:, start:end].flatten(0, 1), k[:, start:end].flatten(0, 1),
                                v[:, start:end].flatten(0, 1), layer, batch)
        for req, boundary in zip(requests, boundaries):
            entry = backend.states[req]['layers'][0]
            if end == 131:
                # Completed requests keep the index, not temporary statistics.
                assert set(entry) == {'seen', 'index'}
                continue
            retained = 0
            for name, count in [('context', min(end, boundary)), ('question', max(0, end-boundary))]:
                stats = entry[name]
                if count == 0:
                    assert stats is None
                else:
                    assert isinstance(stats, Moments), 'Raw prefill queries must not accumulate across chunks'
                    assert stats.count == count
                    retained += stats.mean.numel() + stats.m2.numel()
            assert retained <= 2 * 4 * (32 + 32 * 32)
    assert len(built) == 2
    for i, (keys, covariance, physical_ids) in enumerate(built):
        canonical = backend._canonical_queries(q[i], layer)
        boundary = boundaries[i]
        expected = mixed_covariance(Moments.from_queries(canonical[:boundary]),
                                    Moments.from_queries(canonical[boundary:]), .55, 2)
        torch.testing.assert_close(covariance, expected, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(keys, k[i, :boundary])
        torch.testing.assert_close(physical_ids, backend.req_to_token[i, :boundary])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('scale', [32**-0.5, 3.87 / 32])
@pytest.mark.parametrize('method,async_build', [('pagekv',False),('pagekv',True),('quest',False)])
def test_chunked_prefill_reordered_decode_and_pool_slot_reuse(adapter, scale, method, async_build, monkeypatch):
    torch.manual_seed(17)
    device = 'cuda'
    backend = adapter.__new__(adapter)
    backend.options = PagingConfig(budget=128, method=method, async_index_build=async_build)
    if method == 'quest':
        def unexpected_query_statistics(*args, **kwargs):
            raise AssertionError('Quest prefill must not estimate query covariance')
        monkeypatch.setattr(Moments, 'from_queries', unexpected_query_statistics)
    backend.states = WeakKeyDictionary()
    backend.plan_key, backend.plans = None, {}
    backend.token_to_kv_pool = Pool(160, device)
    backend.req_to_token = torch.randperm(160, device=device).reshape(2, 80).int()
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, qk_head_dim=32, v_head_dim=32,
                             is_cross_attention=False, logit_cap=0, k_scale=None, v_scale=None,
                             scaling=scale, sliding_window_size=-1)
    requests = [Request(0, 55, 39), Request(1, 55, 47)]
    q = torch.randn(2, 56, 4, 32, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 56, 2, 32, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    for start, end in [(0, 25), (25, 55)]:
        batch = SimpleNamespace(forward_mode=mode(True), spec_info=None, pagekv_requests=requests,
                                 extend_prefix_lens_cpu=[start]*2, extend_seq_lens_cpu=[end-start]*2,
                                 seq_lens=torch.tensor([end]*2, device=device),
                                 req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int32),
                                 out_cache_loc=backend.req_to_token[:, start:end].flatten())
        backend.init_forward_metadata(batch)
        backend.forward_extend(q[:, start:end].flatten(0, 1), k[:, start:end].flatten(0, 1),
                                v[:, start:end].flatten(0, 1), layer, batch)
    for order in [[0, 1], [1, 0]]:
        batch = SimpleNamespace(forward_mode=mode(False), spec_info=None,
                                 pagekv_requests=[requests[i] for i in order], batch_size=2,
                                 seq_lens=torch.tensor([56]*2, device=device, dtype=torch.int32),
                                 req_pool_indices=torch.tensor(order, device=device, dtype=torch.int32),
                                 out_cache_loc=backend.req_to_token[order, 55])
        backend.init_forward_metadata(batch)
        actual = backend.forward_decode(q[order, 55], k[order, 55], v[order, 55], layer, batch)
        expected = []
        for i in order:
            keys = k[i].repeat_interleave(2, dim=1).transpose(0, 1)
            values = v[i].repeat_interleave(2, dim=1).transpose(0, 1)
            expected.append(torch.nn.functional.scaled_dot_product_attention(q[i, 55, :, None], keys, values, scale=scale)[:, 0])
        torch.testing.assert_close(actual, torch.stack(expected).flatten(1), atol=.004, rtol=.02)
    # Reusing a slot must not inherit a completed request's cluster membership.
    new_req = Request(0, 55, 35)
    batch = SimpleNamespace(forward_mode=mode(True), spec_info=None, pagekv_requests=[new_req],
                             extend_prefix_lens_cpu=[0], seq_lens=torch.tensor([25], device=device))
    backend.init_forward_metadata(batch)
    assert backend.states[new_req]['layers'] == {}
    del requests
    gc.collect()
    assert len(backend.states) == 1
    if async_build:
        backend._index_executor.shutdown(wait=True)
