"""An oversized grid cell must be recorded without attempting GPU prefill."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('capacity', [1, 100000])
@pytest.mark.parametrize('method', ['pagekv', 'quest'])
def test_capacity_and_warmup_oom_keep_reviewable_results(tmp_path, monkeypatch, capacity, method):
    path = Path(__file__).resolve().parents[2] / 'examples/pagekv_bench/decode_grid.py'
    spec = importlib.util.spec_from_file_location('decode_grid_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Server(SimpleNamespace):
        def resolve_once(self): pass
    api = SimpleNamespace(
        ServerArgs=Server, PortArgs=SimpleNamespace(init_new=lambda server: None),
        SpawnRanks=SimpleNamespace, _set_envs_and_config=lambda *a: None,
        publish=lambda *a, **kw: None, initialize_moe_config=lambda: None,
        initialize_fp8_gemm_config=lambda: None, initialize_fp4_gemm_config=lambda: None,
        load_model=lambda *a: (SimpleNamespace(torch_runner=SimpleNamespace(max_total_num_tokens=capacity)),
                              SimpleNamespace(vocab_size=100)))
    package = ModuleType('sglang.benchmark');package.one_batch = api
    monkeypatch.setitem(sys.modules, 'sglang.benchmark', package)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'test')
    calls = []
    def run_batch(*args):
        calls.append(args)
        raise torch.OutOfMemoryError('synthetic warmup OOM')
    monkeypatch.setattr(module, 'run_batch', run_batch)
    args = SimpleNamespace(model='test', backend='pagekv', budget=512, output_dir=tmp_path,
                           method=method, logical_page_size=64,
                           batches=[64], mem_fraction=.93, contexts=[32768], question=256,
                           output=512, chunk=4096, max_total_tokens=capacity)
    if capacity == 1:
        module.main(args)
        assert calls == [], 'Capacity failure must not enter prefill or warmup'
        expected = 'capacity_exceeded'
    else:
        # Still too small for BS64: choose a batch that fits to reach warmup.
        args.batches = [1]
        with pytest.raises(torch.OutOfMemoryError):
            module.main(args)
        assert len(calls) == 1
        expected = 'oom'
    report = json.loads((tmp_path / 'results.json').read_text())
    assert report['method'] == method, 'Quest results must not be mislabeled as PageKV'
    assert report['rows'][0]['status'] == expected
    assert 'decode_tps' not in report['rows'][0], 'Failed cells must never invent throughput'
