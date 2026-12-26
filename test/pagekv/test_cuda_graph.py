"""Live request identity and changing decode inputs must survive CUDA replay."""
from contextlib import nullcontext
from dataclasses import dataclass, replace
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_replay_updates_inputs_and_recaptures_reordered_or_rebuilt_indices(monkeypatch):
    for name, attrs in {
        'sglang.srt.model_executor.runner.base_cuda_graph_runner': {
            'get_batch_sizes_to_capture': lambda *a: ([1, 2], [])},
        'sglang.srt.model_executor.runner_utils.capture_mode': {'model_capture_mode': nullcontext},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[2] / 'python/sglang/srt/model_executor/runner/pagekv_cuda_graph_runner.py'
    spec = importlib.util.spec_from_file_location('pagekv_graph_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    requests = [object(), object()]
    backend = SimpleNamespace(states={r: {'index': torch.tensor(float(i + 10), device='cuda')}
                                      for i, r in enumerate(requests)})
    backend.prepare_requests = lambda batch: None
    backend.init_cuda_graph_state = lambda *args: None
    backend.init_forward_metadata_out_graph = lambda *args, **kwargs: None
    backend.forward_metadata = object()
    mode = SimpleNamespace(is_decode=lambda: True)

    @dataclass
    class Batch:
        input_ids: torch.Tensor
        positions: torch.Tensor
        seq_lens: torch.Tensor
        out_cache_loc: torch.Tensor
        pagekv_requests: list
        seq_lens_sum: int = 2
        batch_size: int = 2
        forward_mode: object = None
        spec_info: object = None
        input_embeds: object = None
        replace_embeds: object = None
        capture_hidden_mode: object = None
        return_logprob: bool = False

    pool = torch.zeros(32, device='cuda')
    calls = []
    def forward(ids, positions, batch):
        calls.append(1)
        indices = torch.stack([backend.states[r]['index'] for r in batch.pagekv_requests])
        values = ids.float() + positions.float() + batch.seq_lens.float() + indices
        pool[batch.out_cache_loc] = values
        return values
    runner = module.PageKVCudaGraphRunner(SimpleNamespace(
        attn_backend=backend, model=SimpleNamespace(forward=forward),
        _prepare_eager_forward_batch=lambda batch: None))
    def tensor(values):
        return torch.tensor(values, device='cuda')
    batch = Batch(tensor([1, 2]), tensor([3, 4]), tensor([4, 5]), tensor([0, 1]), requests, forward_mode=mode)
    with torch.inference_mode():
        torch.testing.assert_close(runner.execute(batch), tensor([18., 22.]))
        captures = runner.capture_count
        calls_after_capture = len(calls)
        changed = replace(batch, input_ids=tensor([7, 8]), positions=tensor([8, 9]),
                          seq_lens=tensor([9, 10]), out_cache_loc=tensor([5, 6]), seq_lens_sum=19)
        torch.testing.assert_close(runner.execute(changed), tensor([34., 38.]))
        torch.testing.assert_close(pool[tensor([5, 6])], tensor([34., 38.]))
        torch.testing.assert_close(pool[tensor([0, 1])], tensor([18., 22.]))
        assert runner.capture_count == captures and len(calls) == calls_after_capture
        reordered = replace(changed, pagekv_requests=requests[::-1])
        torch.testing.assert_close(runner.execute(reordered), tensor([35., 37.]))
        assert runner.capture_count == captures + 1
        # A rebuilt request may reuse the same pool slot but has a new index.
        backend.states[requests[0]] = {'index': tensor(100.)}
        torch.testing.assert_close(runner.execute(reordered), tensor([35., 127.]))
        assert runner.capture_count == captures + 2
        assert runner.replay_count == 4
