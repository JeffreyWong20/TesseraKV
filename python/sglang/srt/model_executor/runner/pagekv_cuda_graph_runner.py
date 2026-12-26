"""Whole-model decode graphs tied to live PageKV indices, captured after prefill.

Only one running request set is retained. A new set, order, or rebuilt index
releases the graph before capture, preventing physical-slot reuse from reading
an old request's index. Ordinary SGLang graph metadata handles sliding layers.
"""
from dataclasses import fields, replace
import time

import torch

from sglang.srt.model_executor.runner.base_cuda_graph_runner import get_batch_sizes_to_capture
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode


class PageKVCudaGraphRunner:
    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.backend = model_runner.attn_backend
        self.capture_bs, _ = get_batch_sizes_to_capture(model_runner, 1)
        self.max_bs = max(self.capture_bs)
        self.key = self.graph = self.batch = self.output = None
        self.tensor_fields = []
        self.state_refs = ()
        self.capture_count = self.replay_count = 0
        self.capture_ms = 0.0
        self.bs = 0

    def can_run_graph(self, batch):
        return (batch.forward_mode.is_decode() and batch.spec_info is None
                and 0 < batch.batch_size <= self.max_bs
                and batch.input_embeds is None and batch.replace_embeds is None)

    def _key(self, batch):
        return (tuple((id(r), id(self.backend.states[r])) for r in batch.pagekv_requests),
                batch.capture_hidden_mode, batch.return_logprob)

    def needs_capture(self, batch):
        return self.key != self._key(batch)

    def _forward(self):
        return self.model_runner.model.forward(
            self.batch.input_ids, self.batch.positions, self.batch)

    def execute(self, batch, pp_proxy_tensors=None):
        if pp_proxy_tensors is not None:
            raise ValueError('PageKV CUDA graphs require PP1')
        self.model_runner._prepare_eager_forward_batch(batch)
        self.backend.prepare_requests(batch)
        key = self._key(batch)
        self.bs = batch.batch_size
        if key != self.key:
            self.graph = self.output = self.batch = None
            # Keep state IDs unique for the lifetime of the graph.
            self.state_refs = tuple(self.backend.states[r] for r in batch.pagekv_requests)
            self.tensor_fields = [f.name for f in fields(batch)
                                  if isinstance(getattr(batch, f.name), torch.Tensor)]
            self.batch = replace(batch, **{name: getattr(batch, name).clone()
                                         for name in self.tensor_fields})
            self.backend.init_cuda_graph_state(self.bs, self.bs)
            self.backend.init_forward_metadata_out_graph(self.batch, in_capture=True)
            self.metadata = self.backend.forward_metadata
            started = time.perf_counter()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), model_capture_mode():
                # Warm JIT, cuBLAS and request-specific gate plans before capture.
                self._forward()
                self._forward()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with model_capture_mode(), torch.cuda.graph(graph, stream=stream):
                self.output = self._forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph, self.key = graph, key
            self.capture_count += 1
            self.capture_ms += (time.perf_counter() - started) * 1000
        else:
            for name in self.tensor_fields:
                self_value, live_value = getattr(self.batch, name), getattr(batch, name)
                if not isinstance(live_value, torch.Tensor) or live_value.shape != self_value.shape:
                    raise ValueError(f'PageKV graph input shape changed: {name}')
                self_value.copy_(live_value)
            self.batch.seq_lens_sum = batch.seq_lens_sum
            self.backend.forward_metadata = self.metadata
            self.backend.init_forward_metadata_out_graph(self.batch, in_capture=False)
        self.graph.replay()
        self.replay_count += 1
        return self.output
