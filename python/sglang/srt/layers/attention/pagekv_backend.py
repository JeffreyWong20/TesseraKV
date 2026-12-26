"""Experimental PageKV backend: dense prefill, indexed global decode.

Ported from MiniSGL df323e4. This first adapter requires ordinary MHA/GQA KV
storage, TP1, page size 1, no radix reuse, no speculative/overlapped execution,
and disabled prefill CUDA graphs. Index construction never evicts canonical KV.
"""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakKeyDictionary

import torch

from sglang.srt.layers.attention.pagekv import kernels, quest
from sglang.srt.layers.attention.pagekv.reference import (
    Moments, PagingConfig, build_index, mixed_covariance,
)
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend


class PageKVBackend(TritonAttnBackend):
    def __init__(self, runner):
        args = runner.server_args
        if not args.skip_server_warmup:
            raise ValueError('PageKV requires --skip-server-warmup; send a token prompt with an explicit context boundary to warm up')
        if (args.tp_size != 1 or args.pp_size != 1 or args.dp_size != 1
                or args.page_size != 1 or not args.disable_radix_cache
                or not args.disable_overlap_schedule or args.enable_mixed_chunk
                or not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)):
            raise ValueError('PageKV requires TP/PP/DP1, page-size 1, disabled radix/overlap/prefill graphs, and no mixed chunks')
        if not (check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                or check_cuda_graph_backend(Phase.DECODE, Backend.FULL)):
            raise ValueError('PageKV decode graphs support only the full backend')
        if runner.model_config.is_encoder_decoder:
            raise ValueError('PageKV requires a decoder-only MHA/GQA model')
        super().__init__(runner)
        if self.use_mla or self.use_sliding_window_kv_pool or self.kv_index_translator.is_translating:
            raise ValueError('PageKV requires an ordinary full MHA KV pool')
        self.options = PagingConfig(**json.loads(os.getenv('SGLANG_PAGEKV_CONFIG', '{}')))
        if self.options.prefill_backend == 'fa4':
            from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
            self._fa4 = flash_attn_varlen_func
        self.states = WeakKeyDictionary()
        self.plan_key = None
        self.plans = {}

    def _submit_index(self, keys, covariance, ids, entry):
        # Snapshot canonical KV/mapping on the producer stream. A later request
        # may reuse pool slots while clustering is still in flight.
        ids = ids.clone()
        keys = keys[ids]
        ready = torch.cuda.Event()
        ready.record()
        if not hasattr(self, '_index_executor'):
            self._index_stream = torch.cuda.Stream(device=keys.device)
            self._index_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pagekv-index')
            self._pending_indices = []
        stream, options = self._index_stream, self.options

        @torch.inference_mode()
        def work():
            # Reference Lloyd has CPU decisions. Run them off the forward
            # thread; a side stream alone would still block forward submission.
            with torch.cuda.device(keys.device), torch.cuda.stream(stream):
                stream.wait_event(ready)
                for tensor in (keys, covariance, ids):
                    tensor.record_stream(stream)
                index = build_index(keys, covariance, options, ids)
                done = torch.cuda.Event()
                done.record(stream)
                return index, done

        entry['index_future'] = self._index_executor.submit(work)
        self._pending_indices.append(entry)

    def finish_indexes(self):
        # Called before graph warmup/capture or eager decode. Futures propagate
        # worker errors; the CUDA event protects device data still in flight.
        pending = getattr(self, '_pending_indices', [])
        while pending:
            entry = pending[0]
            index, done = entry['index_future'].result()
            current = torch.cuda.current_stream()
            current.wait_event(done)
            for value in vars(index).values():
                if isinstance(value, torch.Tensor):
                    value.record_stream(current)
            entry['index'] = index
            del entry['index_future']
            pending.pop(0)

    def prepare_requests(self, batch):
        if batch.spec_info is not None or not (batch.forward_mode.is_extend() or batch.forward_mode.is_decode()):
            raise ValueError('PageKV supports ordinary extend/decode only')
        if batch.pagekv_requests is None:
            raise ValueError('Missing PageKV request metadata')
        if batch.forward_mode.is_decode():
            self.finish_indexes()
        for i, req in enumerate(batch.pagekv_requests):
            if batch.forward_mode.is_extend() and batch.extend_prefix_lens_cpu[i] == 0:
                boundary = (req.sampling_params.custom_params or {}).get('pagekv_context_length')
                total = len(req.origin_input_ids)
                if isinstance(boundary, bool) or not isinstance(boundary, int) or not self.options.sinks < boundary <= total - 2:
                    raise ValueError('Set sampling_params.custom_params.pagekv_context_length; require context > sinks and question >= 2 tokens')
                self.states[req] = dict(boundary=boundary, total=total, layers={})
            if req not in self.states:
                raise ValueError('PageKV cannot reconstruct queries from cached KV; disable prefix caching')
        # Including state identity invalidates pointer plans on request retraction/rebuild.
        key = tuple(id(self.states[req]) for req in batch.pagekv_requests)
        if key != self.plan_key:
            self.plan_key, self.plans = key, {}
            self.context = torch.tensor([self.states[r]['boundary'] for r in batch.pagekv_requests],
                                        dtype=torch.int32, device=batch.seq_lens.device)

    def init_forward_metadata(self, batch):
        self.prepare_requests(batch)
        self._fa4_metadata = {}
        super().init_forward_metadata(batch)

    def _forward_extend_fa4(self, q, k, v, layer, batch, save_kv_cache):
        # Keep canonical page1 storage and decode unchanged. FA4 consumes a
        # temporary packed view; window layers gather only their visible prefix.
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(layer, KVWriteLoc(batch.out_cache_loc), k, v)
        keys, values = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if keys.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('PageKV FA4 prefill supports FP16/BF16 KV only')
        window = layer.sliding_window_size
        window = -1 if window is None else window
        if window not in self._fa4_metadata:
            slots, q_lengths, k_lengths = [], batch.extend_seq_lens_cpu, []
            for row, (prefix, length) in enumerate(zip(batch.extend_prefix_lens_cpu, q_lengths)):
                start = max(0, prefix - window) if window >= 0 else 0
                end = prefix + length
                slots.append(self.req_to_token[batch.req_pool_indices[row:row + 1], start:end].flatten())
                k_lengths.append(end - start)
            def offsets(lengths):
                return torch.tensor([0, *lengths], device=q.device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
            self._fa4_metadata[window] = (torch.cat(slots), offsets(q_lengths), offsets(k_lengths),
                                          max(q_lengths), max(k_lengths))
        slots, cu_q, cu_k, max_q, max_k = self._fa4_metadata[window]
        result = self._fa4(q=q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim),
                           k=keys[slots], v=values[slots], cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                           max_seqlen_q=max_q, max_seqlen_k=max_k,
                           softmax_scale=layer.scaling, causal=True,
                           window_size=(window, 0) if window >= 0 else (-1, -1))
        return result.reshape(q.shape[0], -1)

    @staticmethod
    def _check_layer(layer, sinks, score_mod, aux_tensors):
        if (layer.is_cross_attention or layer.qk_head_dim != layer.v_head_dim
                or layer.logit_cap or layer.k_scale is not None or layer.v_scale is not None
                or sinks is not None or score_mod is not None or aux_tensors is not None
                or not math.isfinite(layer.scaling) or layer.scaling <= 0):
            raise ValueError('Unsupported PageKV attention variant, scaling, or quantized KV')

    @staticmethod
    def _canonical_queries(q, layer):
        # The ported gate/attention kernels use 1/sqrt(d). Preserve the model's
        # actual logits (Muse uses qk_scale_factor/d), including query moments.
        factor = layer.scaling * math.sqrt(layer.qk_head_dim)
        return q if math.isclose(factor, 1.0) else q * factor

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True,
                       sinks=None, score_mod=None, aux_tensors=None):
        self._check_layer(layer, sinks, score_mod, aux_tensors)
        if self.options.prefill_backend == 'fa4':
            result = self._forward_extend_fa4(q, k, v, layer, forward_batch, save_kv_cache)
        else:
            result = super().forward_extend(q, k, v, layer, forward_batch, save_kv_cache,
                                            sinks, score_mod, aux_tensors)
        if layer.sliding_window_size is not None and layer.sliding_window_size >= 0:
            return result
        batch = forward_batch
        is_quest = self.options.method == 'quest'
        queries = (None if is_quest else self._canonical_queries(q, layer).reshape(
            -1, layer.tp_q_head_num, layer.qk_head_dim))
        keys = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        offset = 0
        for row, (req, prefix, length) in enumerate(zip(
                batch.pagekv_requests, batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu)):
            state = self.states[req]
            entry = state['layers'].setdefault(layer.layer_id, dict(context=None, question=None, seen=0))
            if prefix != entry['seen'] or 'index' in entry or 'index_future' in entry:
                raise ValueError('PageKV requires contiguous prefill; reuse a fresh request for a new turn')
            if not is_quest:
                chunk = queries[offset:offset + length]
                split = max(0, min(length, state['boundary'] - prefix))
                # Keep only mergeable statistics: retaining raw Q defeats chunked
                # prefill's memory bound at long contexts. Context and question have
                # separate means/M2, including when the boundary crosses a chunk.
                for name, part in (('context', chunk[:split]), ('question', chunk[split:])):
                    if len(part):
                        moments = Moments.from_queries(part)
                        previous = entry[name]
                        entry[name] = moments if previous is None else previous.merge(moments)
            entry['seen'] += length
            offset += length
            if entry['seen'] == state['total']:
                ids = self.req_to_token[batch.req_pool_indices[row], :state['boundary']]
                if is_quest:
                    entry.pop('context')
                    entry.pop('question')
                    entry['index'] = quest.build_index(keys[ids], self.options, ids)
                else:
                    cov = mixed_covariance(entry.pop('context'), entry.pop('question'),
                                           self.options.mix, keys.shape[1])
                    if self.options.async_index_build:
                        self._submit_index(keys, cov, ids, entry)
                    else:
                        entry['index'] = build_index(keys[ids], cov, self.options, ids)
        return result

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True,
                       sinks=None, score_mod=None, aux_tensors=None):
        self._check_layer(layer, sinks, score_mod, aux_tensors)
        if layer.sliding_window_size is not None and layer.sliding_window_size >= 0:
            return super().forward_decode(q, k, v, layer, forward_batch, save_kv_cache,
                                          sinks, score_mod, aux_tensors)
        batch = forward_batch
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(layer, KVWriteLoc(batch.out_cache_loc), k, v)
        keys, values = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if keys.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('PageKV supports FP16/BF16 KV only')
        queries = self._canonical_queries(q, layer).reshape(batch.batch_size, layer.tp_q_head_num, layer.qk_head_dim)
        indexes = [self.states[r]['layers'][layer.layer_id]['index'] for r in batch.pagekv_requests]
        selector = quest if self.options.method == 'quest' else kernels
        if layer.layer_id not in self.plans:
            self.plans[layer.layer_id] = selector.gate_plan(
                queries, indexes, self.options.budget, dtype=torch.bfloat16)
        selected = selector.batched_select_keys(queries, indexes, self.options.budget,
                                                **self.plans[layer.layer_id])
        output = kernels.batched_sparse_attention(
            queries, keys, values, selected, self.req_to_token, batch.req_pool_indices,
            self.context, batch.seq_lens, self.options.sinks if self.options.resident_sinks else 0)
        return output.reshape(batch.batch_size, -1)
