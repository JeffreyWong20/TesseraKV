#!/usr/bin/env python3
"""Synthetic one-NoPE-layer cumulative decode with a growing resident tail.

OSL512 means511 decode forwards after the first output from prefill. All
requests participate in every step. CUDA Graph capture/build are excluded.
Independent components do not necessarily add to combined attention or block.
"""
import argparse
import csv
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch

from sglang.srt.layers.attention.pagekv import kernels, reference
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from nope_layer import capture, device_ms


def gpu_state():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=uuid',
                                   '--format=csv,noheader'], text=True).strip()
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader,nounits'], text=True)
    foreign = [line for line in processes.splitlines()
               if line.split(',')[0].strip() == uuid and int(line.split(',')[1]) != os.getpid()]
    assert not foreign, f'GPU timing contaminated by {foreign}'
    return subprocess.check_output(['nvidia-smi', '-i', gpu,
        '--query-gpu=uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw',
        '--format=csv,noheader'], text=True).strip()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--question', type=int, default=256)
    p.add_argument('--output', type=int, default=512)
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--kmeans-backend', choices=['torch', 'triton', 'flash_tf32', 'flash_tf32x3'], default='flash_tf32')
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assert not (args.output_dir/'results.json').exists()
    assert str(torch.backends.cuda.preferred_blas_library()) == '_BlasBackend.Cublaslt'
    telemetry = [gpu_state()]
    torch.manual_seed(38)
    bs, context, steps = args.batch, args.context, args.output-1
    seq = context + args.question + steps
    h, g, d, hidden, intermediate = 2, 16, 128, 6656, 19968
    dtype, device = torch.bfloat16, 'cuda'
    i32 = dict(dtype=torch.int32, device=device)
    k = torch.randn(bs*seq, h, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    table = torch.arange(bs*seq, **i32).reshape(bs, seq)
    q = torch.randn(steps, bs, h*g, d, device=device, dtype=dtype)
    x = torch.randn(steps, bs, hidden, device=device, dtype=dtype)
    w13 = torch.randn(hidden, 2*intermediate, device=device, dtype=dtype)
    w2 = torch.randn(intermediate, hidden, device=device, dtype=dtype)
    lengths = torch.full((bs,), context+args.question, **i32)
    contexts = torch.full((bs,), context, **i32)
    rows = torch.arange(bs, **i32)
    cu = torch.arange(bs+1, **i32)
    flush = torch.empty(48*1024*1024, device=device, dtype=torch.float32)
    cfg = reference.PagingConfig(page_size=64, kmeans_backend=args.kmeans_backend)
    covariance = torch.eye(d, device=device).expand(h, -1, -1).contiguous()
    # Same synthetic partition-shape reuse as nope_layer.py, but each request
    # owns distinct metadata and addresses. Index build is outside decode timing.
    base = reference.build_index(k[:context], covariance, cfg, table[0, :context])
    indexes = []
    for row in range(bs):
        copies = {f.name:getattr(base, f.name).clone() for f in fields(base)
                  if isinstance(getattr(base, f.name), torch.Tensor)}
        copies['slots'] += row*seq
        indexes.append(replace(base, **copies))
    out = torch.empty_like(q[0])
    space = (torch.empty(bs*h*g, 16, d, device=device), torch.empty(bs*h*g, 16, device=device))
    timing_rows = []

    def timed(method, metric, fn):
        graph = capture(fn)
        # A second replay must reset and traverse the same growing-length path.
        graph.replay()
        torch.cuda.synchronize()
        ms = device_ms(graph.replay, flush, iters=args.iters, warmup=2)
        row = dict(context=context, batch=bs, output_tokens_per_request=args.output,
                   decode_forwards=steps, method=method, metric=metric,
                   cumulative_ms=ms, mean_step_ms=ms/steps)
        timing_rows.append(row)
        print(json.dumps(row), flush=True)
        del graph

    def ff_step(t):
        a, b = (x[t] @ w13).chunk(2, -1)
        return (torch.nn.functional.silu(a)*b) @ w2

    def ff_sequence():
        for t in range(steps):
            ff_step(t)

    def dense_step(t):
        return flash_attn_with_kvcache(q=q[t], k_cache=k[:, None], v_cache=v[:, None],
            page_table=table, cache_seqlens=lengths, cu_seqlens_q=cu,
            cu_seqlens_k_new=cu, max_seqlen_q=1, softmax_scale=d**-.5, ver=4, causal=False)

    def dense_sequence(with_ffn=False):
        for t in range(steps):
            lengths.fill_(context+args.question+t+1)
            dense_step(t)
            if with_ffn:ff_step(t)

    timed('shared', 'FFN', ff_sequence)
    timed('dense', 'attention', dense_sequence)
    assert lengths.tolist() == [seq]*bs
    timed('dense', 'attention+FFN', lambda:dense_sequence(True))
    for budget in (512,):
        selected = torch.empty(steps, bs, h, budget, **i32)
        plan = kernels.gate_plan(q[0], indexes, budget, dtype=dtype)
        def select(t):
            return kernels.batched_select_keys(q[t], indexes, budget, output=selected[t], **plan)
        for t in range(steps):select(t)
        # Protect sink/tail exclusion and request isolation, including last step.
        for t in (0, steps-1):
            for row in range(bs):
                live = selected[t,row][selected[t,row]>=0]
                assert ((live>=row*seq+cfg.sinks)&(live<row*seq+context)).all().item()
        def sparse(t):
            return kernels.batched_sparse_attention(q[t], k, v, selected[t], table,
                rows, contexts, lengths, cfg.sinks, output=out, workspace=space)
        def sequence(component):
            for t in range(steps):
                if component != 'indexer':lengths.fill_(context+args.question+t+1)
                if component != 'sparse attention':select(t)
                if component != 'indexer':sparse(t)
                if component == 'attention+FFN':ff_step(t)
        # Graph/eager checks at both ends use the real production attention.
        for t in (0, steps-1):
            lengths.fill_(context+args.question+t+1)
            select(t);expected = sparse(t).clone()
            graph = capture(lambda:sparse(t));graph.replay()
            torch.testing.assert_close(out, expected, atol=.006, rtol=.02)
            del graph
        for component in ('indexer','sparse attention','attention','attention+FFN'):
            timed(f'B{budget}', component, lambda:sequence(component))
        assert lengths.tolist() == [seq]*bs
        del selected, plan
    telemetry.append(gpu_state())
    source = [Path(__file__), Path(kernels.__file__), Path(reference.__file__)]
    report = dict(state='passed',config={**vars(args),'output_dir':str(args.output_dir)},
        scope='Synthetic single NoPE layer, complete fixed batch, growing resident question/generated tail; excludes projections, normalization, KV writes and index build',
        timing=f'Median of{args.iters} complete{steps}-forward graph replays; cold L2 before sequence, normal reuse inside sequence; per-step length-update cost included in attention timings',
        qk_scale=d**-.5, covariance='identity synthetic',logical_page_size=64,physical_page_size=1,
        blas=str(torch.backends.cuda.preferred_blas_library()),telemetry=telemetry,
        validation='Physical selection ranges and graph/eager sparse attention at first/last steps; final length and full-batch step count',
        rows=timing_rows,source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source})
    (args.output_dir/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.output_dir/'decode-sequence.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(timing_rows[0]));w.writeheader();w.writerows(timing_rows)


if __name__=='__main__':
    main()
