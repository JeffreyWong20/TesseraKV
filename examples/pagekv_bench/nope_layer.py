#!/usr/bin/env python3
"""One global (NoPE) layer, prefill and decode, ours against dense FlashAttention.

Synthetic isolated components of one NoPE layer. Do not multiply this table
by layer count to reconstruct whole-model wall time or asynchronous overlap.

The prefill rows are what the method adds. Dense attention estimates no query
covariance, transforms no keys and runs no k-means, so those cells are empty by
construction. Attention itself is dense on both sides -- only the decode reads
sparsely -- and FFN is unchanged on both, which is what makes the two of them the
scale to read the additions against. `- CSR packing` has no counterpart in that
table: `content_groups` returns its centroids and offsets from the same fused
call, while `build_index` walks its pages in Python.

Every iteration starts on a flushed L2, and the decode is replayed from a CUDA
graph. Sparse attention reads the whole batch in one pair of launches. The
other attention row measures the gate and key selection separately; cold-cache
component timings need not sum to the combined attention timing.
"""

import argparse
import csv
import math
from dataclasses import fields, replace

import torch

from sglang.srt.layers.attention.pagekv import kernels
from sglang.srt.layers.attention.pagekv.reference import (
    Moments, PagingConfig, build_index, lloyd, mixed_covariance,
)

PREFILL = ['covariance estimation', 'index build', '- key transformation',
           '- k-mean', 'attn', 'FFN']
DECODE = ['attention', '- sparse attention', '- all others inside attention', 'ffn']
# A row with no counterpart in the vLLM table, printed only with --extra-rows.
EXTRA_PREFILL = []


def layout(args):
    if args.prefill_only:
        return [('Prefill', list(PREFILL))]
    return [('Prefill', list(PREFILL)), ('Decode', list(DECODE))]


def device_ms(fn, flush, iters=10, warmup=3):
    """Median device milliseconds for one call, on a cold L2."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(True) for _ in range(iters)]
    stops = [torch.cuda.Event(True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        torch.cuda.synchronize()
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    got = sorted(a.elapsed_time(b) for a, b in zip(starts, stops))
    return got[len(got) // 2]


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def measure(args, rows, budgets, fa_version):
    """Every cell for one batch size, keyed by (section, row) then column."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    def _fa_sgl_impl(*, cu_seqlens_k, version, **kwargs):
        return flash_attn_with_kvcache(cu_seqlens_k_new=cu_seqlens_k, ver=version, **kwargs)

    device, dtype = torch.device('cuda'), torch.bfloat16
    isl, qh, kvh, dim = args.isl, args.q_heads, args.kv_heads, args.dim
    context = args.context if args.context is not None else isl
    group, scale = qh // kvh, dim ** -0.5
    i32 = dict(device=device, dtype=torch.int32)
    flush = torch.empty(48 * 1024 * 1024, dtype=torch.float32, device=device)
    torch.manual_seed(0)
    cells: dict[tuple[str, str], dict[str, float]] = {}

    def put(section, row, col, value):
        cells.setdefault((section, row), {})[col] = value

    # ------------------------------------------------------------- prefill
    w13 = torch.randn(args.hidden, 2 * args.intermediate, device=device, dtype=dtype)
    w2 = torch.randn(args.intermediate, args.hidden, device=device, dtype=dtype)
    tokens = rows * isl
    qp = torch.randn(tokens, qh, dim, device=device, dtype=dtype)
    kpool = torch.randn(rows * (-(-isl // args.kv_page_size)), args.kv_page_size,
                        kvh, dim, device=device, dtype=dtype)
    vpool = torch.randn_like(kpool)
    kp, vp = kpool.view(-1, kvh, dim)[:tokens], vpool.view(-1, kvh, dim)[:tokens]
    cu = (torch.arange(rows + 1, **i32) * isl).contiguous()
    # The pool is paged; its flat view is token major, which is the addressing the
    # global page table and the sparse kernel both use.
    page = args.kv_page_size
    prefill_pages = -(-isl // page)
    prefill_table = torch.arange(rows * prefill_pages, **i32).view(rows, prefill_pages)
    prefill_lens = torch.full((rows,), isl, **i32)
    chunk = min(tokens, args.ffn_chunk)
    hidden_p = torch.randn(chunk, args.hidden, device=device, dtype=dtype)

    def prefill_attn():
        return _fa_sgl_impl(q=qp, k_cache=kpool, v_cache=vpool,
                            page_table=prefill_table, cache_seqlens=prefill_lens,
                            cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=isl,
                            softmax_scale=scale, version=fa_version, causal=True)

    def prefill_ffn():
        # In chunks the intermediate activation fits in, which is what a chunked
        # prefill does anyway: at 32 x 32k the gate/up projection alone is 80 GB.
        for start in range(0, tokens, chunk):
            a, b = (hidden_p[:min(chunk, tokens-start)] @ w13).chunk(2, dim=-1)
            (torch.nn.functional.silu(a) * b) @ w2

    # Isolated attention kernels; canonical KV already populated for both arms.
    # Production PageKV packing/gather is timed, with metadata rebuilt each call.
    from types import SimpleNamespace
    from sglang.srt.layers.attention.pagekv_backend import PageKVBackend
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    backend = PageKVBackend.__new__(PageKVBackend)
    backend._fa4 = flash_attn_varlen_func
    backend.req_to_token = torch.arange(tokens, **i32).reshape(rows, isl)
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda layer_id: (kp, vp))
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=qh, qk_head_dim=dim,
                            sliding_window_size=-1, scaling=scale)
    batch = SimpleNamespace(extend_prefix_lens_cpu=[0]*rows,
        extend_seq_lens_cpu=[isl]*rows, req_pool_indices=torch.arange(rows, **i32))
    def ours_prefill_attn():
        backend._fa4_metadata = {}
        return backend._forward_extend_fa4(qp, kp, vp, layer, batch, False)
    expected, actual = prefill_attn().reshape(tokens, qh, dim), ours_prefill_attn().reshape(tokens, qh, dim)
    sample = torch.linspace(0, tokens-1, min(tokens, 1024), device=device).long()
    torch.testing.assert_close(actual[sample], expected[sample], atol=.02, rtol=.02)
    del expected, actual
    print('FA4_PREFILL_OUTPUT_CHECK_PASSED', flush=True)
    t_prefill_attn = device_ms(prefill_attn, flush, iters=3, warmup=1)
    t_ours_prefill_attn = device_ms(ours_prefill_attn, flush, iters=3, warmup=1)
    t_prefill_ffn = device_ms(prefill_ffn, flush, iters=3, warmup=1)

    q3 = qp.view(rows, isl, qh, dim)
    keys3 = kp.view(rows, isl, kvh, dim)[:, :context]
    heavy = 3 if args.prefill_only else (1 if rows > 8 else 3)
    cfg = PagingConfig(page_size=args.page, iterations=args.kmeans_iters,
                       kmeans_backend=args.kmeans_backend)
    pages = math.ceil((context - args.sinks) / args.page)
    split = isl - args.question

    # Factorization is included in build_index. Keep the statistics-only row
    # disjoint from that parent row; older tables counted the factor twice.
    def factor(sigma):
        root, failed = torch.linalg.cholesky_ex(sigma)
        if bool(failed.any()):
            eig, vectors = torch.linalg.eigh(sigma)
            root = vectors * eig.clamp_min(0).sqrt()[:, None, :]
        return root

    def covariance():
        for r in range(rows):
            mixed_covariance(Moments.from_queries(q3[r][:split]),
                             Moments.from_queries(q3[r][split:]), cfg.mix, kvh)

    t_cov = device_ms(covariance, flush, iters=heavy, warmup=1)

    cov = mixed_covariance(Moments.from_queries(q3[0][:split]),
                           Moments.from_queries(q3[0][split:]), cfg.mix, kvh).float()
    root = factor(cov)
    raw = keys3[0].transpose(0, 1).float()

    def transform():
        for _ in range(rows):
            torch.bmm(raw, root)

    t_transform = device_ms(transform, flush, iters=heavy, warmup=1)
    features = torch.bmm(raw, root)[:, args.sinks:].contiguous()

    def kmeans():
        for _ in range(rows):
            lloyd(features, pages, cfg.iterations, backend=cfg.kmeans_backend)

    t_kmeans = device_ms(kmeans, flush, iters=heavy, warmup=1)

    slot_ids = torch.arange(context, **i32)
    index = build_index(keys3[0], cov, cfg, slot_ids)

    def build_all():
        for _ in range(rows):
            build_index(keys3[0], cov, cfg, slot_ids)

    # Timed over the batch like every other prefill row: the packing is a host
    # loop, so a single call scaled by `rows` swings by half on a busy node.
    # `build_index` runs the whitener, the transform, Lloyd and the CSR packing
    # back to back. Timed whole, because the parts now pipeline into each other
    # closely enough that taking three of them out of the total goes negative.
    t_build = device_ms(build_all, flush, iters=heavy, warmup=1)

    print(f"batch {rows}: {index.centroids.shape[1]} pages over {context - args.sinks} "
          f"clustered keys (mean {(context - args.sinks) / pages:.1f}) | build_index "
          f"{t_build / rows:.1f} ms per request", flush=True)

    # `build_index` is handed the covariance, so the estimate is its own stage;
    # the transform and Lloyd are inside the build and are indented under it.
    for row, value in (('covariance estimation', t_cov), ('index build', t_build),
                       ('- key transformation', t_transform), ('- k-mean', t_kmeans)):
        put('Prefill', row, 'Full', float('nan'))
        for b in budgets:
            put('Prefill', row, f'Ours B={b}', value)
    for row, value in (('attn', t_prefill_attn), ('FFN', t_prefill_ffn)):
        for col in ['Full'] + [f'Ours B={b}' for b in budgets]:
            put('Prefill', row, col, value)

    for b in budgets:
        put('Prefill', 'attn', f'Ours B={b}', t_ours_prefill_attn)

    if args.prefill_only:
        return cells

    # -------------------------------------------------------------- decode
    seq = isl + args.osl
    page = args.kv_page_size
    decode_pages = -(-seq // page)
    kdpool = torch.randn(rows * decode_pages, page, kvh, dim, device=device, dtype=dtype)
    vdpool = torch.randn_like(kdpool)
    kd, vd = kdpool.view(-1, kvh, dim), vdpool.view(-1, kvh, dim)
    dense_table = torch.arange(rows * decode_pages, **i32).view(rows, decode_pages)
    dense_lens = torch.full((rows,), seq, **i32)
    # Token slots for the sparse arms, which address the flat pool directly.
    token_table = (torch.arange(rows, **i32)[:, None] * (decode_pages * page)
                   + torch.arange(seq, **i32)[None, :])
    cud = torch.arange(rows + 1, **i32)
    qd = torch.randn(rows, qh, dim, device=device, dtype=dtype)
    hd = torch.randn(rows, args.hidden, device=device, dtype=dtype)
    length = torch.full((1,), seq, **i32)

    def dense_decode():
        return _fa_sgl_impl(q=qd, k_cache=kdpool, v_cache=vdpool,
                            page_table=dense_table, cache_seqlens=dense_lens,
                            cu_seqlens_q=cud, cu_seqlens_k=cud, max_seqlen_q=1,
                            softmax_scale=scale, version=fa_version, causal=False)

    def decode_ffn():
        a, b = (hd @ w13).chunk(2, dim=-1)
        return (torch.nn.functional.silu(a) * b) @ w2

    def timed(fn):
        return device_ms(capture(fn).replay, flush, iters=20)

    put('Decode', 'attention', 'Full', timed(dense_decode))
    put('Decode', 'ffn', 'Full', timed(decode_ffn))
    for row in ('- sparse attention', '- all others inside attention'):
        put('Decode', row, 'Full', float('nan'))

    # Reuse the partition shape, but never alias metadata or physical KV across
    # requests: that would benchmark shared-cache reuse absent from real batches.
    indexes = []
    for r in range(rows):
        copies = {f.name: getattr(index, f.name).clone() for f in fields(index)
                  if isinstance(getattr(index, f.name), torch.Tensor)}
        copies['slots'] += r * decode_pages * page
        indexes.append(replace(index, **copies))
    for budget in budgets:
        col = f'Ours B={budget}'
        width = args.sinks + budget + args.osl
        selected = torch.empty((rows, kvh, budget), **i32)
        outs = torch.empty(rows, qh, dim, device=device, dtype=dtype)
        space = (torch.empty(rows * qh, 16, dim, device=device, dtype=torch.float32),
                 torch.empty(rows * qh, 16, device=device, dtype=torch.float32))
        row_ids = torch.arange(rows, **i32)
        contexts = torch.full((rows,), isl, **i32)
        lengths = torch.full((rows,), seq, **i32)

        plan = kernels.gate_plan(qd, indexes, budget, dtype=torch.bfloat16) if budget else None

        def gate():
            if budget:
                kernels.batched_select_keys(qd, indexes, budget, output=selected, **plan)

        def sparse():
            kernels.batched_sparse_attention(qd, kd, vd, selected, token_table, row_ids,
                                             contexts, lengths, args.sinks,
                                             output=outs, workspace=space)

        gate()
        for r in range(rows):
            live = selected[r][selected[r] >= 0]
            assert bool(((live >= r * decode_pages * page) &
                         (live < r * decode_pages * page + isl)).all())
        sparse()
        torch.cuda.synchronize()
        t_gate, t_sparse = timed(gate), timed(sparse)
        def attention():
            gate()
            sparse()
        t_attention = timed(attention)
        put('Decode', 'attention', col, t_attention)
        put('Decode', '- sparse attention', col, t_sparse)
        put('Decode', '- all others inside attention', col, t_gate)
        put('Decode', 'ffn', col, cells[('Decode', 'ffn')]['Full'])
        print(f"batch {rows} [B={budget}]: width {width} = {args.sinks} sinks + "
              f"{budget} budget + {args.osl} tail | gate {t_gate:.3f} + sparse "
              f"{t_sparse:.3f}; combined {t_attention:.3f} ms", flush=True)
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--isl', type=int, default=32768)
    ap.add_argument('--context', type=int, default=None,
                    help='Context keys only; with --prefill-only require ISL=context+question. '
                         'Omitting this retains the historical synthetic table input.')
    ap.add_argument('--osl', type=int, default=512)
    ap.add_argument('--budgets', default='512,128')
    ap.add_argument('--page', type=int, default=64, help='k-means target group size')
    ap.add_argument('--batch', default='1,32', help='comma separated batch sizes')
    ap.add_argument('--sinks', type=int, default=4)
    ap.add_argument('--kmeans-iters', type=int, default=10)
    ap.add_argument('--kmeans-backend', choices=['torch', 'triton', 'flash_tf32', 'flash_tf32x3'], default='flash_tf32')
    ap.add_argument('--prefill-only', action='store_true')
    ap.add_argument('--question', type=int, default=256)
    ap.add_argument('--hidden', type=int, default=6656)
    ap.add_argument('--intermediate', type=int, default=19968)
    ap.add_argument('--q-heads', type=int, default=32)
    ap.add_argument('--kv-heads', type=int, default=2)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=13)
    ap.add_argument('--ffn-chunk', type=int, default=32768)
    ap.add_argument('--kv-page-size', type=int, default=1,
                    help='tokens per KV cache page, as the engine is configured; the '
                         'dense arms index through it, the sparse arms address tokens')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--extra-rows', action='store_true',
                    help='also show the CSR packing, which the vLLM table has no '
                         'column for')
    args = ap.parse_args()
    if args.context is not None and (not args.prefill_only
            or args.context <= args.sinks or args.isl != args.context + args.question):
        ap.error('--context requires --prefill-only and ISL=context+question, context>sinks')
    budgets = [int(x) for x in args.budgets.split(',')]
    batches = [int(x) for x in str(args.batch).split(',')]

    fa_version = 4 if torch.cuda.get_device_capability()[0] >= 10 else 3
    cols = ['Full'] + [f'Ours B={b}' for b in budgets]

    print(f"{torch.cuda.get_device_name(0)} | one global layer | ISL {args.isl} OSL "
          f"{args.osl} | batches {batches} | {args.q_heads}Q/{args.kv_heads}KV dim "
          f"{args.dim} | hidden {args.hidden} ffn {args.intermediate} | k-means group "
          f"{args.page} x {args.kmeans_iters} iters | KV page {args.kv_page_size} | "
          f"Lloyd backend {args.kmeans_backend} | covariance row excludes factorization | "
          f"dense = FA{fa_version}; gate GEMM BF16 input/output, FP32 softmax/rank, "
          f"split gate at {kernels.SPLIT_GATE_MIN_PAGES} padded clusters\n", flush=True)

    tables = {rows: measure(args, rows, budgets, fa_version) for rows in batches}

    sections = layout(args)
    pad = max(len(r) for _, rs in sections for r in rs) + 2
    for rows, cells in tables.items():
        print(f"\n================ batch size {rows} ================")
        for section, names in sections:
            print(f'\n{section}  time/ms'.ljust(pad) + ''.join(f'{c:>14}' for c in cols))
            print('-' * (pad + 14 * len(cols)))
            for name in names:
                got = cells.get((section, name), {})
                line = f'{name:<{pad}}'
                for c in cols:
                    v = got.get(c)
                    line += f"{'-':>14}" if v is None or v != v else f'{v:>14.3f}'
                print(line)
    print(f"\nOne global layer; Muse-Glimmer has {args.layers} and the rest are "
          "sliding-window and untouched.\n`- all others inside attention` is the gate, "
          "whose page product is one batched cuBLAS call. Gate uses one or two Triton "
          "launches; sparse attention uses split-K plus merge for the whole batch.")

    if not args.csv:
        return
    with open(args.csv, 'w', newline='') as fh:
        out = csv.writer(fh)
        blank = [''] * (1 + len(cols))
        out.writerow(['Prefill', 'Context', 'ISL', f'{args.isl // 1024}K'])
        out.writerow(['nope layer only', '', 'OSL', args.osl])
        out.writerow(blank)
        out.writerow(['Topk Buget', ''] + budgets)
        out.writerow(['cluster size', ''] + [args.page] * len(budgets))
        for rows, cells in tables.items():
            out.writerow(blank)
            out.writerow([f'batch size {rows}'] + [''] * len(cols))
            out.writerow(['time/ms'] + [f"{'Full' if c == 'Full' else 'Ours'}(time/ms)"
                                        for c in cols])
            for section, names in sections:
                if section != 'Prefill':
                    out.writerow(blank)
                    out.writerow([section] + [''] * len(cols))
                for name in names:
                    got = cells.get((section, name), {})
                    row = [name]
                    for c in cols:
                        v = got.get(c)
                        row.append('' if v is None else '-' if v != v else f'{v:.3f}')
                    out.writerow(row)
    print(f'\nwrote {args.csv}')


if __name__ == '__main__':
    main()
