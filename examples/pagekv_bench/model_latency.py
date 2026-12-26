"""MiniSGL step_2's metric on the actual SGLang model, with full decode CUDA graphs.

Serial chunked prefill bounds temporary query-statistics memory; all requests
then decode together. Capacity failures remain explicit cells, never smaller BS.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time

import torch


@torch.inference_mode()
def run_batch(bench, args, context, size, output):
    from sglang.benchmark.one_batch import prepare_synthetic_inputs_for_latency_test
    bench.clear()
    runner = bench.torch_runner
    profiler = getattr(args, '_profiler', None)
    width = context + args.question
    rng = torch.Generator().manual_seed(38)
    prompts = torch.randint(2, args.vocab_size, (size, width), generator=rng).tolist()
    reqs = prepare_synthetic_inputs_for_latency_test(size, width, prompts)
    spans = []
    graph_checks = []
    original = runner.forward

    captures_before = getattr(runner.decode_cuda_graph_runner, 'capture_count', 0)
    capture_ms_before = getattr(runner.decode_cuda_graph_runner, 'capture_ms', 0.0)

    def timed(batch, *a, **kw):
        if profiler: profiler.phase='decode' if batch.forward_mode.is_decode() else 'prefill'
        graph = runner.decode_cuda_graph_runner
        if batch.forward_mode.is_decode() and hasattr(graph, 'needs_capture') and graph.needs_capture(batch):
            # Repeating this forward writes the same token to the same KV slot.
            # Capture belongs to setup, never steady-state decode throughput.
            original(batch, *a, **kw)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = original(batch, *a, **kw)
        stop.record()
        if batch.forward_mode.is_decode():
            assert result.can_run_graph, 'Decode fell back to eager execution'
        if args.verify_graph and batch.forward_mode.is_decode():
            actual = result.logits_output.next_token_logits.clone()
            runner.decode_cuda_graph_runner = None
            try:
                expected = original(batch, *a, **kw).logits_output.next_token_logits
            finally:
                runner.decode_cuda_graph_runner = graph
            error = (actual - expected).abs().max().item()
            torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.01)
            graph_checks.append(error)
        if profiler and batch.forward_mode.is_decode():
            profiler.after_decode()
        spans.append((batch.forward_mode.is_decode(), start, stop))
        return result

    runner.forward = timed
    torch.cuda.synchronize()
    measurement_start_unix = time.time()
    started = time.perf_counter()
    combined, next_ids = None, []
    request_timings = []
    try:
        for req in reqs:
            request_started = time.perf_counter()
            req.sampling_params.custom_params = {'pagekv_context_length': context}
            req.sampling_params.max_new_tokens = output
            for start in range(0, width, args.chunk):
                end = min(start + args.chunk, width)
                if start:
                    req.prefix_indices = runner.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, :start].to(torch.int64)
                req.set_extend_range(start, end)
                tokens, _, batch = bench.extend([req])
            # All requests arrive at `started`; include waiting behind earlier
            # requests. A blocking copy defines actual host-visible first token.
            first_token = tokens.detach().cpu().reshape(-1).tolist()
            visible = time.perf_counter()
            assert len(first_token) == 1
            request_timings.append(dict(request=len(request_timings),
                prefill_start_ms=(request_started-started)*1000,
                ttft_ms=(visible-started)*1000,
                service_to_first_token_ms=(visible-request_started)*1000,
                first_token_id=first_token[0]))
            if len(request_timings) % 8 == 0:
                print('FIRST_TOKENS_VISIBLE', len(request_timings), size,
                      request_timings[-1]['ttft_ms'], flush=True)
            next_ids.append(tokens)
            if combined is None:
                combined = batch
            else:
                combined.merge_batch(batch)
        tokens = torch.cat(next_ids)
        # Count index readiness in prefill wall time, including pending worker
        # work. Otherwise async work can disappear into untimed graph setup.
        torch.cuda.current_stream().synchronize()
        batch_first_tokens_ready_wall_ms = (time.perf_counter()-started)*1000
        index_wait_started = time.perf_counter()
        backend = runner.attn_backend
        if hasattr(backend, 'finish_indexes'):
            backend.finish_indexes()
        torch.cuda.current_stream().synchronize()
        index_ready_wait_ms = (time.perf_counter() - index_wait_started) * 1000
        prefill_ready_wall_ms = (time.perf_counter() - started) * 1000
        decode_started = time.perf_counter()
        for _ in range(output - 1):
            tokens, _ = bench.decode(tokens, combined)
        torch.cuda.synchronize()
        decode_phase_wall_ms = (time.perf_counter() - decode_started) * 1000
        wall_ms = (time.perf_counter() - started) * 1000
    finally:
        runner.forward = original
    decode = [a.elapsed_time(b) for is_decode, a, b in spans if is_decode]
    prefill = sum(a.elapsed_time(b) for is_decode, a, b in spans if not is_decode)
    assert len(decode) == output - 1 and len(combined.reqs) == size
    row = dict(measurement_start_unix=measurement_start_unix, measurement_end_unix=time.time(),
               context=context, batch=size, status='ok', output_tokens=size * output,
               request_timings=request_timings,
               ttft_definition='Common offline batch arrival to each first sampled token on CPU; includes waiting within this serial-prefill batch; excludes external queue/network/tokenization/model load',
               graphs=True, graph_decode_steps=len(decode),
               graph_eager_checks=len(graph_checks),
               graph_eager_max_abs_error=max(graph_checks, default=None),
               graph_captures=getattr(runner.decode_cuda_graph_runner, 'capture_count', 0) - captures_before,
               graph_capture_ms=getattr(runner.decode_cuda_graph_runner, 'capture_ms', 0.0) - capture_ms_before,
               decode_steps=len(decode), decode_forward_ms=sum(decode),
               decode_step_ms=decode, decode_phase_wall_ms=decode_phase_wall_ms,
               decode_step_median_ms=statistics.median(decode[1:] or decode),
               prefill_forward_ms=prefill, wall_ms=wall_ms,
               prefill_ready_wall_ms=prefill_ready_wall_ms,
               index_ready_wait_ms=index_ready_wait_ms,
               batch_first_tokens_ready_wall_ms=batch_first_tokens_ready_wall_ms,
               decode_tps=size * output * 1000 / sum(decode),
               actual_decode_tokens_per_second=size * (output - 1) * 1000 / sum(decode),
               end_to_end_tps=size * output * 1000 / wall_ms)
    del combined, batch, reqs, req
    gc.collect()
    return row


def main(args):
    from sglang.benchmark import one_batch as api
    os.environ['SGLANG_PAGEKV_CONFIG'] = json.dumps({'budget': args.budget, 'method': args.method, 'page_size': args.logical_page_size,
        'kmeans_backend': getattr(args, 'kmeans_backend', 'torch'),
        'async_index_build': getattr(args, 'async_index_build', False),
        'prefill_backend': getattr(args, 'prefill_backend', 'triton')})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / 'results.json'
    if report_path.exists():
        raise ValueError('Use a fresh result directory')
    server = api.ServerArgs(
        model_path=args.model, attention_backend=args.backend, page_size=1,
        disable_radix_cache=True, disable_overlap_schedule=True,
        disable_hybrid_swa_memory=True, skip_server_warmup=True,
        cuda_graph_backend_decode='full', cuda_graph_backend_prefill='disabled',
        cuda_graph_bs_decode=sorted({1, *args.batches}),
        max_running_requests=max(args.batches), mem_fraction_static=args.mem_fraction,
        context_length=max(args.contexts) + args.question + args.output + 16,
        chunked_prefill_size=args.chunk, moe_runner_backend='triton',
        max_total_tokens=args.max_total_tokens,
    )
    server.resolve_once()
    api._set_envs_and_config(server)
    api.publish(server, role='scheduler', ranks=api.SpawnRanks(world_rank=0))
    api.initialize_moe_config()
    api.initialize_fp8_gemm_config()
    api.initialize_fp4_gemm_config()
    bench, tokenizer = api.load_model(server, api.PortArgs.init_new(server), 0, 0)
    args.vocab_size = tokenizer.vocab_size
    report = dict(vars(args), gpu=torch.cuda.get_device_name(),
                  max_total_tokens=bench.torch_runner.max_total_num_tokens, rows=[], warmups=[],
                  torch_float32_precision=torch.get_float32_matmul_precision(),
                  torch_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  cpu_affinity=sorted(os.sched_getaffinity(0)),
                  graphs=True, actual_page_size=getattr(bench.torch_runner, 'page_size', server.page_size),
                  prefill_policy='serial_requests_chunked',
                  pagekv_gemm_dtype='bfloat16' if args.backend == 'pagekv' else None,
                  pagekv_gate_dtype='float32' if args.backend == 'pagekv' else None,
                  pagekv_split_gate_min_pages=4096 if args.backend == 'pagekv' else None,
                  metric='Per-request host-visible offline TTFT; full-model CUDA Graph decode forward time',
                  note='OSL512 includes one prefill token and511 actual decode forwards; use decode_forward_ms for cumulative GPU latency, not legacy decode_tps')
    report['output_dir'] = str(args.output_dir)
    def save():
        report_path.write_text(json.dumps(report, indent=2))
    save()
    for context in args.contexts:
        for size in args.batches:
            required = size * (context + args.question + args.output)
            assert required <= report['max_total_tokens'], 'Requested cell exceeds KV capacity'
            print('WARMUP_FULL_SEQUENCE', context+args.question, size, flush=True)
            report['warmups'].append(run_batch(bench, args, context, size, args.output)); save()
            for repeat in range(args.repeats):
                print('MEASURE_START', context+args.question, repeat, flush=True)
                row = run_batch(bench, args, context, size, args.output)
                row.update(input_length=context+args.question, repeat=repeat)
                report['rows'].append(row); save()
                print('MEASURE_DONE', json.dumps({k:row[k] for k in ['input_length','repeat','decode_steps','decode_forward_ms','decode_phase_wall_ms','graph_capture_ms']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--method', choices=['pagekv', 'quest'], default='pagekv')
    p.add_argument('--logical-page-size', type=int, default=64)
    p.add_argument('--kmeans-backend', choices=['torch', 'triton', 'flash_tf32'], default='torch')
    p.add_argument('--async-index-build', action='store_true')
    p.add_argument('--prefill-backend', choices=['triton', 'fa4'], default='triton')
    p.add_argument('--backend', choices=['fa4', 'triton', 'pagekv'], required=True)
    p.add_argument('--contexts', type=int, nargs='+', default=[8192, 32768, 131072, 262144])
    p.add_argument('--batches', type=int, nargs='+', default=[4, 8, 16, 32, 64, 128])
    p.add_argument('--verify-graph', action='store_true', help='Compare every decode to eager; diagnostic only')
    p.add_argument('--budget', type=int, default=512)
    p.add_argument('--question', type=int, default=256)
    p.add_argument('--output', type=int, default=512)
    p.add_argument('--chunk', type=int, default=4096)
    p.add_argument('--mem-fraction', type=float, default=0.90)
    p.add_argument('--max-total-tokens', type=int, default=None)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--output-dir', type=Path, required=True)
    main(p.parse_args())
