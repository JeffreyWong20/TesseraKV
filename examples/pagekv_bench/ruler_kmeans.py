"""Paired K-means quality experiment on archived kvpage RULER token IDs.

Offline BS1 greedy generation with full CUDA-Graph decode. This measures task
quality, not serving throughput. All arms retain the same prefill and gate.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def main(args):
    import pandas as pd
    import torch
    from transformers import GenerationConfig
    from sglang.benchmark import one_batch as api

    rows = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    assert len({row['id'] for row in rows}) == len(rows)
    assert all(4 < r['context_length'] < len(r['prompt_ids']) for r in rows)
    maximum = max(len(r['prompt_ids']) + r['max_tokens'] for r in rows)
    assert maximum <= 32768
    spec = importlib.util.spec_from_file_location('kvpage_scoring', args.scoring)
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    config = dict(budget=args.budget, kmeans_backend=args.kmeans_backend,
                  async_index_build=True, prefill_backend='fa4')
    os.environ['SGLANG_PAGEKV_CONFIG'] = json.dumps(config)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.preferred_blas_library('cublaslt')
    torch.manual_seed(0)
    source = Path(__file__).resolve().parents[2]
    files = [Path(__file__), source/'python/sglang/srt/layers/attention/pagekv_backend.py']
    files += sorted((source/'python/sglang/srt/layers/attention/pagekv').glob('*.py'))
    protocol = dict(model=str(args.model.resolve()), config=config, expected=len(rows),
                    prompts=str(args.prompts.resolve()), prompts_sha256=sha(args.prompts),
                    scoring=str(args.scoring.resolve()), scoring_sha256=sha(args.scoring),
                    chunk=4096, batch=1, temperature=0, deterministic_algorithms=True,
                    torch=str(torch.__version__), blas=str(torch.backends.cuda.preferred_blas_library()),
                    source_sha256={str(p.relative_to(source)): sha(p) for p in files},
                    scope='Archived RULER prompts, fresh paired PageKV arms; not a paper reproduction')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/'protocol.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == protocol, 'Resume protocol changed'
    else:
        write_json(manifest, protocol)
    result_file = args.output/'results.jsonl'
    results = [json.loads(s) for s in result_file.read_text().splitlines()] if result_file.exists() else []
    done = {r['id'] for r in results}
    assert len(done) == len(results) and done <= {r['id'] for r in rows}

    def summarize():
        if not results:
            return
        scores = scoring.calculate_metrics(pd.DataFrame(results))
        complete = len(results) == len(rows)
        write_json(args.output/'summary.json', dict(
            count=len(results), expected=len(rows), complete=complete, task_scores=scores,
            macro=sum(v['string_match'] for v in scores.values())/len(scores) if complete else None))

    if done == {r['id'] for r in rows}:
        summarize()
        return
    server = api.ServerArgs(
        model_path=str(args.model), attention_backend='pagekv', page_size=1,
        disable_radix_cache=True, disable_overlap_schedule=True,
        disable_hybrid_swa_memory=True, skip_server_warmup=True,
        cuda_graph_backend_decode='full', cuda_graph_backend_prefill='disabled',
        cuda_graph_bs_decode=[1], max_running_requests=1, mem_fraction_static=.80,
        context_length=32768, chunked_prefill_size=4096,
        moe_runner_backend='triton', max_total_tokens=40960)
    server.resolve_once()
    api._set_envs_and_config(server)
    api.publish(server, role='scheduler', ranks=api.SpawnRanks(world_rank=0))
    api.initialize_moe_config()
    api.initialize_fp8_gemm_config()
    api.initialize_fp4_gemm_config()
    bench, tokenizer = api.load_model(server, api.PortArgs.init_new(server), 0, 0)
    runner = bench.torch_runner
    backend = runner.attn_backend
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    original_forward = runner.forward
    graph_steps = 0

    def checked_forward(batch, *a, **kw):
        nonlocal graph_steps
        result = original_forward(batch, *a, **kw)
        if batch.forward_mode.is_decode():
            assert result.can_run_graph, 'Decode must use CUDA Graph'
            graph_steps += 1
        return result

    runner.forward = checked_forward
    try:
        with torch.inference_mode():
            for row in rows:
                if row['id'] in done:
                    continue
                backend.finish_indexes()
                torch.cuda.synchronize()
                bench.clear()
                started = time.monotonic()
                ids = row['prompt_ids']
                req = api.prepare_synthetic_inputs_for_latency_test(1, len(ids), [ids])[0]
                req.sampling_params = copy.copy(req.sampling_params)
                req.sampling_params.temperature = 0
                req.sampling_params.max_new_tokens = row['max_tokens']
                req.sampling_params.custom_params = {'pagekv_context_length': row['context_length']}
                for start in range(0, len(ids), 4096):
                    if start:
                        req.prefix_indices = runner.req_to_token_pool.req_to_token[
                            req.kv.req_pool_idx, :start].to(torch.int64)
                    req.set_extend_range(start, min(start+4096, len(ids)))
                    tokens, logits, batch = bench.extend([req])
                first_logits_sha256 = hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest()
                backend.finish_indexes()
                layers = backend.states[req]['layers']
                assert len(layers) == 13, 'This harness expects Muse with thirteen NoPE layers'
                assert all('index' in e and 'index_future' not in e for e in layers.values())
                generated = []
                before = graph_steps
                stopped = False
                for step in range(row['max_tokens']):
                    token = int(tokens.item())
                    if token in stops:
                        stopped = True
                        break
                    generated.append(token)
                    if step+1 < row['max_tokens']:
                        tokens, _ = bench.decode(tokens, batch)
                record = dict(id=row['id'], task=row['source']['task'], answer=row['source']['answer'],
                              predicted_answer=tokenizer.decode(generated), output_ids=generated,
                              stopped_on_eos=stopped, max_tokens=row['max_tokens'],
                              first_logits_sha256=first_logits_sha256,
                              graph_steps=graph_steps-before, elapsed_s=time.monotonic()-started)
                with result_file.open('a') as f:
                    f.write(json.dumps(record, ensure_ascii=False)+'\n')
                    f.flush()
                    os.fsync(f.fileno())
                results.append(record)
                summarize()
                print(json.dumps(dict(count=len(results), id=row['id'], task=record['task'],
                                      tokens=len(generated), elapsed_s=record['elapsed_s'])), flush=True)
                del batch, req, layers, logits
    finally:
        backend.finish_indexes()
        if hasattr(backend, '_index_executor'):
            backend._index_executor.shutdown(wait=True)
        summarize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--scoring', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'third_party/pagekv_reference/kvpage/scoring.py',
                        help='Scorer path; defaults to the bundled reference scorer')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=512)
    parser.add_argument('--kmeans-backend', choices=['triton', 'flash_tf32', 'flash_tf32x3'], required=True)
    parser.add_argument('--limit', type=int)
    main(parser.parse_args())
