"""Offline fixed-batch TTFT; serial chunked prefill, async readiness separate."""
import argparse, gc, json, os, statistics, time
from pathlib import Path
import torch


def percentile(values, p):
    values=sorted(values); x=(len(values)-1)*p/100
    lo=int(x);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


@torch.inference_mode()
def measure(bench, prompts, label):
    from sglang.benchmark.one_batch import prepare_synthetic_inputs_for_latency_test
    runner=bench.torch_runner; backend=runner.attn_backend
    bench.clear()
    width=len(prompts[0]); size=len(prompts)
    reqs=prepare_synthetic_inputs_for_latency_test(size,width,prompts)
    for req in reqs:
        req.sampling_params.custom_params={'pagekv_context_length':width-256}
        req.sampling_params.max_new_tokens=1
    torch.cuda.synchronize()
    started_unix=time.time();started=time.perf_counter()
    timings=[];first_tokens=[]
    for req in reqs:
        request_start=time.perf_counter()
        for start in range(0,width,4096):
            if start:
                req.prefix_indices=runner.req_to_token_pool.req_to_token[req.kv.req_pool_idx,:start].to(torch.int64)
            req.set_extend_range(start,min(start+4096,width))
            tokens,_,batch=bench.extend([req])
        token=tokens.detach().cpu().reshape(-1).tolist()
        visible=time.perf_counter();assert len(token)==1
        first_tokens.extend(token)
        timings.append(dict(request=len(timings),ttft_ms=(visible-started)*1000,
            service_to_first_token_ms=(visible-request_start)*1000))
    all_first_ms=timings[-1]['ttft_ms']
    if hasattr(backend,'finish_indexes'):backend.finish_indexes()
    torch.cuda.synchronize()
    ready_ms=(time.perf_counter()-started)*1000
    index_count=0
    if hasattr(backend,'states'):
        for req in reqs:
            layers=backend.states[req]['layers']
            assert len(layers)==13
            assert all('index' in e and 'index_future' not in e for e in layers.values())
            index_count+=len(layers)
    ttfts=[r['ttft_ms'] for r in timings]
    assert len(first_tokens)==size and ready_ms>=all_first_ms>0
    assert all(a<b for a,b in zip(ttfts,ttfts[1:]))
    row=dict(started_unix=started_unix,ended_unix=time.time(),all_first_tokens_ms=all_first_ms,
        index_ready_ms=ready_ms,residual_index_wait_ms=ready_ms-all_first_ms,
        first_request_ttft_ms=ttfts[0],ttft_p50_ms=percentile(ttfts,50),ttft_p95_ms=percentile(ttfts,95),ttft_p99_ms=percentile(ttfts,99),
        per_request=timings,first_tokens=first_tokens,index_count=index_count)
    print('SAMPLE_DONE',label,size,width,round(all_first_ms,3),round(ready_ms,3),flush=True)
    del reqs,req,batch,tokens
    gc.collect()
    return row


def main(args):
    from sglang.benchmark import one_batch as api
    os.environ['SGLANG_PAGEKV_CONFIG']=json.dumps(dict(budget=512,method='pagekv',page_size=64,kmeans_backend='flash_tf32',async_index_build=True,prefill_backend='fa4'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.preferred_blas_library('cublaslt')
    assert str(torch.backends.cuda.preferred_blas_library()) == '_BlasBackend.Cublaslt'
    cells=json.loads(args.cells.read_text())
    assert not (args.output_dir/'results.json').exists()
    server=api.ServerArgs(model_path=args.model,attention_backend=args.backend,page_size=1,
        disable_radix_cache=True,disable_overlap_schedule=True,disable_hybrid_swa_memory=True,
        skip_server_warmup=True,cuda_graph_backend_decode='full',cuda_graph_backend_prefill='disabled',
        cuda_graph_bs_decode=[1,4,8,16,32,64],max_running_requests=64,mem_fraction_static=.93,
        context_length=131600,chunked_prefill_size=4096,moe_runner_backend='triton',max_total_tokens=2121728)
    server.resolve_once();api._set_envs_and_config(server)
    api.publish(server,role='scheduler',ranks=api.SpawnRanks(world_rank=0))
    api.initialize_moe_config();api.initialize_fp8_gemm_config();api.initialize_fp4_gemm_config()
    bench,tokenizer=api.load_model(server,api.PortArgs.init_new(server),0,0)
    report=dict(model=args.model,backend=args.backend,budget=512,question=256,chunk=4096,repeats=3,
        gpu=torch.cuda.get_device_name(),blas=str(torch.backends.cuda.preferred_blas_library()),
        actual_page_size=bench.torch_runner.page_size,max_total_tokens=bench.torch_runner.max_total_num_tokens,
        actual_backend=type(bench.torch_runner.attn_backend).__name__,decode_forwards=0,
        kmeans_backend='flash_tf32',torch_float32_precision=torch.get_float32_matmul_precision(),
        torch_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        decode_graphs_configured=True,prefill_graphs=False,context_length=131600,
        cpu_affinity=sorted(os.sched_getaffinity(0)),cells=cells,rows=[])
    assert report['max_total_tokens']==2121728
    def save():
        tmp=args.output_dir/'results.tmp'
        tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(args.output_dir/'results.json')
    save()
    keys=['all_first_tokens_ms','index_ready_ms','residual_index_wait_ms','first_request_ttft_ms','ttft_p50_ms','ttft_p95_ms','ttft_p99_ms']
    for cell in cells:
        size,width=cell['batch'],cell['input_length']
        assert size*width<=report['max_total_tokens']
        rng=torch.Generator().manual_seed(38)
        prompts=torch.randint(2,tokenizer.vocab_size,(size,width),generator=rng).tolist()
        print('CELL_START',size,width,flush=True)
        warmup=measure(bench,prompts,'warmup')
        samples=[measure(bench,prompts,f'measured-{i}') for i in range(3)]
        row=dict(**cell,status='ok',warmup=warmup,samples=samples)
        for key in keys:
            values=[s[key] for s in samples]
            row[key]=statistics.median(values);row[key+'_min']=min(values);row[key+'_max']=max(values)
        report['rows'].append(row);save()
        print('CELL_DONE',size,width,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True)
    p.add_argument('--backend',choices=['fa4','pagekv'],required=True)
    p.add_argument('--cells',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    main(p.parse_args())
