"""FA4 packing must preserve causal windows, request isolation and canonical KV."""
from types import SimpleNamespace
import pytest
import torch
from test_adapter import adapter, Pool

@pytest.fixture(scope='module')
def fa4_kernel():
    # Import before the adapter fixture temporarily isolates serving modules.
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    return flash_attn_varlen_func

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('prefixes', [(0, 0), (37, 61)])
@pytest.mark.parametrize('window', [-1, 0, 15])
@pytest.mark.parametrize('scale', [32**-.5, 3.87/32])
@pytest.mark.parametrize('save', [False, True])
def test_fa4_chunk_attention_matches_causal_reference(fa4_kernel, adapter, prefixes, window, scale, save):
    torch.manual_seed(128)
    b=adapter.__new__(adapter)
    b._fa4=fa4_kernel
    b._fa4_metadata={}
    b.token_to_kv_pool=Pool(320, 'cuda')
    # Different logical requests, shuffled physical addresses and request order.
    b.req_to_token=torch.randperm(320, device='cuda').reshape(2,160).int()
    order=[1,0]
    lengths=[17,29]
    ends=[p+n for p,n in zip(prefixes,lengths)]
    keys=[torch.randn(e,2,32,device='cuda',dtype=torch.bfloat16) for e in ends]
    values=[torch.randn_like(k) for k in keys]
    queries=[torch.randn(n,4,32,device='cuda',dtype=torch.bfloat16) for n in lengths]
    slots=[]
    for row,request in enumerate(order):
        ids=b.req_to_token[request,:ends[row]]
        b.token_to_kv_pool.k[ids]=keys[row]
        b.token_to_kv_pool.v[ids]=values[row]
        slots.append(ids[prefixes[row]:])
    new_slots=torch.cat(slots)
    if save:
        b.token_to_kv_pool.k[new_slots]=float('nan')
        b.token_to_kv_pool.v[new_slots]=float('nan')
    batch=SimpleNamespace(extend_prefix_lens_cpu=list(prefixes),extend_seq_lens_cpu=lengths,
        req_pool_indices=torch.tensor(order,device='cuda',dtype=torch.int32),out_cache_loc=new_slots)
    layer=SimpleNamespace(layer_id=0,tp_q_head_num=4,qk_head_dim=32,sliding_window_size=window,scaling=scale)
    q=torch.cat(queries).flatten(1)
    old_q=q.clone()
    actual=b._forward_extend_fa4(q,torch.cat([k[p:] for k,p in zip(keys,prefixes)]),
        torch.cat([v[p:] for v,p in zip(values,prefixes)]),layer,batch,save)
    expected=[]
    for p,n,k,v,query in zip(prefixes,lengths,keys,values,queries):
        positions=p+torch.arange(n,device='cuda')[:,None]
        key_positions=torch.arange(len(k),device='cuda')[None,:]
        mask=key_positions<=positions
        if window>=0: mask &= key_positions>=positions-window
        expected.append(torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0,1).float(),k.repeat_interleave(2,1).transpose(0,1).float(),
            v.repeat_interleave(2,1).transpose(0,1).float(),attn_mask=mask,scale=scale).transpose(0,1))
    torch.testing.assert_close(actual,torch.cat(expected).bfloat16().flatten(1),atol=.008,rtol=.02)
    torch.testing.assert_close(q,old_q,atol=0,rtol=0)
    for row,request in enumerate(order):
        ids=b.req_to_token[request,:ends[row]]
        torch.testing.assert_close(b.token_to_kv_pool.k[ids],keys[row],atol=0,rtol=0)
        torch.testing.assert_close(b.token_to_kv_pool.v[ids],values[row],atol=0,rtol=0)
    expected_keys=sum(p+n if window<0 else min(p,window)+n for p,n in zip(prefixes,lengths))
    assert len(b._fa4_metadata[window][0])==expected_keys
