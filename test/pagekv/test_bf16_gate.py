"""BF16 GEMM must preserve FP32 gating, token budgets and dynamic graph inputs."""
import pytest
import torch

from pagekv_port import kernels
from pagekv_port.reference import PageIndex

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('pages', [512, 4096])
@pytest.mark.parametrize('group', [3, 16])
@pytest.mark.parametrize('case', ['near_ties', 'uneven', 'underflow'])
def test_bf16_gemm_fp32_gate_matches_rounded_score_reference_and_replay(pages, group, case):
    torch.manual_seed(902)
    h, d, budget = 2, 128, 512
    indexes = []
    for m in (pages - 17, pages):
        sizes = torch.full((h, m), 1 if case == 'uneven' else 64, device='cuda', dtype=torch.int32)
        sizes[:, ::5] = 0
        sizes[:, -1] = 513
        offsets = torch.nn.functional.pad(sizes.cumsum(-1).int(), (1, 0))
        n = int(sizes[0].sum())
        centers = torch.zeros(h, m, d, device='cuda')
        centers[:, :, 0] = torch.linspace(-1, 1, m, device='cuda')
        bonus = torch.zeros(h, m, device='cuda')
        if case == 'near_ties':
            centers.zero_()
            # BF16 rounding of gate logits/probabilities would turn these
            # distinguishable FP32 ranks into ties and choose the wrong keys.
            bonus[:] = 1 + torch.arange(m, device='cuda') * 1e-5
        if case == 'underflow':
            centers[:, :, 0] *= 8000
        slots = torch.stack([torch.randperm(n, device='cuda').int() + 4 for _ in range(h)])
        indexes.append(PageIndex(centers, torch.zeros_like(bonus), bonus, offsets, slots,
                                torch.zeros(h, n, device='cuda', dtype=torch.long), n + 4, 4))
    # Q may be a slice of a fused QKV projection, with gaps between requests.
    # BF16->BF16 is a no-op cast and must not assume it made Q contiguous.
    packed = torch.zeros(2, (h * group + h) * d, device='cuda', dtype=torch.bfloat16)
    q = packed[:, :h * group * d].view(2, h * group, d)
    q[:, :, 0] = 1
    plan = kernels.gate_plan(q, indexes, budget, dtype=torch.bfloat16)
    assert plan['centroids'].dtype == plan['scores'].dtype == torch.bfloat16
    assert (plan['probabilities'] is not None) == (pages == 4096)
    if plan['probabilities'] is not None:
        assert plan['probabilities'].dtype == torch.float32
    out = torch.empty(2, h, budget, device='cuda', dtype=torch.int32)

    def run():
        kernels.batched_select_keys(q, indexes, budget, output=out, **plan)

    def check():
        # Reference the declared mixed-precision contract, not full-FP32 keys:
        # round the GEMM result to BF16, then score/softmax/average in FP32.
        scores = torch.bmm(q.reshape(2 * h, group, d), plan['centroids'].transpose(1, 2)).float()
        for row, idx in enumerate(indexes):
            m = idx.centroids.shape[1]
            logits = scores[row * h:(row + 1) * h, :, :m] / d**.5 + idx.bonus[:, None]
            logits.masked_fill_(idx.sizes[:, None] == 0, -torch.inf)
            order = logits.softmax(-1).mean(1).argsort(dim=-1, descending=True, stable=True).cpu().tolist()
            offsets, slots = idx.offsets.cpu(), idx.slots.cpu()
            expected = torch.stack([torch.cat([slots[head, offsets[head, p]:offsets[head, p+1]]
                                               for p in order[head]])[:budget] for head in range(h)])
            torch.testing.assert_close(out[row].cpu(), expected, rtol=0, atol=0)
        assert (out.sort(-1).values.diff(dim=-1) > 0).all(), 'No duplicates may consume budget'

    run()
    check()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.neg_()
    graph.replay()
    check()
