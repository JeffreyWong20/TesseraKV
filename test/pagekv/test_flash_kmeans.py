"""Protect Qmix semantics while experimenting with reduced dot precision."""
import pytest
import torch

from pagekv_port.flash_kmeans import flash_assign
from pagekv_port.reference import PagingConfig, build_index, lloyd, select_keys

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('precision', ['tf32', 'tf32x3'])
@pytest.mark.parametrize('spherical', [False, True])
@pytest.mark.parametrize('dim', [37, 128])
def test_assignment_preserves_scores_ties_and_masked_tiles(precision, spherical, dim):
    # Integer inputs make the dot exact even in TF32. This isolates indexing,
    # bias and tie policy from intentional precision differences on real inputs.
    torch.manual_seed(52)
    x = torch.randint(-3, 4, (2, 131, dim*2), device='cuda').float()[..., ::2]
    c = torch.randint(-3, 4, (2, 137, dim*2), device='cuda').float()[..., ::2]
    x[:, 0] = 0
    c[:, 0] = 0
    c[:, 64] = 0  # Tie across tiles must choose the first center.
    scores = x @ c.transpose(1, 2)
    if not spherical:
        scores -= 0.5*c.square().sum(-1)[:, None]
    expected = scores.max(-1)
    labels, best = flash_assign(x, c, precision=precision, spherical=spherical)
    torch.testing.assert_close(labels, expected.indices, atol=0, rtol=0)
    torch.testing.assert_close(best, expected.values, atol=0, rtol=0)
    assert (labels[:, 0] == 0).all()


@pytest.mark.parametrize('backend', ['flash_tf32', 'flash_tf32x3'])
def test_lloyd_keeps_repair_iteration_count_and_final_assignment(backend, monkeypatch):
    import pagekv_port.flash_kmeans as flash
    # Fewer unique points than clusters guarantees empty-cluster repair.
    x = torch.zeros(2, 129, 32, device='cuda')
    x[:, :4, :4] = torch.eye(4, device='cuda') * 16
    expected = lloyd(x, 17, iterations=3)
    calls = []
    original = flash.flash_assign
    def observe(features, centers, **kwargs):
        calls.append(centers.clone())
        return original(features, centers, **kwargs)
    monkeypatch.setattr(flash, 'flash_assign', observe)
    actual = lloyd(x, 17, iterations=3, backend=backend)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(calls) == 4, 'Three updates must be followed by a fresh assignment'
    assert not torch.equal(calls[0], calls[1]), 'Fixture must exercise centroid updates'


@pytest.mark.parametrize('backend', ['flash_tf32', 'flash_tf32x3'])
def test_flash_index_retains_every_non_sink_physical_key(backend):
    # Index changes may affect quality, but must never lose or duplicate keys.
    torch.manual_seed(15)
    keys = torch.randn(1027, 2, 128, device='cuda', dtype=torch.bfloat16)
    physical = torch.randperm(2048, device='cuda')[:len(keys)].int()
    cov = torch.eye(128, device='cuda').expand(2, -1, -1).contiguous()
    index = build_index(keys, cov, PagingConfig(kmeans_backend=backend), physical)
    expected = physical[4:].sort().values
    torch.testing.assert_close(index.slots.sort(-1).values, expected.expand(2, -1))
    assert (index.offsets[:, -1] == len(keys)-4).all()
    assert torch.isfinite(index.centroids).all() and torch.isfinite(index.bonus).all()
    query = torch.randn(32, 128, device='cuda')
    selected = select_keys(query, index, len(keys))
    torch.testing.assert_close(selected.sort(-1).values, expected.expand(2, -1))


def test_invalid_backend_cannot_silently_fall_back():
    with pytest.raises(ValueError, match='Unknown kmeans backend'):
        lloyd(torch.ones(1, 8, 4), 2, backend='flash_typo')
