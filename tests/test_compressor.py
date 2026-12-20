import pytest
import torch

from memtok.models.compressor import IdentityCompressor, MeanPoolCompressor, MemoryEncoder, PerceiverCompressor
from tests.fakes import tiny_cfg

D = 64


@pytest.mark.parametrize("M", [1, 4, 16, 64])
def test_perceiver_and_pool_shapes(M):
    x = torch.randn(2, 5, 64, D)
    assert PerceiverCompressor(D, M, width=32, depth=2, heads=4)(x).shape == (2, 5, M, D)
    assert MeanPoolCompressor(D, M)(x).shape == (2, 5, M, D)


def test_identity():
    x = torch.randn(2, 5, 64, D)
    assert IdentityCompressor(D, 64)(x).shape == (2, 5, 64, D)


def test_query_aware_runs():
    c = PerceiverCompressor(D, 4, width=32, depth=2, heads=4, query_aware=True)
    out = c(torch.randn(2, 5, 64, D), torch.randn(2, D))
    assert out.shape == (2, 5, 4, D)


def test_gain_init_matches_rms():
    x = torch.randn(2, 5, 64, D) * 7
    c = PerceiverCompressor(D, 4, width=32, depth=2, heads=4)
    c.init_gain_(x)
    out = c(x)
    assert abs(out.pow(2).mean().sqrt().item() - x.pow(2).mean().sqrt().item()) < 1e-2 * 7


def test_encoder_aux_and_timestep():
    cfg = tiny_cfg(**{"aux.weight": 0.1})
    enc = MemoryEncoder(cfg, D)
    mem, aux = enc(torch.randn(2, 6, 64, D))
    assert mem.shape == (2, 6, 4, D) and aux is not None and torch.isfinite(aux)
