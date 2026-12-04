import pytest
import torch

from ssm.model import LM, ModelConfig, cache_bytes


def model(pattern: str, **kw) -> LM:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=30, pattern=pattern, d_model=32, n_head=2, block_size=64,
                      d_inner=48, headdim=8, d_state=8, chunk=8, cfc_hidden=24, cfc_backbone=24, **kw)
    return LM(cfg).eval()


@pytest.mark.parametrize("pattern", ["AA", "MM", "MAM", "LL", "LAM"])
def test_shapes_and_loss(pattern):
    m = model(pattern)
    x = torch.randint(0, 30, (3, 20))
    logits, loss = m(x, x)
    assert logits.shape == (3, 20, 30) and loss.item() > 0


@pytest.mark.parametrize("pattern", ["AA", "MM", "MAM", "LL", "LAM"])
def test_causal(pattern):
    m = model(pattern)
    x = torch.randint(0, 30, (1, 24))
    y = x.clone()
    y[0, 15] = (y[0, 15] + 1) % 30
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :15], b[0, :15], atol=1e-5)
    assert not torch.allclose(a[0, 15:], b[0, 15:])


@pytest.mark.parametrize("pattern", ["AA", "MM", "MAM", "LL", "LAM"])
def test_step_by_step_generation_matches_the_full_forward(pattern):
    """The cached one-token path must give the same logits as running the whole sequence."""
    m = model(pattern).double()
    x = torch.randint(0, 30, (2, 21))
    full, _ = m(x)
    caches = [None] * len(m.layers)
    for t in range(x.size(1)):
        logits, caches = m.step(x[:, t], t, caches)
        assert torch.allclose(logits, full[:, t], atol=1e-8), f"position {t}"


def test_mamba_cache_is_constant_size_and_attention_cache_grows():
    sizes = {}
    for pattern in ("AA", "MM", "LL"):
        m = model(pattern)
        caches = [None] * len(m.layers)
        seen = []
        for t in range(40):
            _, caches = m.step(torch.zeros(1, dtype=torch.long), t, caches)
            seen.append(cache_bytes(caches))
        sizes[pattern] = seen
    assert sizes["MM"][0] == sizes["MM"][-1]
    assert sizes["LL"][0] == sizes["LL"][-1]
    assert sizes["AA"][-1] == 40 * sizes["AA"][0]


def test_mixers_have_similar_parameter_counts_at_default_size():
    a = LM(ModelConfig(vocab_size=149, pattern="AAAA")).num_params()
    for other in ("MMMM", "LLLL"):
        m = LM(ModelConfig(vocab_size=149, pattern=other)).num_params()
        assert abs(a - m) / a < 0.05, other


def test_bad_pattern_is_rejected():
    with pytest.raises(ValueError):
        LM(ModelConfig(vocab_size=10, pattern="AX"))
