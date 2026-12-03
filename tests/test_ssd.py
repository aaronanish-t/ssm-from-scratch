import math

import pytest
import torch

from ssm.ssd import segsum, ssd_chunked, ssd_recurrent


def random_inputs(b=2, T=37, H=3, P=4, N=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, T, H, P, generator=g, dtype=torch.float64)
    dt = torch.nn.functional.softplus(torch.randn(b, T, H, generator=g, dtype=torch.float64))
    A = -torch.rand(H, generator=g, dtype=torch.float64) * 4 - 0.1
    B = torch.randn(b, T, N, generator=g, dtype=torch.float64)
    C = torch.randn(b, T, N, generator=g, dtype=torch.float64)
    return x, dt, A, B, C


def test_segsum_matches_its_definition():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    s = segsum(x)
    for i in range(4):
        for j in range(4):
            want = sum(x[k].item() for k in range(j + 1, i + 1)) if j <= i else -math.inf
            assert s[i, j].item() == pytest.approx(want)


@pytest.mark.parametrize("chunk", [1, 4, 8, 37, 64])
def test_chunked_equals_recurrent(chunk):
    x, dt, A, B, C = random_inputs()
    y_ref, s_ref = ssd_recurrent(x, dt, A, B, C)
    y, s = ssd_chunked(x, dt, A, B, C, chunk=chunk)
    assert torch.allclose(y, y_ref, atol=1e-9)
    assert torch.allclose(s, s_ref, atol=1e-9)


def test_chunked_continues_from_a_given_state():
    """Running two halves with the state handed over equals one run: what generation relies on."""
    x, dt, A, B, C = random_inputs(T=40)
    y_full, s_full = ssd_chunked(x, dt, A, B, C, chunk=8)
    y1, s1 = ssd_chunked(x[:, :24], dt[:, :24], A, B[:, :24], C[:, :24], chunk=8)
    y2, s2 = ssd_recurrent(x[:, 24:], dt[:, 24:], A, B[:, 24:], C[:, 24:], state=s1)
    assert torch.allclose(torch.cat([y1, y2], 1), y_full, atol=1e-9)
    assert torch.allclose(s2, s_full, atol=1e-9)


def test_output_is_causal():
    x, dt, A, B, C = random_inputs(T=20)
    y, _ = ssd_chunked(x, dt, A, B, C, chunk=8)
    x2 = x.clone()
    x2[:, 12] += 5.0
    y2, _ = ssd_chunked(x2, dt, A, B, C, chunk=8)
    assert torch.allclose(y[:, :12], y2[:, :12])
    assert not torch.allclose(y[:, 12:], y2[:, 12:])


def test_strong_decay_forgets_old_inputs():
    x, dt, A, B, C = random_inputs(T=30)
    A = torch.full_like(A, -50.0)  # exp(dt * A) ~ 0: the state is almost reset every step
    y, _ = ssd_chunked(x, dt, A, B, C, chunk=8)
    x2 = x.clone()
    x2[:, 0] += 100.0
    y2, _ = ssd_chunked(x2, dt, A, B, C, chunk=8)
    assert torch.allclose(y[:, 5:], y2[:, 5:], atol=1e-6)
