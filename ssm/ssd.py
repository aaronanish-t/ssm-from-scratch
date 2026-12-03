"""The Mamba-2 state space layer (SSD), written two ways.

The layer is a linear recurrence over time, separately for every head h:

    state_t = exp(dt_t * A_h) * state_{t-1}  +  dt_t * x_t B_t^T      (state: P x N)
    y_t     = state_t C_t

x_t has P channels per head, B_t and C_t have N (the state size), dt_t > 0 is an
input-dependent step size and A_h < 0, so exp(dt_t * A_h) is a decay in (0, 1).
Because dt, B and C depend on the input, the model chooses what to remember:
this is the "selective" part of a selective SSM.

`ssd_recurrent` runs that loop one step at a time: simple, obviously correct,
and what generation uses (constant memory per token). `ssd_chunked` computes
the same thing for a whole sequence with matrix products, which is how the
model trains fast. It follows the state space duality (SSD) algorithm of
Dao & Gu, "Transformers are SSMs" (2024): split the sequence into chunks,
treat each chunk as masked attention with a decay mask, and pass a small state
between chunks. Tests check that both give the same output.
"""

from __future__ import annotations

import torch


def segsum(x: torch.Tensor) -> torch.Tensor:
    """out[..., i, j] = x[..., j+1] + ... + x[..., i] for j <= i, and -inf above the diagonal.

    exp(out) is the decay applied between step j and step i. Building it from a
    masked cumulative sum (instead of differences of one long cumsum) avoids
    subtracting two large numbers, so it stays accurate for long chunks.
    """
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                       # [..., i, j] = x[i]
    below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~below, 0.0)                                # keep x[i] for i > j
    out = torch.cumsum(x, dim=-2)                                 # sum over j < k <= i
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return out.masked_fill(~keep, float("-inf"))


def ssd_recurrent(x, dt, A, B, C, state=None):
    """Reference loop. Shapes: x (b, T, H, P), dt (b, T, H), A (H,), B and C (b, T, N).

    Returns y (b, T, H, P) and the final state (b, H, P, N).
    """
    b, T, H, P = x.shape
    N = B.size(-1)
    if state is None:
        state = x.new_zeros(b, H, P, N)
    ys = []
    for t in range(T):
        decay = torch.exp(dt[:, t] * A)                                       # (b, H)
        inp = torch.einsum("bhp,bn->bhpn", x[:, t] * dt[:, t, :, None], B[:, t])
        state = decay[..., None, None] * state + inp
        ys.append(torch.einsum("bhpn,bn->bhp", state, C[:, t]))
    return torch.stack(ys, dim=1), state


def ssd_chunked(x, dt, A, B, C, chunk: int = 32, state=None):
    """Same result as `ssd_recurrent`, computed chunk by chunk with matrix products.

    Within a chunk, output = (C B^T masked by the decay matrix) @ x, which is
    attention with a causal decay mask. Across chunks only the (H, P, N) state
    is carried, so cost is linear in sequence length.
    """
    b, T, H, P = x.shape
    N = B.size(-1)
    pad = (-T) % chunk
    if pad:  # zero inputs with zero step size leave the state unchanged
        x, dt = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad)), torch.nn.functional.pad(dt, (0, 0, 0, pad))
        B, C = torch.nn.functional.pad(B, (0, 0, 0, pad)), torch.nn.functional.pad(C, (0, 0, 0, pad))
    n = x.size(1) // chunk
    x = (x * dt[..., None]).view(b, n, chunk, H, P)          # discretised input
    a = (dt * A).view(b, n, chunk, H).permute(0, 3, 1, 2)     # log decays: (b, H, n, L)
    B = B.view(b, n, chunk, N)
    C = C.view(b, n, chunk, N)
    a_cum = torch.cumsum(a, dim=-1)                           # (b, H, n, L)

    xh = x.permute(0, 3, 1, 2, 4)                            # (b, H, n, L, P)

    # 1. inside each chunk: masked "attention" scores C_l . B_s times the decay exp(segsum)
    scores = (C @ B.transpose(-1, -2))[:, None] * torch.exp(segsum(a))       # (b, H, n, L, L)
    y_diag = (scores @ xh).permute(0, 2, 3, 1, 4)                            # (b, n, L, H, P)

    # 2. the state each chunk leaves behind, as if it started from zero
    decay_to_end = torch.exp(a_cum[..., -1:] - a_cum)                       # (b, H, n, L)
    chunk_states = ((xh * decay_to_end[..., None]).transpose(-1, -2) @ B[:, None]).transpose(1, 2)  # (b, n, H, P, N)

    # 3. pass states from chunk to chunk (a short recurrence over n chunks)
    if state is None:
        state = x.new_zeros(b, H, P, N)
    chunk_states = torch.cat([state[:, None], chunk_states], dim=1)          # (b, n+1, H, P, N)
    decay_chunks = torch.exp(segsum(torch.nn.functional.pad(a_cum[..., -1], (1, 0))))  # (b, H, n+1, n+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunks, chunk_states)
    entering, final = states[:, :-1], states[:, -1]

    # 4. what the state entering each chunk contributes to that chunk's outputs
    y_off = (C[:, None] @ entering.permute(0, 2, 1, 4, 3)) * torch.exp(a_cum)[..., None]   # (b, H, n, L, P)
    y_off = y_off.permute(0, 2, 3, 1, 4)

    y = (y_diag + y_off).reshape(b, n * chunk, H, P)
    return y[:, :T], final
