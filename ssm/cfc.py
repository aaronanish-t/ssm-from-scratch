"""A liquid neural network mixer: the closed-form continuous-time (CfC) cell.

Hasani et al., *Closed-form continuous-time neural networks* (Nature Machine
Intelligence, 2022), replace the ODE solver of a liquid time-constant network
with a closed-form solution. One step of the cell, with elapsed time ts:

    z     = lecun_tanh(W_in x_t + W_rec h_{t-1} + b)           shared backbone
    f, g  = tanh(head_1(z)), tanh(head_2(z))                    two candidate states
    gate  = sigmoid(time_a(z) * ts + time_b(z))                 time-dependent interpolation
    h_t   = f * (1 - gate) + gate * g

This matches the default mode of the authors' `ncps` package. Unlike Mamba-2,
the update is non-linear in h, so it cannot be computed with a parallel scan:
training loops over time. The input part of the backbone does not depend on h,
so it is computed for all positions at once and only W_rec h runs in the loop.

Characters are evenly spaced, so ts is always 1 here; the cell's ability to
handle irregular time steps is not exercised by this task.
"""

from __future__ import annotations

import torch
import torch.nn as nn

TS = 1.0   # elapsed time between consecutive characters


def lecun_tanh(x: torch.Tensor) -> torch.Tensor:
    return 1.7159 * torch.tanh(0.666 * x)


class CfCMixer(nn.Module):
    def __init__(self, d_model: int, hidden: int, backbone: int):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Linear(d_model, backbone)              # input half of the backbone, all positions at once
        self.rec = nn.Linear(hidden, backbone, bias=False)   # recurrent half, inside the time loop
        self.heads = nn.Linear(backbone, 4 * hidden)         # f, g, time_a, time_b
        self.out = nn.Linear(hidden, d_model, bias=False)

    def cell(self, u_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """u_t: input half of the backbone for this position (b, backbone); h: previous state (b, hidden)."""
        z = lecun_tanh(u_t + self.rec(h))
        f, g, time_a, time_b = self.heads(z).chunk(4, dim=-1)
        gate = torch.sigmoid(time_a * TS + time_b)
        return torch.tanh(f) * (1 - gate) + gate * torch.tanh(g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, T, _ = x.shape
        u = self.inp(x)
        h = x.new_zeros(b, self.hidden)
        states = []
        for t in range(T):
            h = self.cell(u[:, t], h)
            states.append(h)
        return self.out(torch.stack(states, dim=1))

    def step(self, x: torch.Tensor, cache):
        """x: (b, 1, D). cache: (h,), a fixed-size state, or None at the start."""
        h = cache[0] if cache is not None else x.new_zeros(x.size(0), self.hidden)
        h = self.cell(self.inp(x[:, 0]), h)
        return self.out(h)[:, None], (h,)
