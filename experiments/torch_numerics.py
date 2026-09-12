from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def neumann_laplacian(nx: int, dx: float, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    matrix = torch.zeros((nx, nx), device=device, dtype=dtype)
    indices = torch.arange(nx, device=device)
    matrix[indices, indices] = -2.0
    matrix[indices[:-1], indices[1:]] = 1.0
    matrix[indices[1:], indices[:-1]] = 1.0
    matrix[0, 1] = 2.0
    matrix[-1, -2] = 2.0
    return matrix / dx**2


def trapezoid_weights(nx: int, dx: float, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    weights = torch.full((nx,), dx, device=device, dtype=dtype)
    weights[[0, -1]] *= 0.5
    return weights


class TransmissionNet(nn.Module):
    def __init__(self, final_time: float, width: int = 32, depth: int = 3, beta_max: float = 0.8):
        super().__init__()
        self.final_time = final_time
        self.beta_max = beta_max
        layers: list[nn.Module] = []
        input_width = 12
        for _ in range(depth):
            layers.extend((nn.Linear(input_width, width), nn.Tanh()))
            input_width = width
        layers.append(nn.Linear(input_width, 1))
        self.network = nn.Sequential(*layers)
        nn.init.zeros_(self.network[-1].weight)
        initial_logit = math.log(0.45 / (beta_max - 0.45))
        nn.init.constant_(self.network[-1].bias, initial_logit)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_scaled = 2.0 * t / self.final_time - 1.0
        x_scaled = 2.0 * x - 1.0
        t_scaled, x_scaled = torch.broadcast_tensors(t_scaled, x_scaled)
        inputs = torch.stack(
            (
                t_scaled,
                x_scaled,
                torch.sin(torch.pi * x),
                torch.cos(torch.pi * x),
                torch.sin(2.0 * torch.pi * x),
                torch.cos(2.0 * torch.pi * x),
                torch.sin(4.0 * torch.pi * x),
                torch.cos(4.0 * torch.pi * x),
                torch.sin(2.0 * torch.pi * t / 7.0),
                torch.cos(2.0 * torch.pi * t / 7.0),
                torch.sin(2.0 * torch.pi * t / 11.0),
                torch.cos(2.0 * torch.pi * t / 11.0),
            ),
            dim=-1,
        )
        return self.beta_max * torch.sigmoid(self.network(inputs).squeeze(-1))


def differentiable_sis(
    beta: torch.Tensor,
    t: torch.Tensor,
    x: torch.Tensor,
    s0: torch.Tensor,
    i0: torch.Tensor,
    d_s: float = 0.012,
    d_i: float = 0.018,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-order IMEX solve with diffusion implicit and reactions explicit."""

    nt, nx = beta.shape
    dt = float(t[1] - t[0])
    dx = float(x[1] - x[0])
    laplacian = neumann_laplacian(nx, dx, x.device, x.dtype)
    identity = torch.eye(nx, device=x.device, dtype=x.dtype)
    inverse_s = torch.linalg.inv(identity - dt * d_s * laplacian)
    inverse_i = torch.linalg.inv(identity - dt * d_i * laplacian)

    s = s0
    i = i0
    c = torch.zeros_like(s0)
    susceptible = [s]
    infected = [i]
    cumulative = [c]

    for index in range(nt - 1):
        time = t[index]
        recruitment = 0.045 + 0.005 * torch.cos(2.0 * torch.pi * x) * torch.sin(
            2.0 * torch.pi * time / 11.0
        )
        incidence = beta[index] * s * i / torch.clamp(s + i, min=1e-7)
        s_rhs = s + dt * (recruitment - incidence + 0.31 * i - 0.09 * s)
        i_rhs = i + dt * (incidence - 0.40 * i)
        s = inverse_s @ s_rhs
        i = inverse_i @ i_rhs
        c = c + dt * incidence
        susceptible.append(s)
        infected.append(i)
        cumulative.append(c)

    return torch.stack(susceptible), torch.stack(infected), torch.stack(cumulative)


def relative_l2(truth: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(estimate - truth) / torch.linalg.vector_norm(truth)
