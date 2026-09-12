from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from experiments.run_inverse_reconstruction import beta_from_coefficients, parameters
from experiments.sir_numerics import make_neumann_grid, solve_principal_bundle
from experiments.torch_numerics import neumann_laplacian, trapezoid_weights


class BundleProfileNet(nn.Module):
    def __init__(self, final_time: float, width: int = 48):
        super().__init__()
        self.final_time = final_time
        self.network = nn.Sequential(
            nn.Linear(10, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1),
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ts = 2.0 * t / self.final_time - 1.0
        xs = 2.0 * x - 1.0
        features = torch.stack(
            (
                ts,
                xs,
                torch.sin(torch.pi * x),
                torch.cos(torch.pi * x),
                torch.sin(2.0 * torch.pi * x),
                torch.cos(2.0 * torch.pi * x),
                torch.sin(2.0 * torch.pi * t / 7.0),
                torch.cos(2.0 * torch.pi * t / 7.0),
                torch.sin(2.0 * torch.pi * t / 11.0),
                torch.cos(2.0 * torch.pi * t / 11.0),
            ),
            dim=-1,
        )
        return self.network(features).squeeze(-1)


class GrowthRateNet(nn.Module):
    def __init__(self, final_time: float, width: int = 32):
        super().__init__()
        self.final_time = final_time
        self.network = nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        features = torch.stack(
            (
                2.0 * t / self.final_time - 1.0,
                torch.sin(2.0 * torch.pi * t / 7.0),
                torch.cos(2.0 * torch.pi * t / 7.0),
                torch.sin(2.0 * torch.pi * t / 11.0),
                torch.cos(2.0 * torch.pi * t / 11.0),
            ),
            dim=-1,
        )
        return self.network(features).squeeze(-1)


def temporal_derivative(values: torch.Tensor, dt: float) -> torch.Tensor:
    derivative = torch.empty_like(values)
    derivative[1:-1] = (values[2:] - values[:-2]) / (2.0 * dt)
    derivative[0] = (values[1] - values[0]) / dt
    derivative[-1] = (values[-1] - values[-2]) / dt
    return derivative


def run(output_dir: Path, epochs: int = 3500, device_name: str = "cuda") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260613)
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    nx, nt, final_time = 61, 161, 16.0
    grid = make_neumann_grid(nx)
    t_np = np.linspace(0.0, final_time, nt)
    coefficients = np.array([0.48, 0.08, -0.04, 0.06, 0.03, 0.035])
    params = parameters(coefficients)
    reference = solve_principal_bundle(grid, params, t_np, burn_in=45.0)
    beta_np = np.array([beta_from_coefficients(coefficients)(time_value, grid.x) for time_value in t_np])
    a_np = beta_np - 0.40

    t = torch.tensor(t_np, device=device, dtype=dtype)
    x = torch.tensor(grid.x, device=device, dtype=dtype)
    a = torch.tensor(a_np, device=device, dtype=dtype)
    phi_anchor = torch.tensor(reference.phi[0], device=device, dtype=dtype)
    dt, dx = float(t[1] - t[0]), float(x[1] - x[0])
    weights = trapezoid_weights(nx, dx, device, dtype)
    laplacian = neumann_laplacian(nx, dx, device, dtype)
    tt, xx = torch.meshgrid(t, x, indexing="ij")

    profile_net = BundleProfileNet(final_time).to(device)
    growth_net = GrowthRateNet(final_time).to(device)
    optimizer = torch.optim.Adam(
        list(profile_net.parameters()) + list(growth_net.parameters()), lr=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=8e-5)
    history = []
    start = time.perf_counter()

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        q = profile_net(tt, xx)
        unnormalized = torch.exp(q - q.max(dim=1, keepdim=True).values)
        phi = unnormalized / torch.sum(unnormalized * weights, dim=1, keepdim=True)
        h = growth_net(t)
        phi_t = temporal_derivative(phi, dt)
        phi_xx = phi @ laplacian.T
        residual = phi_t - 0.018 * phi_xx - a * phi + h[:, None] * phi
        pde_loss = torch.mean(residual**2)
        anchor_loss = torch.mean((phi[0] - phi_anchor) ** 2)
        boundary_loss = torch.mean(((phi[:, 1] - phi[:, 0]) / dx) ** 2) + torch.mean(
            ((phi[:, -1] - phi[:, -2]) / dx) ** 2
        )
        consistency_loss = torch.mean((h - torch.sum(a * phi * weights, dim=1)) ** 2)
        loss = pde_loss + 20.0 * anchor_loss + 0.01 * boundary_loss + consistency_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(profile_net.parameters()) + list(growth_net.parameters()), 10.0
        )
        optimizer.step()
        scheduler.step()
        if epoch % 50 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                phi_reference = torch.tensor(reference.phi, device=device, dtype=dtype)
                h_reference = torch.tensor(reference.growth_rate, device=device, dtype=dtype)
                history.append(
                    {
                        "epoch": epoch,
                        "loss": float(loss),
                        "pde_loss": float(pde_loss),
                        "phi_relative_l2": float(
                            torch.linalg.vector_norm(phi - phi_reference)
                            / torch.linalg.vector_norm(phi_reference)
                        ),
                        "h_relative_l2": float(
                            torch.linalg.vector_norm(h - h_reference)
                            / torch.linalg.vector_norm(h_reference)
                        ),
                    }
                )

    training_seconds = time.perf_counter() - start
    with torch.no_grad():
        q = profile_net(tt, xx)
        unnormalized = torch.exp(q - q.max(dim=1, keepdim=True).values)
        phi = unnormalized / torch.sum(unnormalized * weights, dim=1, keepdim=True)
        h = growth_net(t)
        phi_np = phi.cpu().numpy()
        h_np = h.cpu().numpy()

    phi_error = float(np.linalg.norm(phi_np - reference.phi) / np.linalg.norm(reference.phi))
    h_error = float(np.linalg.norm(h_np - reference.growth_rate) / np.linalg.norm(reference.growth_rate))
    learned_index = float(np.trapezoid(h_np, t_np) / final_time)
    threshold_error = abs(learned_index - reference.finite_time_index)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), constrained_layout=True)
    limits = (min(reference.phi.min(), phi_np.min()), max(reference.phi.max(), phi_np.max()))
    for axis, values, title in (
        (axes[0, 0], reference.phi, "Classical normalized evolution"),
        (axes[0, 1], phi_np, "Physics-informed neural bundle"),
    ):
        image = axis.pcolormesh(grid.x, t_np, values, shading="auto", cmap="viridis", vmin=limits[0], vmax=limits[1])
        axis.set(title=title, xlabel="space", ylabel="time")
        fig.colorbar(image, ax=axis)
    axes[1, 0].plot(t_np, reference.growth_rate, linewidth=2, label="classical")
    axes[1, 0].plot(t_np, h_np, "--", linewidth=1.7, label="PINN")
    axes[1, 0].set(title=rf"Growth rate comparison, $|\widehat\lambda_T-\lambda_T|={threshold_error:.2e}$", xlabel="time", ylabel=r"$H(t)$")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.25)
    axes[1, 1].semilogy([item["epoch"] for item in history], [item["pde_loss"] for item in history], label="PDE residual")
    axes[1, 1].semilogy([item["epoch"] for item in history], [item["phi_relative_l2"] for item in history], label=r"$\varphi$ relative error")
    axes[1, 1].semilogy([item["epoch"] for item in history], [item["h_relative_l2"] for item in history], label=r"$H$ relative error")
    axes[1, 1].set(title="PINN training and reference errors", xlabel="epoch")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.25)
    fig.savefig(output_dir / "bundle_pinn_comparison.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "bundle_pinn_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    torch.save(
        {"profile": profile_net.state_dict(), "growth": growth_net.state_dict()},
        output_dir / "bundle_pinn.pt",
    )
    np.savez_compressed(
        output_dir / "bundle_pinn.npz",
        t=t_np,
        x=grid.x,
        reference_phi=reference.phi,
        pinn_phi=phi_np,
        reference_h=reference.growth_rate,
        pinn_h=h_np,
    )
    summary = {
        "device": str(device),
        "epochs": epochs,
        "training_seconds": training_seconds,
        "phi_relative_l2": phi_error,
        "h_relative_l2": h_error,
        "reference_threshold": reference.finite_time_index,
        "pinn_threshold": learned_index,
        "threshold_absolute_error": threshold_error,
        "normalization_max_error": float(np.max(np.abs(phi_np @ grid.quadrature_weights - 1.0))),
        "history": history,
    }
    with (output_dir / "bundle_pinn_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare a bundle PINN with normalized evolution.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/bundle_pinn"))
    parser.add_argument("--epochs", type=int, default=3500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.output_dir, args.epochs, args.device)
