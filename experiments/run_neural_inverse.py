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

from experiments.run_inverse_reconstruction import beta_from_coefficients, parameters
from experiments.sir_numerics import make_neumann_grid, solve_principal_bundle, solve_sis
from experiments.torch_numerics import TransmissionNet, differentiable_sis


def run(output_dir: Path, epochs: int = 1800, device_name: str = "cuda") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260612)
    rng = np.random.default_rng(20260612)
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    nx, nt, final_time = 41, 161, 16.0
    grid = make_neumann_grid(nx)
    t_np = np.linspace(0.0, final_time, nt)
    truth = np.array([0.48, 0.08, -0.04, 0.06, 0.03, 0.035])
    s0_np = 0.48 + 0.03 * np.cos(2.0 * np.pi * grid.x)
    i0_np = 0.025 * np.exp(-80.0 * (grid.x - 0.35) ** 2) + 0.002
    true_solution = solve_sis(grid, parameters(truth), t_np, s0_np, i0_np)
    true_bundle = solve_principal_bundle(grid, parameters(truth), t_np, burn_in=45.0)
    true_beta_np = np.array([beta_from_coefficients(truth)(time, grid.x) for time in t_np])

    t = torch.tensor(t_np, device=device, dtype=dtype)
    x = torch.tensor(grid.x, device=device, dtype=dtype)
    s0 = torch.tensor(s0_np, device=device, dtype=dtype)
    i0 = torch.tensor(i0_np, device=device, dtype=dtype)
    true_beta = torch.tensor(true_beta_np, device=device, dtype=dtype)

    time_indices = torch.arange(0, nt, 8, device=device)
    space_indices = torch.arange(0, nx, 4, device=device)
    clean = true_solution.cumulative[np.ix_(time_indices.cpu(), space_indices.cpu())]
    observed_np = clean + 0.03 * np.max(clean) * rng.normal(size=clean.shape)
    observed = torch.tensor(observed_np, device=device, dtype=dtype)
    observation_scale = float(np.max(clean))

    model = TransmissionNet(final_time=final_time, width=40, depth=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-4)
    history = []
    start = time.perf_counter()

    tt, xx = torch.meshgrid(t, x, indexing="ij")
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        beta = model(tt, xx)
        _, _, cumulative = differentiable_sis(beta, t, x, s0, i0)
        prediction = cumulative[time_indices[:, None], space_indices[None, :]]
        data_loss = torch.mean(((prediction - observed) / observation_scale) ** 2)
        smooth_t = torch.mean((beta[1:] - beta[:-1]) ** 2) / float(t[1] - t[0]) ** 2
        smooth_x = torch.mean((beta[:, 1:] - beta[:, :-1]) ** 2) / float(x[1] - x[0]) ** 2
        loss = data_loss + 2e-5 * (smooth_t + smooth_x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        if epoch % 20 == 0 or epoch == epochs - 1:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach()),
                    "data_loss": float(data_loss.detach()),
                    "beta_relative_l2": float(
                        torch.linalg.vector_norm(beta.detach() - true_beta)
                        / torch.linalg.vector_norm(true_beta)
                    ),
                }
            )

    training_seconds = time.perf_counter() - start
    with torch.no_grad():
        learned_beta = model(tt, xx).cpu().numpy()
        _, _, learned_cumulative_t = differentiable_sis(model(tt, xx), t, x, s0, i0)
        learned_cumulative = learned_cumulative_t.cpu().numpy()

    learned_parameters = parameters(truth)
    learned_parameters = type(learned_parameters)(
        d_s=learned_parameters.d_s,
        d_i=learned_parameters.d_i,
        recruitment=learned_parameters.recruitment,
        beta=lambda time_value, x_value: np.interp(
            x_value,
            grid.x,
            learned_beta[int(np.clip(round(time_value / final_time * (nt - 1)), 0, nt - 1))],
        ),
        gamma=learned_parameters.gamma,
        alpha=learned_parameters.alpha,
    )
    learned_bundle = solve_principal_bundle(
        grid, learned_parameters, t_np, burn_in=0.0, initial_phi=true_bundle.phi[0]
    )

    beta_error = float(np.linalg.norm(learned_beta - true_beta_np) / np.linalg.norm(true_beta_np))
    cumulative_error = float(
        np.linalg.norm(learned_cumulative - true_solution.cumulative)
        / np.linalg.norm(true_solution.cumulative)
    )
    threshold_error = abs(learned_bundle.finite_time_index - true_bundle.finite_time_index)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)
    limits = (min(true_beta_np.min(), learned_beta.min()), max(true_beta_np.max(), learned_beta.max()))
    for axis, values, title in (
        (axes[0, 0], true_beta_np, r"True $\beta^*(t,x)$"),
        (axes[0, 1], learned_beta, r"Neural UDE reconstruction $\beta_\theta(t,x)$"),
    ):
        image = axis.pcolormesh(grid.x, t_np, values, shading="auto", cmap="viridis", vmin=limits[0], vmax=limits[1])
        axis.set(title=title, xlabel="space", ylabel="time")
        fig.colorbar(image, ax=axis)
    bound = np.max(np.abs(learned_beta - true_beta_np))
    image = axes[1, 0].pcolormesh(
        grid.x, t_np, learned_beta - true_beta_np, shading="auto", cmap="coolwarm", vmin=-bound, vmax=bound
    )
    axes[1, 0].set(title=rf"Error, relative $L^2={beta_error:.3f}$", xlabel="space", ylabel="time")
    fig.colorbar(image, ax=axes[1, 0])
    axes[1, 1].semilogy([item["epoch"] for item in history], [item["data_loss"] for item in history], label="data loss")
    axes[1, 1].semilogy([item["epoch"] for item in history], [item["beta_relative_l2"] for item in history], label=r"$\beta$ relative error")
    axes[1, 1].set(title="Training history", xlabel="epoch")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.25)
    fig.savefig(output_dir / "neural_inverse_comparison.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "neural_inverse_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    torch.save(model.state_dict(), output_dir / "transmission_net.pt")
    np.savez_compressed(
        output_dir / "neural_inverse.npz",
        t=t_np,
        x=grid.x,
        true_beta=true_beta_np,
        learned_beta=learned_beta,
        learned_cumulative=learned_cumulative,
        true_cumulative=true_solution.cumulative,
        learned_growth_rate=learned_bundle.growth_rate,
    )
    summary = {
        "device": str(device),
        "epochs": epochs,
        "training_seconds": training_seconds,
        "noise_percent": 3.0,
        "observation_count": int(observed.numel()),
        "beta_relative_l2": beta_error,
        "cumulative_relative_l2": cumulative_error,
        "true_threshold": true_bundle.finite_time_index,
        "learned_threshold": learned_bundle.finite_time_index,
        "threshold_absolute_error": threshold_error,
        "threshold_sign_correct": bool(np.sign(learned_bundle.finite_time_index) == np.sign(true_bundle.finite_time_index)),
        "history": history,
    }
    with (output_dir / "neural_inverse_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDE-constrained neural transmission reconstruction.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/neural_inverse"))
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.output_dir, args.epochs, args.device)
