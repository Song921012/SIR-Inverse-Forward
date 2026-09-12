from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np

from experiments.sir_numerics import (
    SISParameters,
    make_neumann_grid,
    solve_principal_bundle,
    solve_sis,
    spatial_integral,
)


def transmission_landscape(level: float):
    def beta(t: float, x: np.ndarray) -> np.ndarray:
        temporal = 0.07 * np.sin(2.0 * np.pi * t / 9.0) + 0.035 * np.sin(
            2.0 * np.pi * t / np.sqrt(37.0)
        )
        spatial = 0.09 * np.cos(2.0 * np.pi * x) + 0.045 * np.sin(4.0 * np.pi * x)
        interaction = 0.035 * np.sin(2.0 * np.pi * t / 7.0) * np.cos(np.pi * x)
        return level + temporal + spatial + interaction

    return beta


def constant(value: float):
    return lambda _t, x: np.full_like(x, value)


def parameters(level: float) -> SISParameters:
    return SISParameters(
        d_s=0.012,
        d_i=0.018,
        recruitment=lambda t, x: 0.045 + 0.005 * np.cos(2.0 * np.pi * x) * np.sin(
            2.0 * np.pi * t / 11.0
        ),
        beta=transmission_landscape(level),
        gamma=constant(0.31),
        alpha=constant(0.09),
    )


def plot_scenario(name, grid, params, solution, bundle, output_dir):
    t = solution.t
    beta_values = np.array([params.beta(time, grid.x) for time in t])
    infected_mass = spatial_integral(grid, solution.infected)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.5), constrained_layout=True)
    image = axes[0, 0].pcolormesh(grid.x, t, beta_values, shading="auto", cmap="viridis")
    axes[0, 0].set(title=r"Transmission landscape $\beta(t,x)$", ylabel="time")
    fig.colorbar(image, ax=axes[0, 0])

    image = axes[0, 1].pcolormesh(
        grid.x, t, solution.infected, shading="auto", cmap="magma"
    )
    axes[0, 1].set(title=r"Infected density $I(t,x)$")
    fig.colorbar(image, ax=axes[0, 1])

    axes[1, 0].semilogy(t, infected_mass, color="#1f77b4", linewidth=2)
    axes[1, 0].set(
        title="Total infected population",
        xlabel="time",
        ylabel=r"$\int_\Omega I(t,x)\,dx$",
    )
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(bundle.t, bundle.growth_rate, color="#d62728", linewidth=1.7)
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 1].axhline(
        bundle.finite_time_index,
        color="#2ca02c",
        linestyle="--",
        label=rf"$\lambda_T={bundle.finite_time_index:.4f}$",
    )
    axes[1, 1].set(title="Instantaneous principal growth rate", xlabel="time", ylabel=r"$H(t)$")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.25)

    for axis in axes.flat:
        if axis in (axes[0, 0], axes[0, 1]):
            axis.set_xlabel("space")
        axis.tick_params(direction="in")

    fig.savefig(output_dir / f"threshold_{name}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"threshold_{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.0, 4.3), constrained_layout=True)
    indices = np.linspace(0, bundle.t.size - 1, 5, dtype=int)
    for index in indices:
        axis.plot(bundle.x, bundle.phi[index], label=rf"$t={bundle.t[index]:.1f}$")
    axis.set(
        xlabel="space",
        ylabel=r"$\varphi(t,x)$",
        title="Normalized principal Floquet bundle profiles",
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=3, frameon=False)
    axis.tick_params(direction="in")
    fig.savefig(output_dir / f"bundle_profiles_{name}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"bundle_profiles_{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(output_dir: Path, nx: int, nt: int, final_time: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = make_neumann_grid(nx=nx)
    t_eval = np.linspace(0.0, final_time, nt)
    s0 = 0.48 + 0.03 * np.cos(2.0 * np.pi * grid.x)
    i0 = 0.025 * np.exp(-80.0 * (grid.x - 0.35) ** 2) + 0.002

    scenarios = {"extinction": 0.27, "persistence": 0.61}
    summaries = {}
    for name, level in scenarios.items():
        params = parameters(level)
        solution = solve_sis(grid, params, t_eval, s0, i0)
        bundle = solve_principal_bundle(grid, params, t_eval, burn_in=45.0)
        infected_mass = spatial_integral(grid, solution.infected)

        np.savez_compressed(
            output_dir / f"threshold_{name}.npz",
            t=t_eval,
            x=grid.x,
            susceptible=solution.susceptible,
            infected=solution.infected,
            cumulative=solution.cumulative,
            phi=bundle.phi,
            growth_rate=bundle.growth_rate,
        )
        plot_scenario(name, grid, params, solution, bundle, output_dir)
        summaries[name] = {
            "transmission_level": level,
            "finite_time_index": bundle.finite_time_index,
            "initial_infected_mass": float(infected_mass[0]),
            "final_infected_mass": float(infected_mass[-1]),
            "infected_mass_ratio": float(infected_mass[-1] / infected_mass[0]),
            "bundle_normalization_max_error": float(
                np.max(np.abs(spatial_integral(grid, bundle.phi) - 1.0))
            ),
        }

    with (output_dir / "threshold_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run extinction and persistence benchmark experiments.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/threshold_dynamics"))
    parser.add_argument("--nx", type=int, default=81)
    parser.add_argument("--nt", type=int, default=321)
    parser.add_argument("--final-time", type=float, default=40.0)
    args = parser.parse_args()
    run(args.output_dir, args.nx, args.nt, args.final_time)
