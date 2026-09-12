from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np

from experiments.run_inverse_reconstruction import beta_from_coefficients, parameters
from experiments.sir_numerics import make_neumann_grid, solve_principal_bundle, solve_sis


def normalized_weights(log_weights: np.ndarray) -> np.ndarray:
    shifted = log_weights - np.max(log_weights)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def run(output_dir: Path, nx: int, nt: int, final_time: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260611)
    grid = make_neumann_grid(nx=nx)
    t_eval = np.linspace(0.0, final_time, nt)
    s0 = 0.48 + 0.03 * np.cos(2.0 * np.pi * grid.x)
    i0 = 0.025 * np.exp(-80.0 * (grid.x - 0.35) ** 2) + 0.002

    fixed = np.array([0.39, 0.08, -0.04, 0.06, 0.03, 0.035])
    true_baseline = 0.39
    true_solution = solve_sis(grid, parameters(fixed), t_eval, s0, i0)
    reference_bundle = solve_principal_bundle(grid, parameters(fixed), t_eval, burn_in=45.0)

    time_indices = np.array([20, 40, 60, 80, 100])
    space_indices = np.array([0, nx // 3, 2 * nx // 3, nx - 1])
    clean = true_solution.cumulative[np.ix_(time_indices, space_indices)]
    noise_scale = 0.08 * np.max(clean)
    observed = clean + noise_scale * rng.normal(size=clean.shape)

    particles = np.linspace(0.30, 0.48, 121)
    losses = np.empty_like(particles)
    threshold_indices = reference_bundle.finite_time_index + particles - true_baseline
    beta_particles = np.empty((particles.size, nt, nx))

    for index, baseline in enumerate(particles):
        coefficients = fixed.copy()
        coefficients[0] = baseline
        candidate_params = parameters(coefficients)
        candidate = solve_sis(grid, candidate_params, t_eval, s0, i0)
        prediction = candidate.cumulative[np.ix_(time_indices, space_indices)]
        losses[index] = np.mean((prediction - observed) ** 2)
        beta_particles[index] = np.array([candidate_params.beta(t, grid.x) for t in t_eval])

    prior_mean = 0.39
    prior_sd = 0.055
    log_prior = -0.5 * ((particles - prior_mean) / prior_sd) ** 2
    log_likelihood = -0.5 * losses / noise_scale**2
    weights = normalized_weights(log_prior + log_likelihood)

    posterior_mean_beta = np.tensordot(weights, beta_particles, axes=(0, 0))
    posterior_var_beta = np.tensordot(
        weights, (beta_particles - posterior_mean_beta) ** 2, axes=(0, 0)
    )
    invasion_probability = float(np.sum(weights[threshold_indices > 0.0]))
    threshold_mean = float(weights @ threshold_indices)
    threshold_sd = float(np.sqrt(weights @ (threshold_indices - threshold_mean) ** 2))

    threshold_order = np.argsort(threshold_indices)
    sorted_threshold = threshold_indices[threshold_order]
    sorted_cumulative = np.cumsum(weights[threshold_order])
    credible_interval = [
        float(np.interp(0.025, sorted_cumulative, sorted_threshold)),
        float(np.interp(0.975, sorted_cumulative, sorted_threshold)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1), constrained_layout=True)
    axes[0].plot(particles, weights, linewidth=2)
    axes[0].axvline(true_baseline, color="black", linestyle=":", label="data-generating value")
    axes[0].set(xlabel=r"baseline parameter $z$", ylabel="posterior particle weight", title="Learned parameter distribution")
    axes[0].legend(frameon=False)

    colors = np.where(threshold_indices > 0.0, "#d62728", "#1f77b4")
    axes[1].bar(threshold_indices, weights, width=0.00135, color=colors)
    axes[1].axvline(0.0, color="black", linewidth=1)
    axes[1].set(
        xlabel=r"finite-window index $\lambda_T(z)$",
        ylabel="probability mass",
        title=rf"Invasion probability $={invasion_probability:.3f}$",
    )

    axes[2].plot(sorted_threshold, sorted_cumulative, linewidth=2)
    axes[2].axvline(0.0, color="black", linewidth=1)
    axes[2].axhline(1.0 - invasion_probability, color="#d62728", linestyle="--")
    axes[2].set(
        xlabel=r"finite-window index $\lambda_T$",
        ylabel="posterior cumulative probability",
        title="Threshold posterior CDF",
    )
    for axis in axes:
        axis.tick_params(direction="in")
        axis.grid(alpha=0.2)
    fig.savefig(output_dir / "distributional_threshold_risk.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "distributional_threshold_risk.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    image = axes[0].pcolormesh(grid.x, t_eval, posterior_mean_beta, shading="auto", cmap="viridis")
    axes[0].set(title=r"Posterior mean $\overline{\beta}(t,x)$", xlabel="space", ylabel="time")
    fig.colorbar(image, ax=axes[0])
    axes[1].plot(particles, losses, linewidth=2)
    axes[1].set(title="Particle data misfit", xlabel=r"baseline parameter $z$", ylabel="mean squared misfit")
    axes[1].grid(alpha=0.25)
    for axis in axes:
        axis.tick_params(direction="in")
    fig.savefig(output_dir / "distributional_landscape.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "distributional_landscape.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        output_dir / "distributional_uq.npz",
        particles=particles,
        weights=weights,
        losses=losses,
        threshold_indices=threshold_indices,
        posterior_mean_beta=posterior_mean_beta,
        posterior_var_beta=posterior_var_beta,
        observed=observed,
    )
    summary = {
        "true_baseline": true_baseline,
        "reference_threshold": reference_bundle.finite_time_index,
        "noise_percent": 8.0,
        "observation_count": int(clean.size),
        "posterior_baseline_mean": float(weights @ particles),
        "posterior_baseline_sd": float(np.sqrt(weights @ (particles - weights @ particles) ** 2)),
        "threshold_mean": threshold_mean,
        "threshold_sd": threshold_sd,
        "threshold_95_percent_credible_interval": credible_interval,
        "invasion_probability": invasion_probability,
        "extinction_probability": 1.0 - invasion_probability,
        "effective_particle_count": float(1.0 / np.sum(weights**2)),
    }
    with (output_dir / "distributional_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributional threshold-risk experiment.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/distributional_uq"))
    parser.add_argument("--nx", type=int, default=31)
    parser.add_argument("--nt", type=int, default=101)
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()
    run(args.output_dir, args.nx, args.nt, args.final_time)
