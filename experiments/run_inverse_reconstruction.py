from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from experiments.run_threshold_dynamics import constant
from experiments.sir_numerics import (
    SISParameters,
    make_neumann_grid,
    solve_principal_bundle,
    solve_sis,
)


def beta_basis(t: float, x: np.ndarray) -> np.ndarray:
    return np.vstack(
        (
            np.ones_like(x),
            np.cos(2.0 * np.pi * x),
            np.sin(2.0 * np.pi * x),
            np.full_like(x, np.sin(2.0 * np.pi * t / 9.0)),
            np.full_like(x, np.cos(2.0 * np.pi * t / 13.0)),
            np.sin(2.0 * np.pi * t / 7.0) * np.cos(np.pi * x),
        )
    )


def beta_from_coefficients(coefficients: np.ndarray):
    def beta(t: float, x: np.ndarray) -> np.ndarray:
        return coefficients @ beta_basis(t, x)

    return beta


def parameters(coefficients: np.ndarray) -> SISParameters:
    return SISParameters(
        d_s=0.012,
        d_i=0.018,
        recruitment=lambda t, x: 0.045
        + 0.005 * np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * t / 11.0),
        beta=beta_from_coefficients(coefficients),
        gamma=constant(0.31),
        alpha=constant(0.09),
    )


def relative_l2(truth: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def reconstruct(
    grid,
    t_eval,
    s0,
    i0,
    observed,
    time_indices,
    space_indices,
    initial_guess,
):
    scale = max(float(np.max(np.abs(observed))), 1e-3)

    def residual(coefficients):
        solution = solve_sis(grid, parameters(coefficients), t_eval, s0, i0, rtol=1e-6, atol=2e-8)
        prediction = solution.cumulative[np.ix_(time_indices, space_indices)]
        data_residual = ((prediction - observed) / scale).ravel()
        smoothness_penalty = np.sqrt(2e-4) * coefficients[1:]
        return np.concatenate((data_residual, smoothness_penalty))

    return least_squares(
        residual,
        initial_guess,
        bounds=([0.20, -0.15, -0.15, -0.15, -0.15, -0.15], [0.80, 0.15, 0.15, 0.15, 0.15, 0.15]),
        xtol=2e-7,
        ftol=2e-7,
        gtol=2e-7,
        max_nfev=70,
        verbose=0,
    )


def plot_reconstruction(t_eval, x, true_beta, learned_beta, true_c, learned_c, output_dir):
    difference = learned_beta - true_beta
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)
    limits = (float(min(true_beta.min(), learned_beta.min())), float(max(true_beta.max(), learned_beta.max())))
    for axis, values, title in (
        (axes[0, 0], true_beta, r"True $\beta(t,x)$"),
        (axes[0, 1], learned_beta, r"Reconstructed $\beta(t,x)$"),
    ):
        image = axis.pcolormesh(x, t_eval, values, shading="auto", cmap="viridis", vmin=limits[0], vmax=limits[1])
        axis.set_title(title)
        fig.colorbar(image, ax=axis)

    bound = float(np.max(np.abs(difference)))
    image = axes[1, 0].pcolormesh(
        x, t_eval, difference, shading="auto", cmap="coolwarm", vmin=-bound, vmax=bound
    )
    axes[1, 0].set_title(r"Reconstruction error $\widehat\beta-\beta^*$")
    fig.colorbar(image, ax=axes[1, 0])

    selected = [0, len(x) // 3, 2 * len(x) // 3, len(x) - 1]
    for index in selected:
        axes[1, 1].plot(t_eval, true_c[:, index], linewidth=1.8)
        axes[1, 1].plot(t_eval, learned_c[:, index], linestyle="--", linewidth=1.3)
    axes[1, 1].set_title(r"Cumulative infection: truth (solid), fit (dashed)")
    axes[1, 1].grid(alpha=0.25)

    for axis in axes.flat:
        axis.set_xlabel("space" if axis is not axes[1, 1] else "time")
        if axis is not axes[1, 1]:
            axis.set_ylabel("time")
        axis.tick_params(direction="in")

    fig.savefig(output_dir / "inverse_reconstruction.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "inverse_reconstruction.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(records, true_index, output_dir):
    noise = np.array([record["noise_percent"] for record in records])
    beta_error = np.array([record["beta_relative_l2"] for record in records])
    threshold = np.array([record["learned_threshold"] for record in records])
    threshold_error = np.abs(threshold - true_index)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    axes[0].plot(noise, beta_error, "o-", linewidth=1.8)
    axes[0].set(xlabel="noise level (%)", ylabel=r"relative $L^2$ error of $\beta$")
    axes[1].plot(noise, threshold_error, "o-", linewidth=1.8, label="threshold error")
    axes[1].axhline(abs(true_index), color="black", linestyle=":", label="distance to zero")
    axes[1].set(xlabel="noise level (%)", ylabel=r"$|\widehat\lambda_T-\lambda_T^*|$")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.tick_params(direction="in")
    fig.savefig(output_dir / "inverse_noise_robustness.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "inverse_noise_robustness.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(output_dir: Path, nx: int, nt: int, final_time: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260610)
    grid = make_neumann_grid(nx=nx)
    t_eval = np.linspace(0.0, final_time, nt)
    s0 = 0.48 + 0.03 * np.cos(2.0 * np.pi * grid.x)
    i0 = 0.025 * np.exp(-80.0 * (grid.x - 0.35) ** 2) + 0.002
    truth = np.array([0.48, 0.08, -0.04, 0.06, 0.03, 0.035])
    initial_guess = np.array([0.40, 0.0, 0.0, 0.0, 0.0, 0.0])

    true_solution = solve_sis(grid, parameters(truth), t_eval, s0, i0)
    true_bundle = solve_principal_bundle(grid, parameters(truth), t_eval, burn_in=45.0)
    time_indices = np.arange(0, nt, 8)
    space_indices = np.arange(0, nx, 4)
    clean_observations = true_solution.cumulative[np.ix_(time_indices, space_indices)]
    true_beta = np.array([beta_from_coefficients(truth)(t, grid.x) for t in t_eval])

    records = []
    representative = None
    for noise_percent in (0.0, 1.0, 3.0, 5.0, 8.0):
        noise = noise_percent / 100.0 * np.max(clean_observations) * rng.normal(
            size=clean_observations.shape
        )
        observed = clean_observations + noise
        result = reconstruct(
            grid, t_eval, s0, i0, observed, time_indices, space_indices, initial_guess
        )
        learned = result.x
        learned_params = parameters(learned)
        learned_solution = solve_sis(grid, learned_params, t_eval, s0, i0)
        learned_bundle = solve_principal_bundle(grid, learned_params, t_eval, burn_in=45.0)
        learned_beta = np.array([learned_params.beta(t, grid.x) for t in t_eval])

        record = {
            "noise_percent": noise_percent,
            "coefficients": learned.tolist(),
            "beta_relative_l2": relative_l2(true_beta, learned_beta),
            "cumulative_relative_l2": relative_l2(true_solution.cumulative, learned_solution.cumulative),
            "learned_threshold": learned_bundle.finite_time_index,
            "threshold_absolute_error": abs(learned_bundle.finite_time_index - true_bundle.finite_time_index),
            "threshold_sign_correct": bool(
                np.sign(learned_bundle.finite_time_index) == np.sign(true_bundle.finite_time_index)
            ),
            "optimizer_cost": float(result.cost),
            "optimizer_evaluations": int(result.nfev),
        }
        records.append(record)
        if noise_percent == 3.0:
            representative = (learned_beta, learned_solution.cumulative)

    assert representative is not None
    plot_reconstruction(
        t_eval,
        grid.x,
        true_beta,
        representative[0],
        true_solution.cumulative,
        representative[1],
        output_dir,
    )
    plot_robustness(records, true_bundle.finite_time_index, output_dir)

    summary = {
        "true_coefficients": truth.tolist(),
        "true_threshold": true_bundle.finite_time_index,
        "observation_count": int(time_indices.size * space_indices.size),
        "records": records,
    }
    with (output_dir / "inverse_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct a transmission landscape from cumulative data.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/inverse_reconstruction"))
    parser.add_argument("--nx", type=int, default=41)
    parser.add_argument("--nt", type=int, default=161)
    parser.add_argument("--final-time", type=float, default=16.0)
    args = parser.parse_args()
    run(args.output_dir, args.nx, args.nt, args.final_time)
