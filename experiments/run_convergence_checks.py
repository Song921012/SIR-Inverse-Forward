from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.run_threshold_dynamics import parameters
from experiments.sir_numerics import make_neumann_grid, solve_principal_bundle


def run(output_file: Path = Path("results/convergence_summary.json")) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    t_eval = np.linspace(0.0, 40.0, 321)
    params = parameters(0.61)

    grid_records = []
    for nx in (41, 81, 121):
        bundle = solve_principal_bundle(make_neumann_grid(nx), params, t_eval, burn_in=45.0)
        grid_records.append({"nx": nx, "finite_time_index": bundle.finite_time_index})

    burn_in_records = []
    grid = make_neumann_grid(81)
    for burn_in in (10.0, 20.0, 30.0, 45.0, 60.0):
        bundle = solve_principal_bundle(grid, params, t_eval, burn_in=burn_in)
        burn_in_records.append({"burn_in": burn_in, "finite_time_index": bundle.finite_time_index})

    with output_file.open("w", encoding="utf-8") as file:
        json.dump({"grid_refinement": grid_records, "burn_in_refinement": burn_in_records}, file, indent=2)


if __name__ == "__main__":
    run()
