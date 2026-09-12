from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, diags

Array = NDArray[np.float64]
Field = Callable[[float, Array], Array]


@dataclass(frozen=True)
class Grid1D:
    x: Array
    laplacian: csr_matrix
    quadrature_weights: Array

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    def integrate(self, values: Array) -> float:
        return float(self.quadrature_weights @ values)


@dataclass(frozen=True)
class SISParameters:
    d_s: float
    d_i: float
    recruitment: Field
    beta: Field
    gamma: Field
    alpha: Field


@dataclass(frozen=True)
class SISSolution:
    t: Array
    x: Array
    susceptible: Array
    infected: Array
    cumulative: Array


@dataclass(frozen=True)
class BundleSolution:
    t: Array
    x: Array
    phi: Array
    growth_rate: Array
    finite_time_index: float


def make_neumann_grid(nx: int = 101, length: float = 1.0) -> Grid1D:
    if nx < 3:
        raise ValueError("nx must be at least 3")

    x = np.linspace(0.0, length, nx)
    dx = x[1] - x[0]
    main = -2.0 * np.ones(nx)
    upper = np.ones(nx - 1)
    lower = np.ones(nx - 1)
    upper[0] = 2.0
    lower[-1] = 2.0
    laplacian = diags((lower, main, upper), (-1, 0, 1), format="csr") / dx**2

    weights = np.ones(nx) * dx
    weights[[0, -1]] *= 0.5
    return Grid1D(x=x, laplacian=laplacian, quadrature_weights=weights)


def _evaluate(field: Field, t: float, x: Array) -> Array:
    values = np.asarray(field(t, x), dtype=float)
    return np.broadcast_to(values, x.shape)


def solve_sis(
    grid: Grid1D,
    params: SISParameters,
    t_eval: Array,
    s0: Array,
    i0: Array,
    c0: Array | None = None,
    rtol: float = 2e-7,
    atol: float = 1e-9,
) -> SISSolution:
    nx = grid.x.size
    c0 = np.zeros(nx) if c0 is None else c0
    y0 = np.concatenate((s0, i0, c0))

    def rhs(t: float, y: Array) -> Array:
        s = np.maximum(y[:nx], 0.0)
        i = np.maximum(y[nx : 2 * nx], 0.0)
        denominator = np.maximum(s + i, 1e-12)
        incidence = _evaluate(params.beta, t, grid.x) * s * i / denominator
        gamma = _evaluate(params.gamma, t, grid.x)
        alpha = _evaluate(params.alpha, t, grid.x)
        recruitment = _evaluate(params.recruitment, t, grid.x)

        ds = params.d_s * (grid.laplacian @ s) + recruitment - incidence + gamma * i - alpha * s
        di = params.d_i * (grid.laplacian @ i) + incidence - (gamma + alpha) * i
        return np.concatenate((ds, di, incidence))

    solution = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        y0,
        t_eval=t_eval,
        method="BDF",
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"SIS solve failed: {solution.message}")

    return SISSolution(
        t=solution.t,
        x=grid.x,
        susceptible=solution.y[:nx].T,
        infected=solution.y[nx : 2 * nx].T,
        cumulative=solution.y[2 * nx :].T,
    )


def solve_principal_bundle(
    grid: Grid1D,
    params: SISParameters,
    t_eval: Array,
    burn_in: float = 40.0,
    normalization_step: float = 0.2,
    initial_phi: Array | None = None,
    rtol: float = 2e-8,
    atol: float = 1e-10,
) -> BundleSolution:
    """Compute the finite-window principal bundle by positive evolution and normalization."""

    start = float(t_eval[0] - burn_in)
    stop = float(t_eval[-1])
    requested = {round(float(t), 12): index for index, t in enumerate(t_eval)}
    phi_output = np.empty((t_eval.size, grid.x.size))
    h_output = np.empty(t_eval.size)

    phi = np.ones(grid.x.size) if initial_phi is None else np.asarray(initial_phi, dtype=float).copy()
    phi /= grid.integrate(phi)
    current = start

    def rhs(t: float, state: Array) -> Array:
        a = (
            _evaluate(params.beta, t, grid.x)
            - _evaluate(params.gamma, t, grid.x)
            - _evaluate(params.alpha, t, grid.x)
        )
        return params.d_i * (grid.laplacian @ state) + a * state

    targets = np.unique(np.concatenate((np.arange(start, stop, normalization_step), t_eval, [stop])))
    targets = targets[targets > start + 1e-12]

    for target in targets:
        step = solve_ivp(
            rhs,
            (current, float(target)),
            phi,
            method="RK45",
            rtol=rtol,
            atol=atol,
        )
        if not step.success:
            raise RuntimeError(f"Bundle solve failed: {step.message}")
        phi = np.maximum(step.y[:, -1], 1e-300)
        phi /= grid.integrate(phi)
        current = float(target)

        key = round(current, 12)
        if key in requested:
            index = requested[key]
            a = (
                _evaluate(params.beta, current, grid.x)
                - _evaluate(params.gamma, current, grid.x)
                - _evaluate(params.alpha, current, grid.x)
            )
            phi_output[index] = phi
            h_output[index] = grid.integrate(a * phi)

    finite_time_index = float(np.trapezoid(h_output, t_eval) / (t_eval[-1] - t_eval[0]))
    return BundleSolution(
        t=t_eval,
        x=grid.x,
        phi=phi_output,
        growth_rate=h_output,
        finite_time_index=finite_time_index,
    )


def spatial_integral(grid: Grid1D, values: Array) -> Array:
    return values @ grid.quadrature_weights
