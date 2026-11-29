"""Analytical Green's function solutions for Billah et al. (2023).

1D unsteady heat conduction through an aluminum plane wall (0 <= x <= L):
    d^2 T / dx^2 = (1 / alpha) * dT / dt
    T(x, 0) = T0
    -k * dT/dx |_{x=0} = q_w(t)   (Left Neumann BC: heat flux)
         dT/dx |_{x=L} = 0        (Right Neumann BC: adiabatic / insulated)

Reference:
    M. M. Billah, A. I. Khan, J. Liu, P. Dutta,
    "Physics-informed deep neural network for inverse heat transfer problems in materials",
    Materials Today Communications 35 (2023) 106336.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class AluminumWallParams:
    """Physical parameters for the aluminum wall in Billah et al. (2023)."""

    L: float = 1.0               # Wall thickness [m]
    alpha: float = 9.868e-5      # Thermal diffusivity [m^2/s] (Table 1)
    k: float = 237.0             # Thermal conductivity of pure aluminum [W/(m*K)]
    T0: float = 0.0              # Initial temperature [°C] (set to 0 in Section 4)
    q0: float = 10000.0          # Constant left-wall heat flux [W/m^2] (Case I)
    t_max: float = 3600.0        # Total simulation time for Case I [s]


def _steady_cosine_sum(x: np.ndarray, L: float) -> np.ndarray:
    """Exact closed-form sum: sum_{n=1..inf} cos(n*pi*x/L) / (n*pi/L)^2.

    Eliminates O(1/N) Gibbs/truncation error at x=0 so the remaining exponential
    series converges to machine precision with only ~100 terms.
    """
    xi = x / L
    return (L**2) * (1.0 / 6.0 - 0.5 * xi + 0.25 * (xi**2))


def constant_flux_exact(
    x: np.ndarray,
    t: np.ndarray,
    alpha: float = 9.868e-5,
    k: float = 237.0,
    q0: float = 10000.0,
    L: float = 1.0,
    T0: float = 0.0,
    n_terms: int = 200,
) -> np.ndarray:
    """Analytical solution for Case I: Constant heat flux q_w(t) = q0 (Eq. 11).

    Uses closed-form steady cosine summation to avoid O(1/N) truncation error at x=0.
    """
    x_arr, t_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64))
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    gamma = n * np.pi / L  # shape: (n_terms,)

    x_exp = x_arr[..., None]
    t_exp = t_arr[..., None]

    cos_term = np.cos(gamma * x_exp)
    exp_neg = np.exp(-alpha * (gamma**2) * t_exp)
    exp_series = np.sum(cos_term * exp_neg / (gamma**2), axis=-1)
    series = _steady_cosine_sum(x_arr, L) - exp_series

    return T0 + (alpha * q0 * t_arr) / (k * L) + (2.0 * q0 / (k * L)) * series


def linear_flux_exact(
    x: np.ndarray,
    t: np.ndarray,
    alpha: float = 9.868e-5,
    k: float = 237.0,
    q0: float = 10000.0,
    q1: float = 5.0,
    L: float = 1.0,
    T0: float = 0.0,
    n_terms: int = 200,
) -> np.ndarray:
    """Analytical solution for Case IIa: Linear heat flux q_w(t) = q0 + q1*t (Eq. 12)."""
    x_arr, t_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64))
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    gamma = n * np.pi / L
    ag2 = alpha * (gamma**2)

    x_exp = x_arr[..., None]
    t_exp = t_arr[..., None]

    cos_term = np.cos(gamma * x_exp)
    exp_neg = np.exp(-ag2 * t_exp)

    steady_sum = _steady_cosine_sum(x_arr, L)
    series_q0 = steady_sum - np.sum(cos_term * exp_neg / (gamma**2), axis=-1)
    # Split (alpha*gamma^2*t)/gamma^4 = alpha*t/gamma^2 using exact closed-form sum
    series_q1 = alpha * t_arr * steady_sum + np.sum(
        cos_term * (-1.0 + exp_neg) / (gamma**4), axis=-1
    )

    return (
        T0
        + (alpha * q0 * t_arr) / (k * L)
        + (alpha * q1 * (t_arr**2)) / (2.0 * k * L)
        + (2.0 * q0 / (k * L)) * series_q0
        + (2.0 * q1 / (alpha * k * L)) * series_q1
    )


def sinusoidal_flux_exact(
    x: np.ndarray,
    t: np.ndarray,
    alpha: float = 9.868e-5,
    k: float = 237.0,
    q0: float = 15000.0,
    q1: float = 10000.0,
    omega: float = 2.0 * np.pi / 1600.0,
    L: float = 1.0,
    T0: float = 0.0,
    n_terms: int = 200,
) -> np.ndarray:
    """Analytical solution for Case IIb: Sinusoidal flux q_w(t) = q0 + q1*sin(omega*t).

    Note: Corrects a typographical error in Billah et al. (2023) Eq. (13), where the
    n=0 integral of sin(omega*tau) over [0, t] was printed as (alpha*q1)/(k*L) instead
    of (alpha*q1)/(k*L) * (1 - cos(omega*t)) / omega.
    """
    x_arr, t_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64))
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    gamma = n * np.pi / L
    ag2 = alpha * (gamma**2)

    x_exp = x_arr[..., None]
    t_exp = t_arr[..., None]

    cos_term = np.cos(gamma * x_exp)
    exp_neg = np.exp(-ag2 * t_exp)

    steady_sum = _steady_cosine_sum(x_arr, L)
    series_q0 = steady_sum - np.sum(cos_term * exp_neg / (gamma**2), axis=-1)

    # Accelerate the O(1/n^2) sin(omega*t) tail: ag2 / (ag2^2 + omega^2) = 1/ag2 - omega^2 / (ag2*(ag2^2+omega^2))
    sin_accel = (np.sin(omega * t_arr) / alpha) * steady_sum
    sin_rem = np.sum(
        cos_term * (-((omega**2) * np.sin(omega * t_exp)) / (ag2 * ((ag2**2) + (omega**2)))),
        axis=-1,
    )
    cos_exp_rem = np.sum(
        cos_term * ((-omega * np.cos(omega * t_exp) + omega * exp_neg) / ((ag2**2) + (omega**2))),
        axis=-1,
    )
    series_q1 = sin_accel + sin_rem + cos_exp_rem

    n0_sin = (alpha * q1 / (k * L)) * (1.0 - np.cos(omega * t_arr)) / omega

    return (
        T0
        + (alpha * q0 * t_arr) / (k * L)
        + n0_sin
        + (2.0 * q0 / (k * L)) * series_q0
        + (2.0 * alpha * q1 / (k * L)) * series_q1
    )


def crank_nicolson_1d(
    nx: int = 101,
    nt: int = 3601,
    L: float = 1.0,
    t_max: float = 3600.0,
    alpha: float = 9.868e-5,
    k: float = 237.0,
    T0: float = 0.0,
    q_func=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Second-order Crank-Nicolson finite difference solver with ghost-node Neumann BCs.

    Used as an independent numerical ground-truth verifier for all Green's function
    analytical solutions (constant, linear, sinusoidal heat flux).
    """
    if q_func is None:
        q_func = lambda t: 10000.0

    x = np.linspace(0.0, L, nx, dtype=np.float64)
    t = np.linspace(0.0, t_max, nt, dtype=np.float64)
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    r = alpha * dt / (2.0 * dx * dx)

    # Tridiagonal matrix A (LHS) in banded form (3, nx): upper, main, lower
    ab = np.zeros((3, nx), dtype=np.float64)
    ab[1, :] = 1.0 + 2.0 * r
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    # Ghost-node reflection at x=0 and x=L doubles the off-diagonal boundary weight
    ab[0, 1] = -2.0 * r
    ab[2, nx - 2] = -2.0 * r

    U = np.zeros((nt, nx), dtype=np.float64)
    u = np.full(nx, T0, dtype=np.float64)
    U[0] = u

    for n_idx in range(nt - 1):
        q_curr = float(q_func(t[n_idx]))
        q_next = float(q_func(t[n_idx + 1]))

        rhs = np.empty(nx, dtype=np.float64)
        rhs[1:-1] = r * u[:-2] + (1.0 - 2.0 * r) * u[1:-1] + r * u[2:]
        # Left BC: (u_1 - u_{-1}) / (2*dx) = -q/k => u_{-1} = u_1 + 2*dx*q/k
        rhs[0] = (1.0 - 2.0 * r) * u[0] + 2.0 * r * u[1] + 2.0 * r * (dx / k) * (q_curr + q_next)
        # Right BC: insulated (q = 0)
        rhs[-1] = 2.0 * r * u[-2] + (1.0 - 2.0 * r) * u[-1]

        u = solve_banded((1, 1), ab, rhs)
        U[n_idx + 1] = u

    return x, t, U
