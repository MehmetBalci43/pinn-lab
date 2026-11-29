"""Tests verifying Billah et al. (2023) analytical Green's function solutions."""

import numpy as np
import pytest

from pinn_lab.core.exporter import BinaryFieldBuilder
from pinn_lab.modules.m01_heat_1d.analytical import (
    AluminumWallParams,
    constant_flux_exact,
    crank_nicolson_1d,
    linear_flux_exact,
    sinusoidal_flux_exact,
)


def test_constant_flux_matches_crank_nicolson():
    p = AluminumWallParams()
    x, t, u_fdm = crank_nicolson_1d(
        nx=201, nt=1801, L=p.L, t_max=p.t_max, alpha=p.alpha, k=p.k, q_func=lambda _: p.q0
    )
    X, T_grid = np.meshgrid(x, t)
    u_exact = constant_flux_exact(X, T_grid, alpha=p.alpha, k=p.k, q0=p.q0, L=p.L, n_terms=200)

    # Skip the initial impulsive transient (t < 20s) where series/FDM boundary stiffness peaks
    max_diff = np.max(np.abs(u_exact[10:] - u_fdm[10:]))
    assert max_diff < 0.02, f"Constant flux mismatch vs FDM: {max_diff:.5f} °C"


def test_constant_flux_matches_paper_fig3():
    """Verify against Fig. 3(a) and Fig. 3(b) in Billah et al. (2023)."""
    p = AluminumWallParams()
    # Fig. 3(a) at t = 3600 s: x=0.3 -> ~18.0°C, x=0.6 -> ~11.3°C, x=0.9 -> ~8.3°C
    t_end = np.array([3600.0, 3600.0, 3600.0])
    x_pts = np.array([0.3, 0.6, 0.9])
    vals = constant_flux_exact(x_pts, t_end, alpha=p.alpha, k=p.k, q0=p.q0, L=p.L)
    assert np.isclose(vals[0], 18.0, atol=0.35)
    assert np.isclose(vals[1], 11.3, atol=0.35)
    assert np.isclose(vals[2], 8.3, atol=0.35)

    # Fig. 3(b) at t = 3300 s, x = 0.0 -> ~27.4°C
    val_left = float(constant_flux_exact(0.0, 3300.0, alpha=p.alpha, k=p.k, q0=p.q0, L=p.L))
    assert np.isclose(val_left, 27.4, atol=0.35)


def test_linear_flux_matches_crank_nicolson():
    p = AluminumWallParams()
    q0, q1, t_max = 10000.0, 5.0, 2000.0
    x, t, u_fdm = crank_nicolson_1d(
        nx=201, nt=1001, L=p.L, t_max=t_max, alpha=p.alpha, k=p.k, q_func=lambda tau: q0 + q1 * tau
    )
    X, T_grid = np.meshgrid(x, t)
    u_exact = linear_flux_exact(X, T_grid, alpha=p.alpha, k=p.k, q0=q0, q1=q1, L=p.L, n_terms=200)

    max_diff = np.max(np.abs(u_exact[10:] - u_fdm[10:]))
    assert max_diff < 0.03, f"Linear flux mismatch vs FDM: {max_diff:.5f} °C"


def test_sinusoidal_flux_matches_crank_nicolson():
    """Confirms our corrected Eq. (13) matches the independent FDM solution."""
    p = AluminumWallParams()
    q0, q1, t_max = 15000.0, 10000.0, 1600.0
    omega = 2.0 * np.pi / t_max
    x, t, u_fdm = crank_nicolson_1d(
        nx=201,
        nt=801,
        L=p.L,
        t_max=t_max,
        alpha=p.alpha,
        k=p.k,
        q_func=lambda tau: q0 + q1 * np.sin(omega * tau),
    )
    X, T_grid = np.meshgrid(x, t)
    u_exact = sinusoidal_flux_exact(
        X, T_grid, alpha=p.alpha, k=p.k, q0=q0, q1=q1, omega=omega, L=p.L, n_terms=200
    )

    max_diff = np.max(np.abs(u_exact[10:] - u_fdm[10:]))
    assert max_diff < 0.04, f"Sinusoidal flux mismatch vs FDM: {max_diff:.5f} °C"


def test_binary_field_builder_roundtrip(tmp_path):
    builder = BinaryFieldBuilder()
    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    b = np.linspace(-1.0, 1.0, 6, dtype=np.float64).reshape(2, 3)

    s_a = builder.append(a)
    s_b = builder.append(b)
    bin_file = tmp_path / "fields.bin"
    builder.write(bin_file)

    raw = np.fromfile(bin_file, dtype="<f4")
    assert raw.size == builder.total_floats == 18
    rec_a = raw[s_a.offset_floats : s_a.offset_floats + s_a.length_floats].reshape(s_a.shape)
    rec_b = raw[s_b.offset_floats : s_b.offset_floats + s_b.length_floats].reshape(s_b.shape)

    assert np.allclose(rec_a, a, atol=1e-6)
    assert np.allclose(rec_b, b, atol=1e-6)
