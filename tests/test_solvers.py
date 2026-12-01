"""
Validation tests for the cfd12 solvers.

Three kinds of checks:
  1. Exact / analytical solutions (convection at CFL = 1, decaying sine modes,
     Laplace Fourier series, manufactured Poisson solution, Poiseuille flow).
  2. Equivalence with straightforward node-by-node loop versions of the
     update formulas as they are written in the CFD Python lessons, to make
     sure the vectorised NumPy code computes exactly the same thing.
  3. Physical sanity (boundedness, recirculation, near-zero divergence).

Run with:  python -m pytest -q
"""

import numpy as np
import pytest

from cfd12 import elliptic as el
from cfd12 import navier_stokes as ns
from cfd12 import steps_1d as s1
from cfd12 import steps_2d as s2


# ----------------------------------------------------------------- Step 1 --
def test_linear_convection_cfl_one_is_exact_shift():
    nx, nt = 81, 10
    x, u0 = s1.hat_function(nx)
    dx = 2 / (nx - 1)
    u = s1.linear_convection(u0, nt, dt=dx, dx=dx, c=1.0)  # CFL = 1
    assert np.allclose(u[nt:], u0[:-nt])


def test_linear_convection_matches_loop_version():
    nx, nt, dt, c = 41, 25, 0.025, 1.0
    _, u0 = s1.hat_function(nx)
    dx = 2 / (nx - 1)
    ref = u0.copy()
    for _ in range(nt):
        un = ref.copy()
        for i in range(1, nx):
            ref[i] = un[i] - c * dt / dx * (un[i] - un[i - 1])
    assert np.allclose(s1.linear_convection(u0, nt, dt, dx, c), ref)


def test_input_array_not_modified():
    _, u0 = s1.hat_function(41)
    before = u0.copy()
    s1.linear_convection(u0, 10, 0.025, 0.05)
    s1.diffusion(u0, 10, 0.001, 0.05, 0.3)
    assert np.array_equal(u0, before)


# ----------------------------------------------------------------- Step 2 --
def test_nonlinear_convection_stays_bounded():
    nx = 41
    _, u0 = s1.hat_function(nx)
    u = s1.nonlinear_convection(u0, 20, 0.025, 2 / (nx - 1))
    assert u.min() >= 1.0 - 1e-12 and u.max() <= 2.0 + 1e-12


# ----------------------------------------------------------------- Step 3 --
def test_diffusion_sine_mode_decay():
    nx, nu = 101, 0.3
    L = 2.0
    dx = L / (nx - 1)
    dt = 0.2 * dx**2 / nu
    nt = 500
    x = np.linspace(0, L, nx)
    u0 = np.sin(np.pi * x / L)
    u = s1.diffusion(u0, nt, dt, dx, nu, fixed_ends=(0.0, 0.0))
    exact = u0 * np.exp(-nu * (np.pi / L) ** 2 * nt * dt)
    assert np.max(np.abs(u - exact)) < 1e-3


def test_diffusion_cold_walls():
    _, u0 = s1.hat_function(41)
    u = s1.diffusion(u0, 20, 0.2 * 0.05**2 / 0.3, 0.05, 0.3, fixed_ends=(0, 0))
    assert u[0] == 0 and u[-1] == 0


# ----------------------------------------------------------------- Step 4 --
def test_burgers_initial_condition_matches_analytical():
    x, u0, dx, dt, ufunc = s1.burgers_setup()
    assert np.allclose(u0, ufunc(0.0, x, 0.07))


def test_burgers_periodic_and_close_to_analytical():
    nu, nt = 0.07, 100
    x, u0, dx, dt, ufunc = s1.burgers_setup(nu=nu)
    u = s1.burgers(u0, nt, dt, dx, nu)
    ua = ufunc(nt * dt, x, nu)
    assert u[0] == u[-1]
    # first-order upwind smears the sharp front, so compare in the mean
    assert np.mean(np.abs(u - ua)) < 0.25
    # the front must be within a few grid cells of the exact one
    assert abs(int(np.argmax(u)) - int(np.argmax(ua))) <= 8


def test_burgers_matches_loop_version():
    nu, nt = 0.07, 50
    x, u0, dx, dt, _ = s1.burgers_setup(nu=nu)
    nx = len(x)
    ref = u0.copy()
    for _ in range(nt):
        un = ref.copy()
        for i in range(1, nx - 1):
            ref[i] = (un[i] - un[i] * dt / dx * (un[i] - un[i - 1])
                      + nu * dt / dx**2 * (un[i + 1] - 2 * un[i] + un[i - 1]))
        ref[0] = (un[0] - un[0] * dt / dx * (un[0] - un[-2])
                  + nu * dt / dx**2 * (un[1] - 2 * un[0] + un[-2]))
        ref[-1] = ref[0]
    assert np.allclose(s1.burgers(u0, nt, dt, dx, nu), ref)


# ------------------------------------------------------------- Steps 5-8 --
def test_linear_convection_2d_matches_loop_version():
    nx = ny = 21
    dx = dy = 2 / (nx - 1)
    dt = 0.2 * dx
    _, _, u0 = s2.hat_function_2d(nx, ny)
    ref = u0.copy()
    for _ in range(15):
        un = ref.copy()
        for j in range(1, ny):
            for i in range(1, nx):
                ref[j, i] = (un[j, i] - dt / dx * (un[j, i] - un[j, i - 1])
                             - dt / dy * (un[j, i] - un[j - 1, i]))
        ref[0, :] = ref[-1, :] = ref[:, 0] = ref[:, -1] = 1
    assert np.allclose(s2.linear_convection_2d(u0, 15, dt, dx, dy), ref)


@pytest.mark.parametrize("solver", ["nonlinear", "burgers"])
def test_2d_coupled_solvers_bounded(solver):
    nx = ny = 41
    dx = dy = 2 / (nx - 1)
    _, _, u0 = s2.hat_function_2d(nx, ny)
    if solver == "nonlinear":
        u, v = s2.nonlinear_convection_2d(u0, u0, 80, 0.2 * dx, dx, dy)
    else:
        nu = 0.01
        u, v = s2.burgers_2d(u0, u0, 120, 0.0009 * dx * dy / nu, dx, dy, nu)
    for f in (u, v):
        assert f.min() >= 1.0 - 1e-9 and f.max() <= 2.0 + 1e-9


def test_diffusion_2d_sine_mode_decay():
    n, nu = 41, 0.05
    dx = dy = 2 / (n - 1)
    dt = 0.2 * dx * dy / nu
    nt = 200
    x = y = np.linspace(0, 2, n)
    X, Y = np.meshgrid(x, y)
    u0 = np.sin(np.pi * X / 2) * np.sin(np.pi * Y / 2)
    u = s2.diffusion_2d(u0, nt, dt, dx, dy, nu, boundary=0.0)
    exact = u0 * np.exp(-2 * nu * (np.pi / 2) ** 2 * nt * dt)
    assert np.max(np.abs(u - exact)) < 2e-3


# ---------------------------------------------------------------- Step 9 --
def test_laplace_close_to_analytical_and_converging():
    errs = []
    for n in (31, 61):
        nx, ny = n, n
        x = np.linspace(0, 2, nx)
        y = np.linspace(0, 1, ny)
        p, _ = el.laplace_2d(np.zeros((ny, nx)), y, 2 / (nx - 1), 1 / (ny - 1),
                             l1norm_target=1e-7)
        errs.append(np.max(np.abs(p - el.laplace_analytical(x, y))))
    assert errs[0] < 0.05
    assert errs[1] < errs[0]  # refining the grid reduces the error


# --------------------------------------------------------------- Step 10 --
def test_poisson_manufactured_solution_second_order():
    errs = []
    for n in (21, 41):
        x = y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y)
        d = 1 / (n - 1)
        exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
        b = -2 * np.pi**2 * exact
        p, _ = el.poisson_2d(np.zeros((n, n)), b, d, d, l1norm_target=1e-10)
        errs.append(np.max(np.abs(p - exact)))
    assert errs[1] < 1e-3
    assert 3.5 < errs[0] / errs[1] < 4.5  # halving h quarters the error


def test_poisson_lesson_case_antisymmetric():
    nx = ny = 50
    b = el.poisson_lesson_source(nx, ny)
    p, n = el.poisson_2d(np.zeros((ny, nx)), b, 2 / (nx - 1), 1 / (ny - 1), nt=100)
    assert n == 100
    assert p.max() > 0 > p.min()
    assert np.all(p[0, :] == 0) and np.all(p[:, -1] == 0)


# --------------------------------------------------------------- Step 11 --
def _cavity_reference(nt, nx, ny, dt, rho, nu, nit):
    """Node-by-node loop version of the cavity update, used only for testing."""
    dx, dy = 2 / (nx - 1), 2 / (ny - 1)
    u = np.zeros((ny, nx)); v = np.zeros((ny, nx)); p = np.zeros((ny, nx))
    for _ in range(nt):
        un, vn = u.copy(), v.copy()
        b = np.zeros((ny, nx))
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                dudx = (un[j, i + 1] - un[j, i - 1]) / (2 * dx)
                dvdy = (vn[j + 1, i] - vn[j - 1, i]) / (2 * dy)
                dudy = (un[j + 1, i] - un[j - 1, i]) / (2 * dy)
                dvdx = (vn[j, i + 1] - vn[j, i - 1]) / (2 * dx)
                b[j, i] = rho * ((dudx + dvdy) / dt - dudx**2 - 2 * dudy * dvdx - dvdy**2)
        for _ in range(nit):
            pn = p.copy()
            for j in range(1, ny - 1):
                for i in range(1, nx - 1):
                    p[j, i] = (((pn[j, i + 1] + pn[j, i - 1]) * dy**2
                                + (pn[j + 1, i] + pn[j - 1, i]) * dx**2)
                               / (2 * (dx**2 + dy**2))
                               - dx**2 * dy**2 / (2 * (dx**2 + dy**2)) * b[j, i])
            p[:, -1] = p[:, -2]; p[0, :] = p[1, :]; p[:, 0] = p[:, 1]; p[-1, :] = 0
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                u[j, i] = (un[j, i] - un[j, i] * dt / dx * (un[j, i] - un[j, i - 1])
                           - vn[j, i] * dt / dy * (un[j, i] - un[j - 1, i])
                           - dt / (2 * rho * dx) * (p[j, i + 1] - p[j, i - 1])
                           + nu * (dt / dx**2 * (un[j, i + 1] - 2 * un[j, i] + un[j, i - 1])
                                   + dt / dy**2 * (un[j + 1, i] - 2 * un[j, i] + un[j - 1, i])))
                v[j, i] = (vn[j, i] - un[j, i] * dt / dx * (vn[j, i] - vn[j, i - 1])
                           - vn[j, i] * dt / dy * (vn[j, i] - vn[j - 1, i])
                           - dt / (2 * rho * dy) * (p[j + 1, i] - p[j - 1, i])
                           + nu * (dt / dx**2 * (vn[j, i + 1] - 2 * vn[j, i] + vn[j, i - 1])
                                   + dt / dy**2 * (vn[j + 1, i] - 2 * vn[j, i] + vn[j - 1, i])))
        u[0, :] = 0; u[:, 0] = 0; u[:, -1] = 0; u[-1, :] = 1
        v[0, :] = 0; v[-1, :] = 0; v[:, 0] = 0; v[:, -1] = 0
    return u, v, p


def test_cavity_matches_loop_version():
    nx = ny = 11
    dt, rho, nu, nit, nt = 0.001, 1.0, 0.1, 10, 20
    z = np.zeros((ny, nx))
    u, v, p = ns.cavity_flow(nt, z, z, dt, 2 / (nx - 1), 2 / (ny - 1), z, rho, nu, nit)
    ur, vr, pr = _cavity_reference(nt, nx, ny, dt, rho, nu, nit)
    assert np.allclose(u, ur) and np.allclose(v, vr) and np.allclose(p, pr)


def test_cavity_recirculates():
    nx = ny = 41
    d = 2 / (nx - 1)
    z = np.zeros((ny, nx))
    u, v, p = ns.cavity_flow(700, z, z, 0.001, d, d, z, 1.0, 0.1)
    assert np.all(u[-1, :] == 1.0)                 # lid
    assert u[:, nx // 2].min() < -0.1              # return flow near the bottom
    assert np.abs(ns.divergence(u, v, d, d))[5:-5, 5:-5].max() < 0.1


# --------------------------------------------------------------- Step 12 --
def test_channel_converges_to_poiseuille():
    nx = ny = 41
    d = 2 / (nx - 1)
    z = np.zeros((ny, nx))
    u, v, p, steps = ns.channel_flow(z, z, np.ones((ny, nx)), 0.01, d, d,
                                     rho=1.0, nu=0.1, F=1.0, udiff_target=1e-7)
    y = np.linspace(0, 2, ny)
    exact = ns.poiseuille_profile(y, F=1.0, nu=0.1)
    assert np.max(np.abs(u - exact[:, None])) < 1e-2
    assert np.max(np.abs(v)) < 1e-10


def test_channel_lesson_stopping_criterion():
    nx = ny = 41
    d = 2 / (nx - 1)
    z = np.zeros((ny, nx))
    u, v, p, steps = ns.channel_flow(z, z, np.ones((ny, nx)), 0.01, d, d, 1.0, 0.1)
    assert 100 < steps < 2000
    assert np.all(u[0, :] == 0) and np.all(u[-1, :] == 0)
    assert np.allclose(u[:, 0], u[:, 1])  # uniform in x (periodic, fully developed)
