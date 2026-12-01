"""
Steps 1-4 of the 12 Steps to Navier-Stokes: one-dimensional model equations.

Every solver uses explicit time stepping (forward Euler). Spatial derivatives
are backward differences for convection and central differences for diffusion,
exactly as in Barba & Forsyth's CFD Python lessons (BSD-3-Clause, see NOTICE.md).

All solvers take an initial array ``u0`` and return a *new* array; ``u0`` is
never modified. The update loops are written with NumPy slicing rather than
Python ``for`` loops over nodes, which is the same arithmetic but much faster.
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Initial conditions
# --------------------------------------------------------------------------- #
def hat_function(nx, length=2.0, low=1.0, high=2.0, start=0.5, stop=1.0):
    """
    The square "hat" used in Steps 1-3: u = ``high`` for start <= x <= stop and
    u = ``low`` everywhere else on [0, length].

    Returns
    -------
    x : ndarray, grid points
    u : ndarray, initial condition
    """
    x = np.linspace(0.0, length, nx)
    dx = length / (nx - 1)
    u = np.full(nx, low, dtype=float)
    u[int(start / dx):int(stop / dx + 1)] = high
    return x, u


# --------------------------------------------------------------------------- #
# Step 1 — linear convection:  du/dt + c du/dx = 0
# --------------------------------------------------------------------------- #
def linear_convection(u0, nt, dt, dx, c=1.0):
    """
    Forward-difference in time, backward-difference in space (FTBS / upwind):

        u_i^{n+1} = u_i^n - c dt/dx (u_i^n - u_{i-1}^n)

    The left boundary keeps its initial value. Stable for CFL = c dt/dx <= 1.
    """
    u = np.asarray(u0, dtype=float).copy()
    cfl = c * dt / dx
    for _ in range(nt):
        un = u.copy()
        u[1:] = un[1:] - cfl * (un[1:] - un[:-1])
    return u


# --------------------------------------------------------------------------- #
# Step 2 — nonlinear convection:  du/dt + u du/dx = 0  (inviscid Burgers')
# --------------------------------------------------------------------------- #
def nonlinear_convection(u0, nt, dt, dx):
    """
    Same scheme as Step 1 but the wave speed is the solution itself:

        u_i^{n+1} = u_i^n - u_i^n dt/dx (u_i^n - u_{i-1}^n)

    Faster parts of the wave catch up with slower parts, so the hat steepens
    into a shock-like front.
    """
    u = np.asarray(u0, dtype=float).copy()
    for _ in range(nt):
        un = u.copy()
        u[1:] = un[1:] - un[1:] * dt / dx * (un[1:] - un[:-1])
    return u


# --------------------------------------------------------------------------- #
# Step 3 — diffusion:  du/dt = nu d2u/dx2
# --------------------------------------------------------------------------- #
def diffusion(u0, nt, dt, dx, nu, fixed_ends=None):
    """
    Forward in time, central in space (FTCS):

        u_i^{n+1} = u_i^n + nu dt/dx^2 (u_{i+1}^n - 2 u_i^n + u_{i-1}^n)

    Stable for sigma = nu dt / dx^2 <= 0.5.

    Parameters
    ----------
    fixed_ends : None or (float, float)
        None keeps both end values at their initial values (as in the lesson).
        A tuple (left, right) imposes Dirichlet values at every step — this is
        the "cold walls" case from the original heat-conduction notebook in
        this repository.
    """
    u = np.asarray(u0, dtype=float).copy()
    sigma = nu * dt / dx**2
    if fixed_ends is not None:
        u[0], u[-1] = fixed_ends
    for _ in range(nt):
        un = u.copy()
        u[1:-1] = un[1:-1] + sigma * (un[2:] - 2.0 * un[1:-1] + un[:-2])
        if fixed_ends is not None:
            u[0], u[-1] = fixed_ends
    return u


# --------------------------------------------------------------------------- #
# Step 4 — Burgers' equation:  du/dt + u du/dx = nu d2u/dx2
# --------------------------------------------------------------------------- #
def burgers_analytical():
    """
    Build the analytical solution used in the lesson with SymPy, via the
    Cole-Hopf transformation:

        phi = exp(-(x - 4t)^2 / (4 nu (t+1))) + exp(-(x - 4t - 2 pi)^2 / (4 nu (t+1)))
        u   = -2 nu (dphi/dx) / phi + 4

    Returns a NumPy function ``u(t, x, nu)``.
    """
    import sympy
    x, nu, t = sympy.symbols("x nu t")
    phi = (sympy.exp(-(x - 4 * t) ** 2 / (4 * nu * (t + 1)))
           + sympy.exp(-(x - 4 * t - 2 * sympy.pi) ** 2 / (4 * nu * (t + 1))))
    u = -2 * nu * (phi.diff(x) / phi) + 4
    return sympy.lambdify((t, x, nu), u, modules="numpy")


def burgers_setup(nx=101, nu=0.07):
    """Grid, time step and initial condition from the lesson (periodic on [0, 2 pi])."""
    dx = 2 * np.pi / (nx - 1)
    dt = dx * nu
    x = np.linspace(0, 2 * np.pi, nx)
    ufunc = burgers_analytical()
    u0 = np.asarray([ufunc(0.0, xi, nu) for xi in x], dtype=float)
    return x, u0, dx, dt, ufunc


def burgers(u0, nt, dt, dx, nu):
    """
    Upwind convection + central diffusion, with periodic boundaries
    (node 0 and node -1 are the same physical point):

        u_i^{n+1} = u_i^n - u_i^n dt/dx (u_i^n - u_{i-1}^n)
                    + nu dt/dx^2 (u_{i+1}^n - 2 u_i^n + u_{i-1}^n)
    """
    u = np.asarray(u0, dtype=float).copy()
    a = dt / dx
    b = nu * dt / dx**2
    for _ in range(nt):
        un = u.copy()
        u[1:-1] = (un[1:-1] - un[1:-1] * a * (un[1:-1] - un[:-2])
                   + b * (un[2:] - 2.0 * un[1:-1] + un[:-2]))
        # periodic boundary: the left neighbour of node 0 is node -2
        u[0] = (un[0] - un[0] * a * (un[0] - un[-2])
                + b * (un[1] - 2.0 * un[0] + un[-2]))
        u[-1] = u[0]
    return u
