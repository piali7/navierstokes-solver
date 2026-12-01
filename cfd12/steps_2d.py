"""
Steps 5-8 of the 12 Steps to Navier-Stokes: two-dimensional model equations.

Array convention (same as CFD Python): ``u[j, i]`` — the first index is the
y-direction (rows), the second index is the x-direction (columns).

Schemes and test cases follow Barba & Forsyth's CFD Python (BSD-3-Clause,
see NOTICE.md).
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Initial conditions
# --------------------------------------------------------------------------- #
def hat_function_2d(nx, ny, lx=2.0, ly=2.0, low=1.0, high=2.0,
                    start=0.5, stop=1.0):
    """
    2D square hat: u = ``high`` on the square [start, stop] x [start, stop],
    ``low`` elsewhere on [0, lx] x [0, ly].

    Returns
    -------
    x, y : 1D grid coordinates
    u    : 2D array of shape (ny, nx)
    """
    x = np.linspace(0, lx, nx)
    y = np.linspace(0, ly, ny)
    dx = lx / (nx - 1)
    dy = ly / (ny - 1)
    u = np.full((ny, nx), low, dtype=float)
    u[int(start / dy):int(stop / dy + 1), int(start / dx):int(stop / dx + 1)] = high
    return x, y, u


def _set_boundary(arr, value):
    arr[0, :] = value
    arr[-1, :] = value
    arr[:, 0] = value
    arr[:, -1] = value


# --------------------------------------------------------------------------- #
# Step 5 — 2D linear convection:  du/dt + c du/dx + c du/dy = 0
# --------------------------------------------------------------------------- #
def linear_convection_2d(u0, nt, dt, dx, dy, c=1.0, boundary=1.0):
    """
    u_{i,j}^{n+1} = u_{i,j}^n - c dt/dx (u_{i,j} - u_{i-1,j})
                              - c dt/dy (u_{i,j} - u_{i,j-1})
    with u = ``boundary`` on all four edges.
    """
    u = np.asarray(u0, dtype=float).copy()
    for _ in range(nt):
        un = u.copy()
        u[1:, 1:] = (un[1:, 1:]
                     - c * dt / dx * (un[1:, 1:] - un[1:, :-1])
                     - c * dt / dy * (un[1:, 1:] - un[:-1, 1:]))
        _set_boundary(u, boundary)
    return u


# --------------------------------------------------------------------------- #
# Step 6 — 2D nonlinear convection (coupled u, v)
#   du/dt + u du/dx + v du/dy = 0
#   dv/dt + u dv/dx + v dv/dy = 0
# --------------------------------------------------------------------------- #
def nonlinear_convection_2d(u0, v0, nt, dt, dx, dy, boundary=1.0):
    """Upwind (backward) differences for both velocity components."""
    u = np.asarray(u0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    for _ in range(nt):
        un = u.copy()
        vn = v.copy()
        u[1:, 1:] = (un[1:, 1:]
                     - un[1:, 1:] * dt / dx * (un[1:, 1:] - un[1:, :-1])
                     - vn[1:, 1:] * dt / dy * (un[1:, 1:] - un[:-1, 1:]))
        v[1:, 1:] = (vn[1:, 1:]
                     - un[1:, 1:] * dt / dx * (vn[1:, 1:] - vn[1:, :-1])
                     - vn[1:, 1:] * dt / dy * (vn[1:, 1:] - vn[:-1, 1:]))
        _set_boundary(u, boundary)
        _set_boundary(v, boundary)
    return u, v


# --------------------------------------------------------------------------- #
# Step 7 — 2D diffusion:  du/dt = nu (d2u/dx2 + d2u/dy2)
# --------------------------------------------------------------------------- #
def diffusion_2d(u0, nt, dt, dx, dy, nu, boundary=1.0):
    """
    FTCS in both directions. Stability requires
    nu dt (1/dx^2 + 1/dy^2) <= 1/2.
    """
    u = np.asarray(u0, dtype=float).copy()
    for _ in range(nt):
        un = u.copy()
        u[1:-1, 1:-1] = (un[1:-1, 1:-1]
                         + nu * dt / dx**2 * (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, :-2])
                         + nu * dt / dy**2 * (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[:-2, 1:-1]))
        _set_boundary(u, boundary)
    return u


# --------------------------------------------------------------------------- #
# Step 8 — 2D Burgers' equation (coupled u, v)
#   du/dt + u du/dx + v du/dy = nu (d2u/dx2 + d2u/dy2)
#   dv/dt + u dv/dx + v dv/dy = nu (d2v/dx2 + d2v/dy2)
# --------------------------------------------------------------------------- #
def burgers_2d(u0, v0, nt, dt, dx, dy, nu, boundary=1.0):
    """Upwind convection + central diffusion for both components."""
    u = np.asarray(u0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    for _ in range(nt):
        un = u.copy()
        vn = v.copy()
        c = (slice(1, -1), slice(1, -1))
        u[c] = (un[c]
                - dt / dx * un[c] * (un[1:-1, 1:-1] - un[1:-1, :-2])
                - dt / dy * vn[c] * (un[1:-1, 1:-1] - un[:-2, 1:-1])
                + nu * dt / dx**2 * (un[1:-1, 2:] - 2 * un[c] + un[1:-1, :-2])
                + nu * dt / dy**2 * (un[2:, 1:-1] - 2 * un[c] + un[:-2, 1:-1]))
        v[c] = (vn[c]
                - dt / dx * un[c] * (vn[1:-1, 1:-1] - vn[1:-1, :-2])
                - dt / dy * vn[c] * (vn[1:-1, 1:-1] - vn[:-2, 1:-1])
                + nu * dt / dx**2 * (vn[1:-1, 2:] - 2 * vn[c] + vn[1:-1, :-2])
                + nu * dt / dy**2 * (vn[2:, 1:-1] - 2 * vn[c] + vn[:-2, 1:-1]))
        _set_boundary(u, boundary)
        _set_boundary(v, boundary)
    return u, v
