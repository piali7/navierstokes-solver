"""
Steps 11-12 of the 12 Steps to Navier-Stokes: the incompressible 2D
Navier-Stokes equations,

    du/dt + u du/dx + v du/dy = -1/rho dp/dx + nu (d2u/dx2 + d2u/dy2) + F
    dv/dt + u dv/dx + v dv/dy = -1/rho dp/dy + nu (d2v/dx2 + d2v/dy2)
    d2p/dx2 + d2p/dy2 = -rho [ (du/dx)^2 + 2 (du/dy)(dv/dx) + (dv/dy)^2 ]
                         + rho/dt (du/dx + dv/dy)

solved with a pressure-Poisson approach on a collocated grid: at every time
step a Poisson equation is relaxed for p (so that the next velocity field is
close to divergence-free), then u and v are advanced explicitly.

Array convention: ``u[j, i]``, j along y (rows), i along x (columns).
Method and test cases follow Barba & Forsyth's CFD Python (BSD-3-Clause,
see NOTICE.md).
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Shared pieces
# --------------------------------------------------------------------------- #
def build_up_b(u, v, rho, dt, dx, dy, periodic_x=False):
    """
    Right-hand side ``b`` of the pressure Poisson equation (central differences).

    With ``periodic_x=True`` the first and last columns are filled using the
    neighbour on the other side of the domain (needed for channel flow).
    """
    b = np.zeros_like(u)

    def rhs(uE, uW, uN, uS, vE, vW, vN, vS):
        dudx = (uE - uW) / (2 * dx)
        dvdy = (vN - vS) / (2 * dy)
        dudy = (uN - uS) / (2 * dy)
        dvdx = (vE - vW) / (2 * dx)
        return rho * ((dudx + dvdy) / dt - dudx**2 - 2 * dudy * dvdx - dvdy**2)

    b[1:-1, 1:-1] = rhs(u[1:-1, 2:], u[1:-1, :-2], u[2:, 1:-1], u[:-2, 1:-1],
                        v[1:-1, 2:], v[1:-1, :-2], v[2:, 1:-1], v[:-2, 1:-1])
    if periodic_x:
        # x = 2 column: east neighbour is column 0
        b[1:-1, -1] = rhs(u[1:-1, 0], u[1:-1, -2], u[2:, -1], u[:-2, -1],
                          v[1:-1, 0], v[1:-1, -2], v[2:, -1], v[:-2, -1])
        # x = 0 column: west neighbour is column -1
        b[1:-1, 0] = rhs(u[1:-1, 1], u[1:-1, -1], u[2:, 0], u[:-2, 0],
                         v[1:-1, 1], v[1:-1, -1], v[2:, 0], v[:-2, 0])
    return b


def pressure_poisson(p, b, dx, dy, nit, periodic_x=False):
    """
    ``nit`` Jacobi sweeps of the pressure Poisson equation.

    Boundary conditions:
        cavity  : dp/dx = 0 at x = 0, 2;  dp/dy = 0 at y = 0;  p = 0 at y = 2
        channel : periodic in x;  dp/dy = 0 at y = 0, 2
    """
    p = p.copy()
    denom = 2 * (dx**2 + dy**2)
    for _ in range(nit):
        pn = p.copy()
        p[1:-1, 1:-1] = (((pn[1:-1, 2:] + pn[1:-1, :-2]) * dy**2
                          + (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx**2) / denom
                         - dx**2 * dy**2 / denom * b[1:-1, 1:-1])
        if periodic_x:
            p[1:-1, -1] = (((pn[1:-1, 0] + pn[1:-1, -2]) * dy**2
                            + (pn[2:, -1] + pn[:-2, -1]) * dx**2) / denom
                           - dx**2 * dy**2 / denom * b[1:-1, -1])
            p[1:-1, 0] = (((pn[1:-1, 1] + pn[1:-1, -1]) * dy**2
                           + (pn[2:, 0] + pn[:-2, 0]) * dx**2) / denom
                          - dx**2 * dy**2 / denom * b[1:-1, 0])
            p[-1, :] = p[-2, :]   # dp/dy = 0 at y = 2
            p[0, :] = p[1, :]     # dp/dy = 0 at y = 0
        else:
            p[:, -1] = p[:, -2]   # dp/dx = 0 at x = 2
            p[0, :] = p[1, :]     # dp/dy = 0 at y = 0
            p[:, 0] = p[:, 1]     # dp/dx = 0 at x = 0
            p[-1, :] = 0.0        # p = 0 at y = 2 (reference pressure)
    return p


def _momentum(un, vn, p, rho, nu, dt, dx, dy, ii, iE, iW, F=0.0):
    """
    Explicit update of u and v at interior rows (j = 1 .. ny-2) and the
    columns selected by ``ii``. ``iE`` / ``iW`` select the east / west
    neighbour columns, so periodic edge columns can reuse the same formula.

    Convection: backward (upwind for positive velocity) differences.
    Pressure gradient and diffusion: central differences.
    """
    jj, jN, jS = slice(1, -1), slice(2, None), slice(None, -2)
    uc, vc = un[jj, ii], vn[jj, ii]
    u_new = (uc
             - uc * dt / dx * (uc - un[jj, iW])
             - vc * dt / dy * (uc - un[jS, ii])
             - dt / (2 * rho * dx) * (p[jj, iE] - p[jj, iW])
             + nu * (dt / dx**2 * (un[jj, iE] - 2 * uc + un[jj, iW])
                     + dt / dy**2 * (un[jN, ii] - 2 * uc + un[jS, ii]))
             + F * dt)
    v_new = (vc
             - uc * dt / dx * (vc - vn[jj, iW])
             - vc * dt / dy * (vc - vn[jS, ii])
             - dt / (2 * rho * dy) * (p[jN, ii] - p[jS, ii])
             + nu * (dt / dx**2 * (vn[jj, iE] - 2 * vc + vn[jj, iW])
                     + dt / dy**2 * (vn[jN, ii] - 2 * vc + vn[jS, ii])))
    return u_new, v_new


# --------------------------------------------------------------------------- #
# Step 11 — lid-driven cavity flow
# --------------------------------------------------------------------------- #
def cavity_flow(nt, u, v, dt, dx, dy, p, rho, nu, nit=50, lid_velocity=1.0):
    """
    Square cavity [0, 2] x [0, 2]; the top lid (y = 2) slides with
    u = ``lid_velocity``; the other three walls are no-slip (u = v = 0).

    Returns
    -------
    u, v, p : ndarrays after ``nt`` time steps
    """
    u = np.asarray(u, dtype=float).copy()
    v = np.asarray(v, dtype=float).copy()
    p = np.asarray(p, dtype=float).copy()
    J = slice(1, -1)
    for _ in range(nt):
        un = u.copy()
        vn = v.copy()
        b = build_up_b(un, vn, rho, dt, dx, dy)
        p = pressure_poisson(p, b, dx, dy, nit)
        u[J, J], v[J, J] = _momentum(un, vn, p, rho, nu, dt, dx, dy,
                                     J, slice(2, None), slice(None, -2))
        u[0, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        u[-1, :] = lid_velocity  # moving lid
        v[0, :] = 0.0
        v[-1, :] = 0.0
        v[:, 0] = 0.0
        v[:, -1] = 0.0
    return u, v, p


# --------------------------------------------------------------------------- #
# Step 12 — channel flow driven by a body force F
# --------------------------------------------------------------------------- #
def channel_flow(u, v, p, dt, dx, dy, rho, nu, F=1.0, nit=50,
                 udiff_target=1e-3, max_steps=100_000):
    """
    Channel on [0, 2] x [0, 2], periodic in x, no-slip walls at y = 0 and y = 2,
    driven by a constant body force F in the x-momentum equation.

    Time-marches until the relative change in total x-momentum between steps,
        udiff = (sum(u) - sum(u_old)) / sum(u),
    drops below ``udiff_target`` (the criterion used in the lesson).

    Returns
    -------
    u, v, p : ndarrays
    stepcount : int, number of time steps taken
    """
    u = np.asarray(u, dtype=float).copy()
    v = np.asarray(v, dtype=float).copy()
    p = np.asarray(p, dtype=float).copy()
    J = slice(1, -1)
    udiff = 1.0
    stepcount = 0
    while udiff > udiff_target and stepcount < max_steps:
        un = u.copy()
        vn = v.copy()
        b = build_up_b(un, vn, rho, dt, dx, dy, periodic_x=True)
        p = pressure_poisson(p, b, dx, dy, nit, periodic_x=True)

        # interior columns
        u[J, J], v[J, J] = _momentum(un, vn, p, rho, nu, dt, dx, dy,
                                     J, slice(2, None), slice(None, -2), F)
        # periodic column x = 2 (east neighbour = column 0)
        u[J, -1], v[J, -1] = _momentum(un, vn, p, rho, nu, dt, dx, dy,
                                       -1, 0, -2, F)
        # periodic column x = 0 (west neighbour = column -1)
        u[J, 0], v[J, 0] = _momentum(un, vn, p, rho, nu, dt, dx, dy,
                                     0, 1, -1, F)

        # no-slip walls
        u[0, :] = 0.0
        u[-1, :] = 0.0
        v[0, :] = 0.0
        v[-1, :] = 0.0

        total = np.sum(u)
        udiff = (total - np.sum(un)) / total if total != 0 else 1.0
        stepcount += 1
    return u, v, p, stepcount


def poiseuille_profile(y, F=1.0, nu=0.1, height=2.0):
    """Steady analytical profile for body-force-driven channel flow: u = F y (h - y) / (2 nu)."""
    return F * y * (height - y) / (2.0 * nu)


def divergence(u, v, dx, dy):
    """Central-difference divergence du/dx + dv/dy at interior nodes."""
    return ((u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
            + (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy))
