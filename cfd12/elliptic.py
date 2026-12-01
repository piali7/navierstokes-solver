"""
Steps 9-10 of the 12 Steps to Navier-Stokes: elliptic equations solved by
Jacobi iteration ("pseudo-time" relaxation).

Array convention: ``p[j, i]`` with j along y (rows) and i along x (columns).
Test cases follow Barba & Forsyth's CFD Python (BSD-3-Clause, see NOTICE.md).
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Step 9 — Laplace equation:  d2p/dx2 + d2p/dy2 = 0
# --------------------------------------------------------------------------- #
def laplace_bc(p, y):
    """
    Boundary conditions of the lesson on [0, 2] x [0, 1]:
        p = 0 at x = 0,   p = y at x = 2,   dp/dy = 0 at y = 0 and y = 1.
    """
    p[:, 0] = 0.0
    p[:, -1] = y
    p[0, :] = p[1, :]
    p[-1, :] = p[-2, :]
    return p


def laplace_2d(p0, y, dx, dy, l1norm_target=1e-4, max_iter=100_000):
    """
    Jacobi iteration of the five-point Laplacian:

        p_{i,j} = [dy^2 (p_{i+1,j} + p_{i-1,j}) + dx^2 (p_{i,j+1} + p_{i,j-1})]
                  / (2 (dx^2 + dy^2))

    Iterates until the relative L1 change between sweeps is below
    ``l1norm_target``.

    Returns
    -------
    p : ndarray, converged solution
    n_iter : int, number of sweeps performed
    """
    p = np.asarray(p0, dtype=float).copy()
    laplace_bc(p, y)
    denom = 2.0 * (dx**2 + dy**2)
    for n_iter in range(1, max_iter + 1):
        pn = p.copy()
        p[1:-1, 1:-1] = (dy**2 * (pn[1:-1, 2:] + pn[1:-1, :-2])
                         + dx**2 * (pn[2:, 1:-1] + pn[:-2, 1:-1])) / denom
        laplace_bc(p, y)
        l1norm = np.sum(np.abs(p) - np.abs(pn)) / np.sum(np.abs(pn))
        if abs(l1norm) < l1norm_target:
            break
    return p, n_iter


def laplace_analytical(x, y, n_terms=100):
    """
    Fourier-series solution of the Step 9 problem (given in the lesson):

        p(x, y) = x/4 - 4 sum_{n odd} sinh(n pi x) cos(n pi y)
                                      / ((n pi)^2 sinh(2 pi n))
    """
    X, Y = np.meshgrid(x, y)
    p = X / 4.0
    for n in range(1, 2 * n_terms, 2):
        k = n * np.pi
        # sinh(kX)/sinh(2k) written with exponentials to avoid overflow
        ratio = np.exp(k * (X - 2.0)) * (1 - np.exp(-2 * k * X)) / (1 - np.exp(-4 * k))
        p -= 4.0 * ratio * np.cos(k * Y) / k**2
    return p


# --------------------------------------------------------------------------- #
# Step 10 — Poisson equation:  d2p/dx2 + d2p/dy2 = b
# --------------------------------------------------------------------------- #
def poisson_2d(p0, b, dx, dy, nt=100, l1norm_target=None):
    """
    Jacobi iteration with a source term and p = 0 on all boundaries:

        p_{i,j} = [dy^2 (p_{i+1,j} + p_{i-1,j}) + dx^2 (p_{i,j+1} + p_{i,j-1})
                   - b_{i,j} dx^2 dy^2] / (2 (dx^2 + dy^2))

    The lesson runs a fixed number of sweeps (``nt``). Pass ``l1norm_target`` to
    keep going until the solution stops changing instead.

    Returns
    -------
    p : ndarray
    n_iter : int
    """
    p = np.asarray(p0, dtype=float).copy()
    denom = 2.0 * (dx**2 + dy**2)
    max_iter = nt if l1norm_target is None else 1_000_000
    for n_iter in range(1, max_iter + 1):
        pn = p.copy()
        p[1:-1, 1:-1] = ((dy**2 * (pn[1:-1, 2:] + pn[1:-1, :-2])
                          + dx**2 * (pn[2:, 1:-1] + pn[:-2, 1:-1])
                          - b[1:-1, 1:-1] * dx**2 * dy**2) / denom)
        p[0, :] = p[-1, :] = p[:, 0] = p[:, -1] = 0.0
        if l1norm_target is not None:
            norm = np.sum(np.abs(pn))
            if norm > 0 and np.sum(np.abs(p - pn)) / np.sum(np.abs(p)) < l1norm_target:
                break
    return p, n_iter


def poisson_lesson_source(nx, ny):
    """Two point sources of the lesson: +100 at (nx/4, ny/4), -100 at (3nx/4, 3ny/4)."""
    b = np.zeros((ny, nx))
    b[int(ny / 4), int(nx / 4)] = 100.0
    b[int(3 * ny / 4), int(3 * nx / 4)] = -100.0
    return b
