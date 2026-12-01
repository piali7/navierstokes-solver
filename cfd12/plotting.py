"""Plotting helpers shared by the notebooks and scripts/make_figures.py."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import cm


def plot_1d(x, curves, title, xlabel="x", ylabel="u", ax=None):
    """``curves`` is a list of (array, label, style) tuples."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5), dpi=100)
    for y, label, style in curves:
        ax.plot(x, y, style, label=label, lw=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def surface(x, y, z, title, zlabel="u", ax=None, fig=None, cmap=cm.viridis):
    """3D surface plot of a field z[j, i] on the grid (x, y)."""
    if ax is None:
        fig = plt.figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, z, cmap=cmap, rstride=1, cstride=1,
                    linewidth=0, antialiased=False)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel(zlabel)
    ax.view_init(30, 225)
    return ax


def flow_field(x, y, u, v, p, title, kind="streamplot", ax=None, step=2):
    """Pressure contours with velocity streamlines or arrows on top."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6), dpi=100)
    X, Y = np.meshgrid(x, y)
    cf = ax.contourf(X, Y, p, alpha=0.6, cmap=cm.viridis, levels=30)
    plt.colorbar(cf, ax=ax, label="pressure p")
    ax.contour(X, Y, p, cmap=cm.viridis, levels=15, linewidths=0.6)
    if kind == "streamplot":
        ax.streamplot(X, Y, u, v, color="k", density=1.4, linewidth=0.8)
    else:
        s = slice(None, None, step)
        ax.quiver(X[s, s], Y[s, s], u[s, s], v[s, s])
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    return ax
