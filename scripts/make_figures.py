"""
Run all 12 steps with the lesson parameters and save one overview figure
(figures/overview_12_steps.png) plus individual figures for the README.

    python scripts/make_figures.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cfd12 import elliptic as el                       # noqa: E402
from cfd12 import navier_stokes as ns                  # noqa: E402
from cfd12 import steps_1d as s1                       # noqa: E402
from cfd12 import steps_2d as s2                       # noqa: E402
from cfd12.plotting import flow_field, surface         # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def main():
    fig = plt.figure(figsize=(20, 15), dpi=90)
    k = iter(range(1, 13))

    def ax2d(title):
        a = fig.add_subplot(3, 4, next(k))
        a.set_title(title, fontsize=11)
        a.grid(alpha=0.3)
        return a

    def ax3d():
        return fig.add_subplot(3, 4, next(k), projection="3d")

    # Steps 1-3
    nx = 41; dx = 2 / (nx - 1); x, u0 = s1.hat_function(nx)
    a = ax2d("Step 1 · 1D linear convection")
    a.plot(x, u0, "--", x, s1.linear_convection(u0, 25, 0.025, dx))
    a = ax2d("Step 2 · 1D nonlinear convection")
    a.plot(x, u0, "--", x, s1.nonlinear_convection(u0, 20, 0.025, dx))
    a = ax2d("Step 3 · 1D diffusion")
    a.plot(x, u0, "--", x, s1.diffusion(u0, 20, 0.2 * dx**2 / 0.3, dx, 0.3))

    # Step 4
    xb, ub0, dxb, dtb, uf = s1.burgers_setup()
    a = ax2d("Step 4 · 1D Burgers' (dots: numerical)")
    a.plot(xb, uf(100 * dtb, xb, 0.07), "-", xb, s1.burgers(ub0, 100, dtb, dxb, 0.07), "o", ms=3)

    # Steps 5-8
    n = 81; d = 2 / (n - 1); xx, yy, h = s2.hat_function_2d(n, n)
    surface(xx, yy, s2.linear_convection_2d(h, 100, 0.2 * d, d, d),
            "Step 5 · 2D linear convection", ax=ax3d())
    n = 101; d = 2 / (n - 1); xx, yy, h = s2.hat_function_2d(n, n)
    surface(xx, yy, s2.nonlinear_convection_2d(h, h, 80, 0.2 * d, d, d)[0],
            "Step 6 · 2D nonlinear convection", ax=ax3d())
    n = 31; d = 2 / (n - 1); xx, yy, h = s2.hat_function_2d(n, n)
    surface(xx, yy, s2.diffusion_2d(h, 10, 0.25 * d * d / 0.05, d, d, 0.05),
            "Step 7 · 2D diffusion", ax=ax3d())
    n = 41; d = 2 / (n - 1); xx, yy, h = s2.hat_function_2d(n, n)
    surface(xx, yy, s2.burgers_2d(h, h, 120, 0.0009 * d * d / 0.01, d, d, 0.01)[0],
            "Step 8 · 2D Burgers'", ax=ax3d())

    # Steps 9-10
    n = 31; xl, yl = np.linspace(0, 2, n), np.linspace(0, 1, n)
    p, _ = el.laplace_2d(np.zeros((n, n)), yl, 2 / (n - 1), 1 / (n - 1))
    surface(xl, yl, p, "Step 9 · Laplace", zlabel="p", ax=ax3d())
    n = 50; xp, yp = np.linspace(0, 2, n), np.linspace(0, 1, n)
    p, _ = el.poisson_2d(np.zeros((n, n)), el.poisson_lesson_source(n, n),
                         2 / (n - 1), 1 / (n - 1))
    surface(xp, yp, p, "Step 10 · Poisson", zlabel="p", ax=ax3d())

    # Steps 11-12
    n = 41; d = 2 / (n - 1); xs = np.linspace(0, 2, n); z = np.zeros((n, n))
    u, v, pc = ns.cavity_flow(700, z, z, 0.001, d, d, z, 1.0, 0.1)
    flow_field(xs, xs, u, v, pc, "Step 11 · Cavity flow", ax=fig.add_subplot(3, 4, next(k)))
    uc, vc, _, _ = ns.channel_flow(z, z, np.ones((n, n)), 0.01, d, d, 1.0, 0.1, udiff_target=1e-7)
    a = ax2d("Step 12 · Channel flow vs Poiseuille")
    a.plot(ns.poiseuille_profile(xs), xs, "-", label="analytical")
    a.plot(uc[:, 0], xs, "o", ms=3, label="numerical")
    a.set_xlabel("u"); a.set_ylabel("y"); a.legend()

    fig.suptitle("12 Steps to Navier-Stokes — following L. A. Barba's CFD Python", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG / "overview_12_steps.png", bbox_inches="tight")
    plt.close(fig)

    # Separate hero figures
    f, a = plt.subplots(figsize=(7, 6), dpi=110)
    flow_field(xs, xs, u, v, pc, "Lid-driven cavity flow (Re = 20, t = 0.7)", ax=a)
    f.savefig(FIG / "cavity_flow.png", bbox_inches="tight"); plt.close(f)

    print("figures written to", FIG.relative_to(ROOT))


if __name__ == "__main__":
    main()
