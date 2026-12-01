"""
Generate (and optionally execute) the twelve step-by-step notebooks in
notebooks/ from the definitions below.

    python tools/build_notebooks.py            # write + execute
    python tools/build_notebooks.py --no-exec  # write only

The notebooks follow the sequence of Lorena A. Barba's "12 Steps to
Navier-Stokes" (CFD Python, https://github.com/barbagroup/CFDPython).
The explanatory text here is written for this repository; the physics,
parameters and schemes follow the original lessons. See NOTICE.md.
"""

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

CREDIT = (
    "> *Part of a study implementation of **Prof. Lorena A. Barba's "
    "[12 Steps to Navier-Stokes](https://github.com/barbagroup/CFDPython)** "
    "(CFD Python, Barba & Forsyth, 2018, "
    "[doi:10.21105/jose.00021](https://doi.org/10.21105/jose.00021)). "
    "Equations, test cases and schemes follow the original lesson "
    "(code BSD-3-Clause, text CC BY 4.0); this notebook's wording and the "
    "`cfd12` implementation are by Piali Sarkar. See the repository README.*"
)

SETUP = """\
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # make `cfd12` importable

import numpy as np
from matplotlib import pyplot as plt
%matplotlib inline"""

STEPS = []


def step(fname, title, cells):
    STEPS.append((fname, title, cells))


md = new_markdown_cell
code = new_code_cell

# --------------------------------------------------------------------------- 1
step("01_linear_convection_1d.ipynb", "Step 1 — 1D linear convection", [
    md(r"""The simplest equation that moves something: a wave $u(x,t)$ carried along at a constant speed $c$ without changing shape.

$$\frac{\partial u}{\partial t} + c\,\frac{\partial u}{\partial x} = 0$$

**Discretisation.** Forward difference in time, backward difference in space (the *upwind* side, since $c>0$):

$$u_i^{n+1} = u_i^n - c\,\frac{\Delta t}{\Delta x}\left(u_i^n - u_{i-1}^n\right)$$

The number $\sigma = c\,\Delta t/\Delta x$ is the **CFL number**. The scheme is stable only for $\sigma \le 1$.

**Test case (as in the lesson):** domain $[0, 2]$, 41 nodes, $u=2$ for $0.5 \le x \le 1$ and $u=1$ elsewhere, 25 steps of $\Delta t = 0.025$."""),
    code(SETUP + "\nfrom cfd12 import steps_1d as s1\nfrom cfd12.plotting import plot_1d"),
    code("""\
nx, nt, dt, c = 41, 25, 0.025, 1.0
dx = 2 / (nx - 1)
x, u0 = s1.hat_function(nx)
u = s1.linear_convection(u0, nt, dt, dx, c)
print(f"CFL = {c*dt/dx:.2f}")
plot_1d(x, [(u0, 'initial', '--'), (u, f'after {nt} steps', '-')],
        '1D linear convection');"""),
    md(r"""**What to notice.** The hat moved right by $c\,t = 0.625$ but its corners got rounded off. The PDE has no diffusion in it — the smoothing is *numerical diffusion* from the first-order upwind scheme.

**Grid convergence and stability.** Below, the same physical problem is run with more nodes. With a fixed $\Delta t$ the CFL number grows as $\Delta x$ shrinks, and once it passes 1 the solution blows up. Scaling $\Delta t$ with $\Delta x$ keeps the scheme stable."""),
    code("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for nx_ in (41, 61, 81):
    dx_ = 2 / (nx_ - 1)
    x_, u0_ = s1.hat_function(nx_)
    axes[0].plot(x_, s1.linear_convection(u0_, 20, 0.5 * dx_, dx_), label=f'nx={nx_}, CFL=0.5')
axes[0].set_title('dt scaled with dx: stable, sharper with more nodes'); axes[0].legend()
nx_ = 85; dx_ = 2 / (nx_ - 1); x_, u0_ = s1.hat_function(nx_)
axes[1].plot(x_, s1.linear_convection(u0_, 25, 0.025, dx_), 'r')
axes[1].set_title(f'nx={nx_}, fixed dt=0.025 → CFL={0.025/dx_:.2f} > 1: unstable')
plt.tight_layout()"""),
])

# --------------------------------------------------------------------------- 2
step("02_nonlinear_convection_1d.ipynb", "Step 2 — 1D nonlinear convection", [
    md(r"""Replace the constant speed $c$ with the solution itself. This is the inviscid Burgers' equation:

$$\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = 0$$

$$u_i^{n+1} = u_i^n - u_i^n\,\frac{\Delta t}{\Delta x}\left(u_i^n - u_{i-1}^n\right)$$

Parts of the wave where $u$ is large travel faster than parts where $u$ is small, so the back of the hat catches up with the front."""),
    code(SETUP + "\nfrom cfd12 import steps_1d as s1\nfrom cfd12.plotting import plot_1d"),
    code("""\
nx, nt, dt = 41, 20, 0.025
dx = 2 / (nx - 1)
x, u0 = s1.hat_function(nx)
u_lin = s1.linear_convection(u0, nt, dt, dx, c=1.0)
u_nl = s1.nonlinear_convection(u0, nt, dt, dx)
plot_1d(x, [(u0, 'initial', '--'), (u_lin, 'linear (c = 1)', ':'),
            (u_nl, 'nonlinear', '-')], '1D nonlinear convection');"""),
    md(r"""**What to notice.** The nonlinear wave has turned into a ramp with a steep front, the start of a *shock*. Its top travels at $u=2$, twice as fast as the linear wave. Upwind differencing keeps the front from oscillating, but numerical diffusion still smears it over a few cells."""),
])

# --------------------------------------------------------------------------- 3
step("03_diffusion_1d.ipynb", "Step 3 — 1D diffusion (heat equation)", [
    md(r"""$$\frac{\partial u}{\partial t} = \nu\,\frac{\partial^2 u}{\partial x^2}$$

A second derivative needs a **central difference**:

$$u_i^{n+1} = u_i^n + \frac{\nu\,\Delta t}{\Delta x^2}\left(u_{i+1}^n - 2u_i^n + u_{i-1}^n\right)$$

This is FTCS (forward-time, centred-space). It is stable for $\sigma = \nu\,\Delta t/\Delta x^2 \le 1/2$, so the lesson picks $\Delta t = \sigma\,\Delta x^2/\nu$ with $\sigma = 0.2$.

With $u$ read as temperature and $\nu$ as thermal diffusivity $\alpha$, this is 1D heat conduction. That was the starting point of this repository (`00_heat_equation_1d_original.ipynb`)."""),
    code(SETUP + "\nfrom cfd12 import steps_1d as s1\nfrom cfd12.plotting import plot_1d"),
    code("""\
nx, nt, nu, sigma = 41, 20, 0.3, 0.2
dx = 2 / (nx - 1)
dt = sigma * dx**2 / nu
x, u0 = s1.hat_function(nx)
u_free = s1.diffusion(u0, nt, dt, dx, nu)                         # ends keep initial value
u_cold = s1.diffusion(u0, nt, dt, dx, nu, fixed_ends=(0.0, 0.0))  # ends held at 0
plot_1d(x, [(u0, 'initial', '--'), (u_free, 'ends fixed at initial value (lesson)', '-'),
            (u_cold, 'ends held at 0 (cold walls)', '-')], '1D diffusion');"""),
    md(r"""**Validation against an exact solution.** With $u=0$ at both ends, the mode $u_0 = \sin(\pi x/L)$ keeps its shape and decays as $e^{-\nu(\pi/L)^2 t}$."""),
    code("""\
L, nx = 2.0, 101
dx = L / (nx - 1); dt = 0.2 * dx**2 / nu; nt = 500
x = np.linspace(0, L, nx)
u0 = np.sin(np.pi * x / L)
u = s1.diffusion(u0, nt, dt, dx, nu, fixed_ends=(0, 0))
exact = u0 * np.exp(-nu * (np.pi / L)**2 * nt * dt)
print(f"max |error| = {np.abs(u - exact).max():.2e}")
plot_1d(x, [(u0, 'initial', '--'), (exact, 'exact', '-'), (u, 'FTCS', 'o')],
        f'Sine-mode decay, t = {nt*dt:.2f}');"""),
])

# --------------------------------------------------------------------------- 4
step("04_burgers_1d.ipynb", "Step 4 — 1D Burgers' equation", [
    md(r"""Convection and diffusion together:

$$\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = \nu\,\frac{\partial^2 u}{\partial x^2}$$

$$u_i^{n+1} = u_i^n - u_i^n\frac{\Delta t}{\Delta x}(u_i^n - u_{i-1}^n) + \frac{\nu\Delta t}{\Delta x^2}(u_{i+1}^n - 2u_i^n + u_{i-1}^n)$$

**Exact solution.** The Cole–Hopf transformation turns Burgers' equation into the heat equation, which gives an exact solution. The lesson builds it with SymPy:

$$\phi = e^{-\frac{(x-4t)^2}{4\nu(t+1)}} + e^{-\frac{(x-4t-2\pi)^2}{4\nu(t+1)}}, \qquad u = -\frac{2\nu}{\phi}\frac{\partial\phi}{\partial x} + 4$$

The domain is $[0, 2\pi]$ with **periodic** boundaries: the left neighbour of the first node is the second-to-last node."""),
    code(SETUP + "\nfrom cfd12 import steps_1d as s1\nfrom cfd12.plotting import plot_1d"),
    code("""\
import sympy
sympy.init_printing()
x_s, nu_s, t_s = sympy.symbols('x nu t')
phi = (sympy.exp(-(x_s - 4*t_s)**2 / (4*nu_s*(t_s + 1)))
       + sympy.exp(-(x_s - 4*t_s - 2*sympy.pi)**2 / (4*nu_s*(t_s + 1))))
sympy.simplify(-2*nu_s*phi.diff(x_s)/phi + 4)"""),
    code("""\
nx, nt, nu = 101, 100, 0.07
x, u0, dx, dt, u_exact = s1.burgers_setup(nx, nu)
u = s1.burgers(u0, nt, dt, dx, nu)
ua = u_exact(nt * dt, x, nu)
print(f"mean |error| = {np.mean(np.abs(u - ua)):.3f}")
plot_1d(x, [(u0, 'initial', '--'), (u, 'computed', 'o'), (ua, 'analytical', '-')],
        f"1D Burgers' equation, t = {nt*dt:.3f}");"""),
    md(r"""**What to notice.** The sawtooth travels right and wraps through the periodic boundary. Diffusion keeps the front from becoming a true discontinuity. The computed front sits slightly behind the exact one and is a little smoother, because first-order upwinding adds numerical diffusion on top of the physical $\nu$."""),
])

# --------------------------------------------------------------------------- 5
step("05_linear_convection_2d.ipynb", "Step 5 — 2D linear convection", [
    md(r"""$$\frac{\partial u}{\partial t} + c\frac{\partial u}{\partial x} + c\frac{\partial u}{\partial y} = 0$$

$$u_{i,j}^{n+1} = u_{i,j}^n - c\frac{\Delta t}{\Delta x}(u_{i,j}^n - u_{i-1,j}^n) - c\frac{\Delta t}{\Delta y}(u_{i,j}^n - u_{i,j-1}^n)$$

**Array convention:** `u[j, i]`. The first index is $y$ (rows) and the second is $x$ (columns). This matches `numpy.meshgrid` and makes plotting easy.

Test case: $[0,2]^2$, 81×81 nodes, a square hat $u = 2$ on $[0.5, 1]^2$, $u=1$ on the boundaries, $\sigma = 0.2$, 100 steps."""),
    code(SETUP + "\nfrom cfd12 import steps_2d as s2\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 81
nt, c, sigma = 100, 1.0, 0.2
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
dt = sigma * dx
x, y, u0 = s2.hat_function_2d(nx, ny)
u = s2.linear_convection_2d(u0, nt, dt, dx, dy, c)
fig = plt.figure(figsize=(14, 5))
surface(x, y, u0, 'initial', ax=fig.add_subplot(121, projection='3d'))
surface(x, y, u, f'after {nt} steps', ax=fig.add_subplot(122, projection='3d'));"""),
    md(r"""The block moves diagonally, by $c\,t$ in both $x$ and $y$, and its edges smear from numerical diffusion, just like in 1D."""),
])

# --------------------------------------------------------------------------- 6
step("06_nonlinear_convection_2d.ipynb", "Step 6 — 2D nonlinear convection", [
    md(r"""Two coupled equations for the velocity components $u$ and $v$:

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = 0, \qquad
\frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} = 0$$

Both use upwind differences, and each equation uses the old values of *both* fields ($u^n$, $v^n$)."""),
    code(SETUP + "\nfrom cfd12 import steps_2d as s2\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 101
nt, sigma = 80, 0.2
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
dt = sigma * dx
x, y, u0 = s2.hat_function_2d(nx, ny)
u, v = s2.nonlinear_convection_2d(u0, u0.copy(), nt, dt, dx, dy)
fig = plt.figure(figsize=(14, 5))
surface(x, y, u0, 'initial u (= v)', ax=fig.add_subplot(121, projection='3d'))
surface(x, y, u, f'u after {nt} steps', ax=fig.add_subplot(122, projection='3d'));"""),
    md(r"""Like in 1D, the top of the block runs ahead of its base, so the leading faces steepen while the trailing faces stretch into ramps."""),
])

# --------------------------------------------------------------------------- 7
step("07_diffusion_2d.ipynb", "Step 7 — 2D diffusion", [
    md(r"""$$\frac{\partial u}{\partial t} = \nu\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right)$$

$$u_{i,j}^{n+1} = u_{i,j}^n + \frac{\nu\Delta t}{\Delta x^2}(u_{i+1,j} - 2u_{i,j} + u_{i-1,j}) + \frac{\nu\Delta t}{\Delta y^2}(u_{i,j+1} - 2u_{i,j} + u_{i,j-1})$$

Stable when $\nu\,\Delta t\,(1/\Delta x^2 + 1/\Delta y^2) \le 1/2$. The lesson uses $\Delta t = 0.25\,\Delta x\,\Delta y/\nu$."""),
    code(SETUP + "\nfrom cfd12 import steps_2d as s2\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 31
nu, sigma = 0.05, 0.25
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
dt = sigma * dx * dy / nu
x, y, u0 = s2.hat_function_2d(nx, ny)
fig = plt.figure(figsize=(16, 4.5))
for k, nt in enumerate((0, 10, 14, 50)):
    u = s2.diffusion_2d(u0, nt, dt, dx, dy, nu)
    surface(x, y, u, f'nt = {nt}', ax=fig.add_subplot(1, 4, k + 1, projection='3d'))
plt.tight_layout()"""),
    md(r"""The block spreads out and flattens towards the boundary value $u = 1$. Diffusion moves the same way in every direction, so the field becomes round."""),
])

# --------------------------------------------------------------------------- 8
step("08_burgers_2d.ipynb", "Step 8 — 2D Burgers' equation", [
    md(r"""Nonlinear convection plus diffusion for both velocity components:

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = \nu\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right)$$
$$\frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} = \nu\left(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}\right)$$

These are the momentum equations of Navier–Stokes **without the pressure term**. Steps 9–10 build the tools for pressure."""),
    code(SETUP + "\nfrom cfd12 import steps_2d as s2\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 41
nt, sigma, nu = 120, 0.0009, 0.01
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
dt = sigma * dx * dy / nu
x, y, u0 = s2.hat_function_2d(nx, ny)
u, v = s2.burgers_2d(u0, u0.copy(), nt, dt, dx, dy, nu)
fig = plt.figure(figsize=(14, 5))
surface(x, y, u, 'u', ax=fig.add_subplot(121, projection='3d'))
surface(x, y, v, 'v', ax=fig.add_subplot(122, projection='3d'));"""),
])

# --------------------------------------------------------------------------- 9
step("09_laplace_2d.ipynb", "Step 9 — 2D Laplace equation", [
    md(r"""$$\frac{\partial^2 p}{\partial x^2} + \frac{\partial^2 p}{\partial y^2} = 0$$

There is no time derivative here. The solution is the **steady state** fixed by the boundary conditions. One way to find it is to iterate the five-point formula (Jacobi iteration) until the field stops changing:

$$p_{i,j}^{k+1} = \frac{\Delta y^2\,(p_{i+1,j}^k + p_{i-1,j}^k) + \Delta x^2\,(p_{i,j+1}^k + p_{i,j-1}^k)}{2(\Delta x^2 + \Delta y^2)}$$

**Lesson problem:** domain $[0,2]\times[0,1]$, $p=0$ at $x=0$, $p=y$ at $x=2$, $\partial p/\partial y = 0$ at $y=0,1$. Iterate until the relative L1 change is below $10^{-4}$.

**Analytical solution** (Fourier series):
$$p(x,y) = \frac{x}{4} - 4\sum_{n\ \mathrm{odd}}\frac{\sinh(n\pi x)\cos(n\pi y)}{(n\pi)^2\sinh(2\pi n)}$$"""),
    code(SETUP + "\nfrom cfd12 import elliptic as el\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 31
dx, dy = 2 / (nx - 1), 1 / (ny - 1)
x, y = np.linspace(0, 2, nx), np.linspace(0, 1, ny)
p, iters = el.laplace_2d(np.zeros((ny, nx)), y, dx, dy, l1norm_target=1e-4)
pa = el.laplace_analytical(x, y)
print(f"converged in {iters} Jacobi sweeps, max |p - p_exact| = {np.abs(p - pa).max():.3f}")
fig = plt.figure(figsize=(14, 5))
surface(x, y, p, 'numerical', zlabel='p', ax=fig.add_subplot(121, projection='3d'))
surface(x, y, pa, 'analytical', zlabel='p', ax=fig.add_subplot(122, projection='3d'));"""),
    md(r"""**Notes.**
* Jacobi iteration is slow: the number of sweeps grows roughly with the square of the number of nodes per side. Gauss–Seidel, SOR, conjugate gradients or multigrid converge much faster (see *Further work* in the README).
* Most of the remaining error comes from the first-order Neumann condition $p_{0} = p_{1}$ at $y = 0, 1$, so it shrinks only linearly as the grid is refined."""),
    code("""\
for n in (21, 31, 61):
    x_, y_ = np.linspace(0, 2, n), np.linspace(0, 1, n)
    p_, it = el.laplace_2d(np.zeros((n, n)), y_, 2/(n-1), 1/(n-1), l1norm_target=1e-7)
    print(f"{n:3d} nodes/side: {it:6d} sweeps, max error = {np.abs(p_ - el.laplace_analytical(x_, y_)).max():.4f}")"""),
])

# --------------------------------------------------------------------------- 10
step("10_poisson_2d.ipynb", "Step 10 — 2D Poisson equation", [
    md(r"""$$\frac{\partial^2 p}{\partial x^2} + \frac{\partial^2 p}{\partial y^2} = b$$

$$p_{i,j} = \frac{\Delta y^2(p_{i+1,j} + p_{i-1,j}) + \Delta x^2(p_{i,j+1} + p_{i,j-1}) - b_{i,j}\,\Delta x^2\Delta y^2}{2(\Delta x^2 + \Delta y^2)}$$

In incompressible flow, a Poisson equation is what links the pressure to the velocity field. Step 11 solves one at every time step.

**Lesson problem:** $[0,2]\times[0,1]$, 50×50 nodes, $p=0$ on all walls, two point sources $b=+100$ and $b=-100$, 100 sweeps."""),
    code(SETUP + "\nfrom cfd12 import elliptic as el\nfrom cfd12.plotting import surface"),
    code("""\
nx = ny = 50
dx, dy = 2 / (nx - 1), 1 / (ny - 1)
x, y = np.linspace(0, 2, nx), np.linspace(0, 1, ny)
b = el.poisson_lesson_source(nx, ny)
p, _ = el.poisson_2d(np.zeros((ny, nx)), b, dx, dy, nt=100)
surface(x, y, p, 'Poisson equation, two point sources', zlabel='p');"""),
    md(r"""**Validation with a manufactured solution.** Choose $p = \sin\pi x\,\sin\pi y$ on the unit square. Then $b = -2\pi^2\sin\pi x\sin\pi y$. When $h$ is halved, the error should drop by about 4 (second-order accuracy)."""),
    code("""\
prev = None
for n in (11, 21, 41):
    xs = np.linspace(0, 1, n); X, Y = np.meshgrid(xs, xs); h = 1 / (n - 1)
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    p, it = el.poisson_2d(np.zeros((n, n)), -2 * np.pi**2 * exact, h, h, l1norm_target=1e-10)
    err = np.abs(p - exact).max()
    print(f"h = {h:.4f}: max error = {err:.2e}" + (f", ratio = {prev/err:.2f}" if prev else ""))
    prev = err"""),
])

# --------------------------------------------------------------------------- 11
step("11_cavity_flow.ipynb", "Step 11 — Lid-driven cavity flow (Navier-Stokes)", [
    md(r"""Now the full incompressible Navier–Stokes equations in 2D:

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = -\frac{1}{\rho}\frac{\partial p}{\partial x} + \nu\nabla^2 u$$
$$\frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} = -\frac{1}{\rho}\frac{\partial p}{\partial y} + \nu\nabla^2 v$$

Incompressibility, $\nabla\cdot\mathbf{u} = 0$, has no time derivative. Pressure is the quantity that keeps it true. Taking the divergence of the momentum equations gives a **pressure Poisson equation**:

$$\nabla^2 p = \rho\left[\frac{1}{\Delta t}\left(\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}\right) - \left(\frac{\partial u}{\partial x}\right)^2 - 2\frac{\partial u}{\partial y}\frac{\partial v}{\partial x} - \left(\frac{\partial v}{\partial y}\right)^2\right]$$

The $1/\Delta t$ term pushes the next velocity field back towards zero divergence.

**Each time step:**
1. Build $b$ (the right-hand side above) from $u^n, v^n$.
2. Relax the Poisson equation for $p$ (`nit = 50` Jacobi sweeps, with $\partial p/\partial n = 0$ on three walls and $p=0$ on the lid).
3. Advance $u$ and $v$ explicitly (upwind convection, central pressure gradient and diffusion).
4. Apply the wall conditions: no-slip on three sides, $u = 1$ on the lid at $y = 2$.

Parameters from the lesson: $[0,2]^2$, 41×41 nodes, $\rho = 1$, $\nu = 0.1$, $\Delta t = 0.001$. With lid speed 1 and side 2, the Reynolds number is $Re = UL/\nu = 20$."""),
    code(SETUP + "\nfrom cfd12 import navier_stokes as ns\nfrom cfd12.plotting import flow_field"),
    code("""\
nx = ny = 41
nit, rho, nu, dt = 50, 1.0, 0.1, 0.001
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
x, y = np.linspace(0, 2, nx), np.linspace(0, 2, ny)
z = np.zeros((ny, nx))

u, v, p = ns.cavity_flow(700, z, z, dt, dx, dy, z, rho, nu, nit)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
flow_field(x, y, u, v, p, 'Cavity flow, t = 0.7 (quiver)', kind='quiver', ax=axes[0])
flow_field(x, y, u, v, p, 'Cavity flow, t = 0.7 (streamlines)', ax=axes[1])
plt.tight_layout()"""),
    md(r"""**What to notice.** The lid drags fluid to the right. It hits the right wall, turns down, and comes back along the bottom, forming one large clockwise vortex. Pressure is high in the top-right corner, where the flow runs into the wall, and low in the top-left corner, where it is pulled away.

**Checks.** The return flow under the vortex shows up as negative $u$ on the vertical centreline. Away from the singular lid corners, the velocity divergence is small."""),
    code("""\
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(u[:, nx // 2], y); ax.axvline(0, color='k', lw=0.5)
ax.set_xlabel('u on x = 1'); ax.set_ylabel('y'); ax.set_title('Centreline velocity')
div = ns.divergence(u, v, dx, dy)
print(f"max |div u| (interior, away from lid corners) = {np.abs(div[5:-5, 5:-5]).max():.3e}")"""),
])

# --------------------------------------------------------------------------- 12
step("12_channel_flow.ipynb", "Step 12 — Channel flow (Navier-Stokes)", [
    md(r"""The last step uses the same pressure-Poisson Navier–Stokes solver, with three changes:

* a constant body force $F$ in the $x$-momentum equation, which drives the flow (like a pressure gradient along a pipe);
* **periodic** boundaries in $x$, so fluid leaving at $x = 2$ comes back in at $x = 0$;
* no-slip walls at $y = 0$ and $y = 2$, with $\partial p/\partial y = 0$ there.

$$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = -\frac{1}{\rho}\frac{\partial p}{\partial x} + \nu\nabla^2 u + F$$

The lesson time-marches until the relative change in total $x$-momentum per step drops below $10^{-3}$. Parameters: 41×41, $\rho = 1$, $\nu = 0.1$, $F = 1$, $\Delta t = 0.01$."""),
    code(SETUP + "\nfrom cfd12 import navier_stokes as ns\nfrom cfd12.plotting import flow_field, plot_1d"),
    code("""\
nx = ny = 41
nit, rho, nu, F, dt = 50, 1.0, 0.1, 1.0, 0.01
dx, dy = 2 / (nx - 1), 2 / (ny - 1)
x, y = np.linspace(0, 2, nx), np.linspace(0, 2, ny)
z = np.zeros((ny, nx))

u, v, p, steps = ns.channel_flow(z, z, np.ones((ny, nx)), dt, dx, dy, rho, nu, F, nit)
print(f"lesson stopping criterion reached after {steps} steps (t = {steps*dt:.2f})")
fig, ax = plt.subplots(figsize=(11, 6))
s = slice(None, None, 3)
X, Y = np.meshgrid(x, y)
ax.quiver(X[s, s], Y[s, s], u[s, s], v[s, s])
ax.set_title('Channel flow (velocity vectors)'); ax.set_xlabel('x'); ax.set_ylabel('y');"""),
    md(r"""**Validation.** Once fully developed, this flow has an exact solution: plane Poiseuille flow, $u(y) = \frac{F}{2\nu}\,y\,(h - y)$, with peak velocity $F h^2/(8\nu) = 5$.

The lesson's $10^{-3}$ stopping criterion halts the run while the flow is still accelerating. Marching to a tighter tolerance shows the solver converging to the exact parabola."""),
    code("""\
u_ss, _, _, steps_ss = ns.channel_flow(z, z, np.ones((ny, nx)), dt, dx, dy, rho, nu, F, nit,
                                       udiff_target=1e-7)
exact = ns.poiseuille_profile(y, F, nu)
print(f"steady state after {steps_ss} steps, max |u - u_exact| = {np.abs(u_ss[:, 0] - exact).max():.2e}")
plot_1d(y, [(exact, 'analytical (Poiseuille)', '-'),
            (u[:, 0], f'lesson stop ({steps} steps)', '--'),
            (u_ss[:, 0], f'steady ({steps_ss} steps)', 'o')],
        'Velocity profile across the channel', xlabel='y', ylabel='u');"""),
    md(r"""## That's all 12 steps

Starting from one line of linear convection, the same few building blocks (forward Euler in time, upwind differences for convection, central differences for diffusion and pressure, Jacobi iteration for elliptic equations) add up to a working incompressible Navier–Stokes solver. It reproduces an exact solution of the full equations.

See the README's *Further work* section for natural next steps."""),
])


def build(execute=True):
    NB_DIR.mkdir(exist_ok=True)
    written = []
    for fname, title, cells in STEPS:
        nb = new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        nb.cells = [md(f"# {title}\n\n{CREDIT}")] + cells
        path = NB_DIR / fname
        if execute:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=600, kernel_name="python3",
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbformat.write(nb, path)
        written.append(path)
        print("wrote", path.relative_to(ROOT))
    return written


if __name__ == "__main__":
    build(execute="--no-exec" not in sys.argv)
