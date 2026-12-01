# Navier-Stokes Solver — the 12 Steps to Navier-Stokes in Python

[![tests](https://github.com/piali7/navier-stokes-solver/actions/workflows/tests.yml/badge.svg)](https://github.com/piali7/navier-stokes-solver/actions/workflows/tests.yml)

A finite-difference CFD solver built up one equation at a time, from 1D linear convection to the full 2D incompressible Navier-Stokes equations. It follows **Prof. Lorena A. Barba's *12 Steps to Navier-Stokes*** course.

![Overview of all 12 steps](figures/overview_12_steps.png)

---

> ### 📚 Credit: this work is based on Lorena A. Barba's CFD Python
>
> This project follows, and is derived from, **[CFD Python: the 12 steps to Navier-Stokes equations](https://github.com/barbagroup/CFDPython)** by **Lorena A. Barba and Gilbert F. Forsyth** (The George Washington University).
>
> The sequence of problems, the equations, the numerical schemes, the test cases and their parameters all come from that course. I wrote this repository while working through it to learn CFD. The original code is licensed **BSD 3-Clause** and the original lesson text is licensed **CC BY 4.0**, both © 2017 L. A. Barba and G. F. Forsyth. See [Licensing](#licensing) and [`NOTICE.md`](NOTICE.md).
>
> **Please cite the original work:**
> Barba, L. A., & Forsyth, G. F. (2018). *CFD Python: the 12 steps to Navier-Stokes equations.* Journal of Open Source Education, 1(9), 21. https://doi.org/10.21105/jose.00021
>
> No endorsement by the original authors is implied.

---

## What's in this repository

The original lessons are written as teaching notebooks. Here the same twelve steps are packaged as:

* **`cfd12/`** — a small Python package with one function per step. The update loops are vectorised with NumPy slicing, and the solvers return new arrays instead of modifying their inputs.
* **`notebooks/`** — one executed notebook per step, with the equations, the discretisation, results, and validation against exact solutions wherever one exists.
* **`tests/`** — a `pytest` suite. It checks the solvers against analytical and manufactured solutions, and against node-by-node loop versions of the lesson formulas, to confirm the vectorised code computes the same thing.
* **`scripts/make_figures.py`** — reproduces the figures in this README.

| Step | Equation | Notebook | Function | Validation |
|:---:|---|---|---|---|
| 1 | 1D linear convection | [01](notebooks/01_linear_convection_1d.ipynb) | `steps_1d.linear_convection` | exact shift at CFL = 1; loop equivalence |
| 2 | 1D nonlinear convection | [02](notebooks/02_nonlinear_convection_1d.ipynb) | `steps_1d.nonlinear_convection` | boundedness |
| 3 | 1D diffusion | [03](notebooks/03_diffusion_1d.ipynb) | `steps_1d.diffusion` | decaying sine mode (error ~1e-6) |
| 4 | 1D Burgers' | [04](notebooks/04_burgers_1d.ipynb) | `steps_1d.burgers` | Cole–Hopf analytical solution (SymPy); loop equivalence |
| 5 | 2D linear convection | [05](notebooks/05_linear_convection_2d.ipynb) | `steps_2d.linear_convection_2d` | loop equivalence |
| 6 | 2D nonlinear convection | [06](notebooks/06_nonlinear_convection_2d.ipynb) | `steps_2d.nonlinear_convection_2d` | boundedness |
| 7 | 2D diffusion | [07](notebooks/07_diffusion_2d.ipynb) | `steps_2d.diffusion_2d` | decaying 2D sine mode |
| 8 | 2D Burgers' | [08](notebooks/08_burgers_2d.ipynb) | `steps_2d.burgers_2d` | boundedness |
| 9 | 2D Laplace | [09](notebooks/09_laplace_2d.ipynb) | `elliptic.laplace_2d` | Fourier-series solution; grid refinement |
| 10 | 2D Poisson | [10](notebooks/10_poisson_2d.ipynb) | `elliptic.poisson_2d` | manufactured solution, 2nd-order convergence (ratio 4.00) |
| 11 | Cavity flow (Navier-Stokes) | [11](notebooks/11_cavity_flow.ipynb) | `navier_stokes.cavity_flow` | loop equivalence; recirculation; small divergence |
| 12 | Channel flow (Navier-Stokes) | [12](notebooks/12_channel_flow.ipynb) | `navier_stokes.channel_flow` | Poiseuille profile (error ~2e-4) |

[`notebooks/00_heat_equation_1d_original.ipynb`](notebooks/00_heat_equation_1d_original.ipynb) is where this project started: a 1D heat-conduction (FTCS) exercise comparing fixed-value and cold-wall boundaries. It is a variant of Step 3.

## Numerical method in brief

* **Grid:** uniform, collocated (all variables at the same nodes). Arrays are indexed `u[j, i]`, with `j` along *y* and `i` along *x*.
* **Time:** explicit forward Euler.
* **Convection:** first-order backward (upwind) differences.
* **Diffusion and pressure gradient:** second-order central differences.
* **Elliptic equations (Laplace, Poisson, pressure):** Jacobi iteration on the five-point stencil.
* **Navier-Stokes (Steps 11–12):** at each time step, solve a pressure Poisson equation whose source term keeps the velocity field close to divergence-free, then advance the momentum equations explicitly.

<p align="center"><img src="figures/cavity_flow.png" width="480" alt="Lid-driven cavity flow"></p>

## Getting started

```bash
git clone https://github.com/piali7/navier-stokes-solver.git
cd navier-stokes-solver
pip install -r requirements.txt

python -m pytest -q            # run the validation tests (~10 s)
jupyter notebook notebooks/    # step through the lessons
python scripts/make_figures.py # regenerate the README figures
```

Using the package directly:

```python
import numpy as np
from cfd12 import navier_stokes as ns

n = 41; d = 2 / (n - 1); z = np.zeros((n, n))
u, v, p = ns.cavity_flow(nt=700, u=z, v=z, dt=0.001, dx=d, dy=d,
                         p=z, rho=1.0, nu=0.1, nit=50)
```

## Repository layout

```
cfd12/                 solver package (steps_1d, steps_2d, elliptic, navier_stokes, plotting)
notebooks/             00 (original heat-equation exercise) + 01-12 step notebooks
tests/test_solvers.py  validation suite
scripts/make_figures.py
tools/build_notebooks.py   regenerates and executes the step notebooks
figures/               images used in this README
LICENSE  NOTICE.md  CITATION.cff  requirements.txt  pyproject.toml
```

## Further work

* Faster pressure solvers (SOR, conjugate gradient, multigrid) in place of Jacobi.
* Higher-order or TVD convection schemes to reduce numerical diffusion.
* A staggered grid or projection method for exact discrete mass conservation.
* Higher-Reynolds-number cavity flow validated against Ghia, Ghia & Shin (1982).
* Coupling with the energy equation, for thermal problems such as battery cooling.

## Licensing

| Component | License |
|---|---|
| Code in this repository (`cfd12/`, `tests/`, `scripts/`, `tools/`) | **BSD 3-Clause**. See [`LICENSE`](LICENSE), which keeps the original © 2017 Lorena A. Barba, Gilbert F. Forsyth notice next to © 2026 Piali Sarkar. |
| Notebook text and figures | **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**, with attribution to L. A. Barba & G. F. Forsyth (original lessons) and Piali Sarkar (this adaptation). |
| Original CFD Python ([barbagroup/CFDPython](https://github.com/barbagroup/CFDPython)) | Code BSD 3-Clause, text CC BY 4.0, © 2017 L. A. Barba, G. F. Forsyth |

Full attribution details, and the list of changes made relative to the original, are in [`NOTICE.md`](NOTICE.md). Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub shows it as "Cite this repository".

## Acknowledgements

Many thanks to **Prof. Lorena A. Barba** and **Dr. Gilbert F. Forsyth** for making CFD Python freely available. It is one of the clearest introductions to computational fluid dynamics anywhere.

---

*Author: Piali Sarkar ([@piali7](https://github.com/piali7)), BITS Pilani K.K. Birla Goa Campus.*
