# Attribution and licensing notice

## Original work

This repository is a study implementation of

> **CFD Python: the 12 steps to Navier-Stokes equations**
> Lorena A. Barba and Gilbert F. Forsyth
> *Journal of Open Source Education*, 1(9), 21 (2018)
> https://doi.org/10.21105/jose.00021
> Source: https://github.com/barbagroup/CFDPython

The course was created by Prof. Lorena A. Barba (The George Washington
University) and is used in her classes. It is also the basis of her *12 Steps to
Navier-Stokes* video lectures.

What comes from the original work:

* the order and choice of the twelve model problems
* the equations, discretisations (finite-difference schemes) and solution
  algorithms, including the pressure-Poisson approach for Steps 11-12
* the test cases: domains, grid sizes, initial and boundary conditions,
  physical parameters, time steps and stopping criteria
* the analytical solutions used in Step 4 (Burgers') and Step 9 (Laplace)

## Licenses of the original work

| Part of CFD Python | License | Copyright |
|---|---|---|
| Code | BSD 3-Clause (MIT before 8 March 2018) | (c) 2017 Lorena A. Barba, Gilbert F. Forsyth |
| Text and lesson content | Creative Commons Attribution 4.0 International (CC BY 4.0) | (c) 2017 Lorena A. Barba, Gilbert F. Forsyth |

* BSD 3-Clause: https://opensource.org/licenses/BSD-3-Clause
* CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

## This repository

* **Code** (`cfd12/`, `tests/`, `scripts/`, `tools/`) is derived from the CFD
  Python code. It was rewritten as a reusable, vectorised NumPy package with
  added validation tests. It is distributed under the **BSD 3-Clause License**
  in [`LICENSE`](LICENSE), which keeps the original copyright notice as that
  license requires.
* **Notebook text** (`notebooks/`) was written for this repository. It is
  not a copy of the lesson text, but it follows the lessons closely and uses
  their mathematics. It is shared under **CC BY 4.0**, with attribution to
  L. A. Barba and G. F. Forsyth as the original authors.
* `notebooks/00_heat_equation_1d_original.ipynb` is the author's first
  exercise. It solves 1D heat conduction, a variant of Step 3.

**Changes made relative to the original:** the code was reorganised into the
`cfd12` package; node loops were replaced by NumPy slicing; the solvers were
made to return new arrays without modifying their inputs; optional
convergence-based stopping was added; plotting helpers were added; a
pytest suite was added (exact solutions, manufactured solutions, Poiseuille
flow, and equivalence checks against node-by-node loop versions); and the
explanatory text was rewritten.

No endorsement of this repository by Prof. Barba, Dr. Forsyth or The George
Washington University is implied.
