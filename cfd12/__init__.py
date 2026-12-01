"""
cfd12 — a small, readable finite-difference solver library that works through
the "12 Steps to Navier-Stokes" of Prof. Lorena A. Barba's CFD Python course.

This package is a study implementation. The equations, test cases, initial and
boundary conditions, and numerical schemes follow:

    Barba, L. A., & Forsyth, G. F. (2018). CFD Python: the 12 steps to
    Navier-Stokes equations. Journal of Open Source Education, 1(9), 21.
    https://doi.org/10.21105/jose.00021
    https://github.com/barbagroup/CFDPython

The original CFD Python code is (c) 2017 Lorena A. Barba and Gilbert F. Forsyth
and is distributed under the BSD 3-Clause license; see LICENSE and NOTICE.md.

Modules
-------
steps_1d      Steps 1-4   : 1D linear/nonlinear convection, diffusion, Burgers'
steps_2d      Steps 5-8   : 2D linear/nonlinear convection, diffusion, Burgers'
elliptic      Steps 9-10  : 2D Laplace and Poisson equations
navier_stokes Steps 11-12 : 2D lid-driven cavity flow and channel flow
plotting      shared plotting helpers
"""

from . import steps_1d, steps_2d, elliptic, navier_stokes  # noqa: F401

__version__ = "1.0.0"
