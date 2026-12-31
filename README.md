[![tests](https://github.com/dmpatel00/catmap/actions/workflows/tests.yml/badge.svg)](https://github.com/dmpatel00/catmap/actions/workflows/tests.yml)
[![Software License](https://img.shields.io/badge/license-GPLv3-brightgreen.svg?style=flat-square)](COPYING.txt)
[![Documentation Status](https://readthedocs.org/projects/catmap/badge/?version=latest)](http://catmap.readthedocs.org/en/latest/?badge=latest)

# CatMAP

## INSTALLATION

CatMAP requires Python 3.10 or newer. Its dependencies (numpy, scipy,
mpmath, matplotlib, ase, graphviz, tqdm) are listed in `pyproject.toml`
and installed automatically by pip.

Install directly from GitHub:

    pip install --upgrade https://github.com/SUNCAT-Center/catmap/zipball/master

or clone the repository and run, from its root folder:

    pip install .

For development, use an editable install with the test dependencies and
run the test suite:

    pip install -e ".[tests]"
    pytest tests catmap

Installing [gmpy2](https://pypi.org/project/gmpy2/) is optional; mpmath
uses it automatically, which speeds up the arbitrary-precision solvers.

Check the installation with:

    python -c "import catmap; print(catmap.__version__)"

See the [documentation](http://catmap.readthedocs.org) for more details
and tutorials.


## 64-bit solver
The default solver needs more than 64-bit precision and uses mpmath. `Float64Solver` solves the same steady-state equations in a form that ordinary 64-bit floats can handle. It is optional; select it in the setup file:

```python
solver = 'Float64Solver'
```

Degrees of rate and selectivity control, reaction orders and apparent activation energies are computed by automatic differentiation, without repeated solves. It needs `use_numbers_solver = True` (the default). `decimal_precision`, `tolerance` and `perturbation_size` have no effect with it. See `docs/source/topics/code_overview.rst` for details.

## Fitting to experimental data
`catmap.fitting` adjusts the energies of a model to measured rates, currents and coverages, and reports uncertainties. See `docs/source/topics/fitting.rst`.

## Cite
If you find CatMAP useful to your research, please cite:
> Medford, A. J., Shi, C., Hoffmann, M. J., Lausche, A. C., Fitzgibbon, S. R., Bligaard, T., & Nørskov, J. K. (2015). CatMAP: a software package for descriptor-based microkinetic mapping of catalytic trends. Catalysis Letters, 145, 794-807.

If you are using the current version of CatMAP, please also cite:
> Vijay, S., H. Heenen, H., Singh, A. R., Chan, K., & Voss, J. (2024). Number of sites‐based solver for determining coverages from steady‐state mean‐field micro‐kinetic models. Journal of Computational Chemistry, 45(9), 546-551.

which details the implementation of the numbers solver, the current default solver used by CatMAP for improved numerical stability. The behavior of previous catmap versions ( <=v0.3.2 ) can be reproduced via `use_numbers_solver = False`