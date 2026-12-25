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
uses it automatically, which makes the arbitrary-precision solvers about
15-20% faster with identical results. Install it with CatMAP through the
`fast` extra:

    pip install ".[fast]"

For a much larger speedup (about 6x on the regression models, with
identical results), the numbers solver can run in C. Set this in the
setup file (`.mkm`):

    solver_backend = 'c'

It needs a C compiler and the MPFR and GMP headers (`libmpfr-dev` on
Debian/Ubuntu, `mpfr` in conda or Homebrew). The C code is compiled once,
on first use; if the headers are not found, point `CFLAGS` and `LDFLAGS`
to them. If it cannot be compiled CatMAP warns and uses the Python
solver.

Models can also be run from the command line, in the folder of the setup
file:

    catmap run model.mkm
    catmap run model.mkm --backend c

Check the installation with:

    python -c "import catmap; print(catmap.__version__)"

See the [documentation](http://catmap.readthedocs.org) for more details
and tutorials.


## Cite
If you find CatMAP useful to your research, please cite:
> Medford, A. J., Shi, C., Hoffmann, M. J., Lausche, A. C., Fitzgibbon, S. R., Bligaard, T., & Nørskov, J. K. (2015). CatMAP: a software package for descriptor-based microkinetic mapping of catalytic trends. Catalysis Letters, 145, 794-807.

If you are using the current version of CatMAP, please also cite:
> Vijay, S., H. Heenen, H., Singh, A. R., Chan, K., & Voss, J. (2024). Number of sites‐based solver for determining coverages from steady‐state mean‐field micro‐kinetic models. Journal of Computational Chemistry, 45(9), 546-551.

which details the implementation of the numbers solver, the current default solver used by CatMAP for improved numerical stability. The behavior of previous catmap versions ( <=v0.3.2 ) can be reproduced via `use_numbers_solver = False`