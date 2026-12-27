"""The list-based matrix product and LU solve used in the Newton step of the
numbers solver must give exactly the numbers mpmath's matrix product and
lu_solve give (they are transcriptions that only avoid mpmath's matrix
indexing overhead)."""
import random

import mpmath as mp
import pytest

from catmap.solvers.solver_base import lu_solve_lists, matmul_lists


def _random_matrix(rng, n, m, zero_fraction=0.3):
    """Entries spanning many orders of magnitude, with some exact zeros."""
    rows = []
    for _ in range(n):
        row = []
        for _ in range(m):
            if rng.random() < zero_fraction:
                row.append(mp.mpf(0))
            else:
                row.append(mp.mpf(rng.uniform(-1, 1))
                           * mp.power(10, rng.randint(-40, 40)))
        rows.append(row)
    return rows


@pytest.mark.parametrize("seed", range(20))
def test_matmul_lists_matches_mpmath(seed):
    rng = random.Random(seed)
    with mp.workdps(60):
        n, k, m = rng.randint(1, 8), rng.randint(1, 8), rng.randint(1, 8)
        A, B = _random_matrix(rng, n, k), _random_matrix(rng, k, m)
        expected = (mp.matrix(A) * mp.matrix(B)).tolist()
        assert matmul_lists(A, B) == expected


@pytest.mark.parametrize("seed", range(40))
def test_lu_solve_lists_matches_mpmath(seed):
    rng = random.Random(seed)
    with mp.workdps(60):
        n = rng.randint(1, 9)
        A = _random_matrix(rng, n, n, zero_fraction=0.2)
        b = [row[0] for row in _random_matrix(rng, n, 1, zero_fraction=0.1)]
        try:
            expected = list(mp.lu_solve(mp.matrix(A), mp.matrix(b)))
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                lu_solve_lists(A, b)
            return
        assert lu_solve_lists(A, b) == expected


def test_lu_solve_lists_singular():
    with mp.workdps(30):
        A = [[mp.mpf(1), mp.mpf(2)], [mp.mpf(2), mp.mpf(4)]]
        with pytest.raises(ZeroDivisionError):
            mp.lu_solve(mp.matrix(A), mp.matrix([1, 1]))
        with pytest.raises(ZeroDivisionError):
            lu_solve_lists(A, [mp.mpf(1), mp.mpf(1)])
