"""Analytic coverage derivatives of the first-order interaction energies."""
import random
from string import Template

import mpmath as mp
import pytest

from catmap.data import templates


def _interaction_function(exclude):
    subs = dict(
        site_info_dict="site_info_dict = {'s': [[0, 1, 2], 1, {}], "
                       "'t': [[3, 4, 5], 1, {}]}",
        coverage_exclude_idxs="coverage_exclude_idxs = {}".format(exclude),
        shift_copy_idxs="shift_copy_idxs = {}")
    ns = {}
    exec(Template(templates['first_order_interaction_function'])
         .substitute(subs), ns)
    return ns['interaction_function']


def _response(theta_tot, **kwargs):
    # smooth response with a nonzero slope everywhere
    return 1 + theta_tot**2, 2 * theta_tot


@pytest.mark.parametrize("exclude", [[], [2]])
def test_first_order_derivatives_match_numerical(exclude):
    fn = _interaction_function(exclude)
    rng = random.Random(0)
    n = 7  # species 6 is on no site
    with mp.workdps(40):
        cov = [mp.mpf(rng.random()) / 3 for _ in range(n)]
        E0 = [mp.mpf(rng.random()) for _ in range(n)]
        eps = [mp.mpf(rng.uniform(-1, 3)) for _ in range(n * n)]
        _, _, dE = fn(cov, E0, eps, _response, True, False)
        for i in range(n):
            for k in range(n):
                def E_i(h):
                    c = [cj + (h if j == k else 0) for j, cj in enumerate(cov)]
                    return fn(c, E0, eps, _response, False, False)[1][i]
                assert mp.almosteq(dE[i][k], mp.diff(E_i, 0),
                                   abs_eps=mp.mpf('1e-25')), (i, k)
