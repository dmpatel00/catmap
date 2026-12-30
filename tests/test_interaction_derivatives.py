"""Analytic coverage derivatives of the interaction energies."""
import random
from string import Template

import mpmath as mp
import pytest

from catmap.data import templates
from catmap.functions import smooth_piecewise_linear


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


def _second_order_function():
    subs = dict(
        site_info_dict="site_info_dict = {'s': [[0, 1, 2], 1, {}], "
                       "'t': [[3, 4, 5], 1, {}], "
                       "'s&t': [[0, 1, 2, 3, 4, 5], 1, {}]}",
        noninteracting_idxs="noninteracting_idxs = []")
    ns = {}
    exec(Template(templates['second_order_interaction_function'])
         .substitute(subs), ns)
    return ns['interaction_function']


def _second_order_response(theta_tot, **kwargs):
    return smooth_piecewise_linear(theta_tot, slope=1, cutoff=0.6,
                                   smoothing=0.3)


# total coverages inside and above the smoothed range of the response
@pytest.fixture(params=[0.5, 1], ids=['smoothed', 'above_cutoff'])
def second_order_system(request):
    rng = random.Random(0)
    n = 6
    with mp.workdps(40):
        cov = [request.param * mp.mpf(rng.uniform(0.15, 0.3)) for _ in range(n)]
        E0 = [mp.mpf(rng.random()) for _ in range(n)]
        eps = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                eps[i][j] = eps[j][i] = mp.mpf(rng.uniform(-1, 3))
        yield cov, E0, [e for row in eps for e in row]


def _shifted(cov, k, h):
    return [cj + (h if j == k else 0) for j, cj in enumerate(cov)]


def test_second_order_energies_are_derivatives_of_integral_energy(
        second_order_system):
    fn = _second_order_function()
    cov, E0, eps = second_order_system
    _, E_diff, _ = fn(cov, E0, eps, _second_order_response, False, False)
    for k in range(len(cov)):
        def E(h):
            return fn(_shifted(cov, k, h), E0, eps, _second_order_response,
                      False, True)[0]
        assert mp.almosteq(E_diff[k], mp.diff(E, 0),
                           abs_eps=mp.mpf('1e-12')), k


def test_second_order_derivatives_match_numerical(second_order_system):
    fn = _second_order_function()
    cov, E0, eps = second_order_system
    _, _, dE = fn(cov, E0, eps, _second_order_response, True, False)
    for i in range(len(cov)):
        for k in range(len(cov)):
            def E_i(h):
                return fn(_shifted(cov, k, h), E0, eps,
                          _second_order_response, False, False)[1][i]
            assert mp.almosteq(dE[i][k], mp.diff(E_i, 0),
                               abs_eps=mp.mpf('1e-12')), (i, k)
