"""Tests for the species-selection attributes of the interaction models:

- interaction_coverage_exclude (first_order)
- interaction_shift_copy (first_order)
- noninteracting_species (second_order)

The template-level tests compile the interaction-function templates
directly with a synthetic site layout. The model-level tests check that
species names are resolved to indices (and validated) when a
ReactionModel is compiled.
"""
import os
import shutil
from pathlib import Path
from string import Template

import numpy as np
import pytest

from catmap import ReactionModel
from catmap.data import templates
from catmap.thermodynamics import FirstOrderInteractions, SecondOrderInteractions

F1 = FirstOrderInteractions.smooth_piecewise_linear_response
F2 = SecondOrderInteractions.smooth_piecewise_linear_response
F_PARAMS = {'cutoff': 0.25, 'smoothing': 0.05}

N = 5
# one site holding all species for first order
SITES_1 = {'s': [list(range(N)), 1.0, F_PARAMS]}
# two sites plus their cross-site entry for second order
SITES_2 = {'s': [[0, 1, 2], 1.0, F_PARAMS],
           'h': [[3, 4], 1.0, F_PARAMS],
           's&h': [list(range(N)), 1.0, F_PARAMS]}


def _compile(template_name, **subs):
    src = Template(templates[template_name]).substitute(
        {k: '{} = {!r}'.format(k, v) for k, v in subs.items()})
    ns = {}
    exec(src, ns)
    return ns['interaction_function']


def first_order(exclude=(), shift_copy=None):
    return _compile('first_order_interaction_function',
                    site_info_dict=SITES_1,
                    coverage_exclude_idxs=list(exclude),
                    shift_copy_idxs=dict(shift_copy or {}))


def second_order(noninteracting=()):
    return _compile('second_order_interaction_function',
                    site_info_dict=SITES_2,
                    noninteracting_idxs=list(noninteracting))


@pytest.fixture
def inputs():
    rng = np.random.default_rng(0)
    A = rng.random((N, N))
    eps = list(np.ravel(A + A.T))
    theta = list(rng.random(N) * 0.15 + 0.05)  # theta_tot well above cutoff
    E0 = [0.1 * i for i in range(N)]
    return theta, E0, eps


def numerical_jacobian(f, theta, E0, eps, F, h=1e-6):
    """J[i][n] = dE_i/dtheta_n (first-order convention)."""
    J = np.zeros((N, N))
    for n in range(N):
        tp, tm = list(theta), list(theta)
        tp[n] += h
        tm[n] -= h
        J[:, n] = (np.array(f(tp, E0, eps, F, False)[1]) -
                   np.array(f(tm, E0, eps, F, False)[1])) / (2 * h)
    return J


# ---------------------------------------------------------------- first order

@pytest.mark.parametrize('exclude', [[], [3], [1, 3]])
def test_first_order_exclusion_energies(inputs, exclude):
    """E_i = E0_i + F(theta_tot without excluded) * sum_j eps_ij theta_j."""
    theta, E0, eps = inputs
    _, Es, _ = first_order(exclude)(theta, E0, eps, F1)
    c_tot = sum(t for j, t in enumerate(theta) if j not in exclude)
    f = F1(c_tot, **F_PARAMS)[0]
    eps_m = np.array(eps).reshape(N, N)
    expected = np.array(E0) + f * eps_m.dot(theta)
    np.testing.assert_allclose(Es, expected, rtol=1e-12)


def test_first_order_exclusion_changes_result(inputs):
    theta, E0, eps = inputs
    _, Es_all, _ = first_order()(theta, E0, eps, F1)
    _, Es_ex, _ = first_order([3])(theta, E0, eps, F1)
    assert not np.allclose(Es_all, Es_ex)


@pytest.mark.parametrize('exclude', [[], [3], [1, 3]])
def test_first_order_exclusion_jacobian(inputs, exclude):
    theta, E0, eps = inputs
    f = first_order(exclude)
    _, _, dEs = f(theta, E0, eps, F1)
    np.testing.assert_allclose(np.array(dEs, float),
                               numerical_jacobian(f, theta, E0, eps, F1),
                               atol=1e-7)


def test_first_order_excluded_coverage_below_cutoff(inputs):
    """If only the excluded species pushes theta_tot over the cutoff,
    the interactions stay off."""
    _, E0, eps = inputs
    theta = [0.05, 0.05, 0.05, 0.6, 0.0]
    _, Es, _ = first_order([3])(theta, E0, eps, F1)
    np.testing.assert_allclose(Es, E0, atol=1e-12)
    _, Es_all, _ = first_order()(theta, E0, eps, F1)
    assert not np.allclose(Es_all, E0)


@pytest.mark.parametrize('pairs', [{1: 3}, {1: 3, 0: 4}])
def test_first_order_shift_copy(inputs, pairs):
    theta, E0, eps = inputs
    _, Es_ref, dEs_ref = first_order()(theta, E0, eps, F1)
    _, Es, dEs = first_order(shift_copy=pairs)(theta, E0, eps, F1)
    expected = list(Es_ref)
    for src, tgt in pairs.items():
        expected[tgt] += Es_ref[src] - E0[src]
    np.testing.assert_allclose(Es, expected, rtol=1e-12)
    for src, tgt in pairs.items():
        assert dEs[tgt] == dEs_ref[src]
    untouched = [i for i in range(N) if i not in pairs.values()]
    for i in untouched:
        assert dEs[i] == dEs_ref[i]


def test_first_order_shift_copy_without_derivatives(inputs):
    theta, E0, eps = inputs
    _, Es, dEs = first_order(shift_copy={1: 3})(theta, E0, eps, F1, False)
    assert dEs is None
    _, Es_ref, _ = first_order()(theta, E0, eps, F1, False)
    assert Es[3] == pytest.approx(Es_ref[3] + Es_ref[1] - E0[1])


# --------------------------------------------------------------- second order

@pytest.mark.parametrize('idxs', [[3], [1, 3]])
def test_second_order_noninteracting(inputs, idxs):
    theta, E0, eps = inputs
    _, Es_ref, J_ref = second_order()(theta, E0, eps, F2)
    _, Es, J = second_order(idxs)(theta, E0, eps, F2)
    J, J_ref = np.array(J, float), np.array(J_ref, float)
    others = [i for i in range(N) if i not in idxs]
    for i in idxs:
        assert Es[i] == E0[i]
        assert np.all(J[i, :] == 1e-50)
        assert np.all(J[:, i] == 1e-50)
    for i in others:
        assert Es[i] == Es_ref[i]
    np.testing.assert_array_equal(J[np.ix_(others, others)],
                                  J_ref[np.ix_(others, others)])


def test_second_order_default_matches_interacting(inputs):
    theta, E0, eps = inputs
    _, Es, _ = second_order()(theta, E0, eps, F2)
    assert all(e != e0 for e, e0 in zip(Es, E0))


# ---------------------------------------------------------------- model level

CONFIG = Path(__file__).parent / 'config' / 'CO_oxidation_ads_ads'
# surface species in this model: CO_s, O_s, O-CO_s, O-O_s


@pytest.fixture
def model(tmp_path, monkeypatch):
    shutil.copy(CONFIG / 'energies.txt', tmp_path)
    monkeypatch.chdir(tmp_path)
    m = ReactionModel(setup_file=str(CONFIG / 'input.mkm'))
    m.data_file = str(tmp_path / 'out.pkl')
    m.log_file = str(tmp_path / 'out.log')
    return m


def generated_line(model, var):
    src = model._function_strings['interaction_function']
    lines = [l.strip() for l in src.splitlines()
             if l.strip().startswith(var + ' =')]
    assert len(lines) == 1
    return lines[0]


def test_model_defaults(model):
    model.run()
    assert generated_line(model, 'coverage_exclude_idxs') == 'coverage_exclude_idxs = []'
    assert generated_line(model, 'shift_copy_idxs') == 'shift_copy_idxs = {}'


def test_model_names_resolved(model):
    model.interaction_coverage_exclude = ['O_s']
    model.interaction_shift_copy = {'CO_s': 'O-CO_s', 'O_s': 'O-O_s'}
    model.run()
    assert generated_line(model, 'coverage_exclude_idxs') == 'coverage_exclude_idxs = [1]'
    assert generated_line(model, 'shift_copy_idxs') == 'shift_copy_idxs = {0: 2, 1: 3}'


def test_model_single_string_accepted(model):
    model.interaction_coverage_exclude = 'O_s'
    model.run()
    assert generated_line(model, 'coverage_exclude_idxs') == 'coverage_exclude_idxs = [1]'


@pytest.mark.parametrize('attr, value', [
    ('interaction_coverage_exclude', ['H_s']),
    ('noninteracting_species', ['H_s']),
    ('interaction_shift_copy', {'CO_s': 'H_s'}),
    ('interaction_shift_copy', {'H_s': 'CO_s'}),
])
def test_model_unknown_name_raises(model, attr, value):
    setattr(model, attr, value)
    with pytest.raises(ValueError, match='{}: H_s is not'.format(attr)):
        model.run()


def test_model_shift_copy_must_be_dict(model):
    model.interaction_shift_copy = [('CO_s', 'O-CO_s')]
    with pytest.raises(TypeError, match='interaction_shift_copy'):
        model.run()
