"""Regression tests: run tutorial models and compare their results
(coverages, rates, free energies, ...) with stored references, so that a
change that alters model results does not go unnoticed.

The fast tests run each model at a reduced resolution. The slow tests
(``pytest --run-slow``) run the tutorial settings unchanged.

When a change in results is intended, regenerate the references with

    pytest tests/test_tutorial_regression.py --run-slow --update-references

and commit the updated files in tests/regression_references/ together
with an explanation of why the results changed.
"""
import pytest

import tutorial_models as tm

CASES = [pytest.param(name, tier, id='{}-{}'.format(name, tier),
                      marks=[pytest.mark.slow] if tier == 'slow' else [])
         for name in tm.MODELS for tier in tm.tiers(name)]


@pytest.mark.parametrize('name, tier', CASES)
@pytest.mark.parametrize('backend', ['python', 'c'])
def test_tutorial_model_results(name, tier, backend, tmp_path, request):
    if backend == 'c':
        if request.config.getoption('--update-references'):
            pytest.skip('references are made with the Python solver')
        request.getfixturevalue('c_library')
    results = tm.run_model(name, tmp_path, tier,
                           attrs=dict(solver_backend=backend))
    assert results.get('coverage', {}).get('points'), 'model found no solutions'
    if request.config.getoption('--update-references'):
        tm.save_reference(name, tier, results)
        pytest.skip('reference updated')
    if not tm.reference_path(name, tier).exists():
        pytest.fail('no reference for {} ({}); create it with '
                    '--update-references'.format(name, tier))
    problems = tm.compare(results, tm.load_reference(name, tier))
    assert not problems, '\n'.join(problems)


def test_directional_rates_consistent_with_net_rates(tmp_path):
    """Forward minus reverse rate must equal the net rate, and both must be
    non-negative. The free-site coverage used for the directional rates was
    computed in float precision, so on nearly full sites it was rounding
    noise and the directional rates could even be negative."""
    results = tm.run_model('HER', tmp_path, 'fast')
    rates = results['rate']['points']
    directional = results['directional_rates']['points']
    for key, net in rates.items():
        n = len(net)
        fwd, rev = directional[key][:n], directional[key][n:]
        for i in range(n):
            assert fwd[i] >= 0 and rev[i] >= 0, (key, i, fwd[i], rev[i])
            assert fwd[i] - rev[i] == pytest.approx(
                net[i], rel=1e-6, abs=1e-9 * max(fwd[i], rev[i]) + 1e-30), (key, i)
