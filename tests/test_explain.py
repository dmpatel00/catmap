"""ModelExplainer (catmap.analyze.explain): named rate equations and the
step-by-step rate calculation at a point, checked against the solver."""
import contextlib
import io
import math
import os
import shutil
import warnings
from pathlib import Path

import pytest

from catmap import ReactionModel
from catmap.analyze import ModelExplainer

from tutorial_models import build_model

TUTORIALS = Path(__file__).parent.parent / 'tutorials'


def _co_model(work, **attrs):
    src = TUTORIALS / '2-creating_microkinetic_model'
    for f in ['CO_oxidation.mkm', 'energies.txt']:
        shutil.copy(src / f, work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m = ReactionModel(setup_file='CO_oxidation.mkm')
            m.resolution = 3
            for k, v in attrs.items():
                setattr(m, k, v)
            m.run()
    finally:
        os.chdir(cwd)
    return m


@pytest.fixture(scope='module')
def co_model(tmp_path_factory):
    return _co_model(tmp_path_factory.mktemp('explain'))


def _quiet(func, *args, **kwargs):
    """Run func, failing on ModelExplainer warnings, hiding solver output."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with contextlib.redirect_stdout(io.StringIO()):
            out = func(*args, **kwargs)
    assert not [w for w in caught if 'ModelExplainer' in str(w.message)]
    return out


def assert_matches_rate_map(model, floor=1e-25):
    explainer = ModelExplainer(model)
    checked = 0
    for point, ref in model.rate_map:
        analysis = _quiet(explainer.explain_rates, point)
        for step, r in zip(analysis.steps, ref):
            if abs(float(r)) > floor:
                assert float(step.rate) == pytest.approx(float(r), rel=1e-8)
                checked += 1
    assert checked


def test_index_map(co_model):
    idx = co_model.index_map()
    assert idx['surface_species'] == ['CO_s', 'O_s', 'O-CO_s', 'O-O_s']
    assert idx['theta'] == ['CO_s', 'O_s', 's']
    assert idx['gas'] == list(co_model.gas_names)
    assert idx['site'] == list(co_model.site_names)
    assert len(idx['rxn']) == len(idx['prefactor']) == 3


def test_rate_equations(co_model):
    eqs = ModelExplainer(co_model).rate_equations()
    assert [e.has_TS for e in eqs] == [False, True, True]
    assert eqs[0].G_TS == 'max(G_IS, G_FS)'
    co_ox = eqs[2]
    assert co_ox.reaction == 'CO_s + O_s <-> O-CO_s + s -> CO2_g + s + s'
    assert co_ox.G_IS == 'G(CO_s) + G(O_s)'
    assert co_ox.G_TS == 'G(O-CO_s) + G(s)'
    assert co_ox.G_FS == 'G(CO2_g) + G(s) + G(s)'
    assert co_ox.rate == ('kf*theta(CO_s)*theta(O_s) - '
                          'kr*p(CO2_g)*theta(*_s)*theta(*_s)')
    assert co_ox.prefactor == 'kB*T/h'
    assert 'r  = ' + co_ox.rate in str(co_ox)


def test_rates_match_solver(co_model):
    assert_matches_rate_map(co_model)


def test_step_quantities_consistent(co_model):
    point = co_model.rate_map[4][0]
    analysis = _quiet(ModelExplainer(co_model).explain_rates, point)
    kBT = analysis.kBT
    for step in analysis.steps:
        top = max(step.G_IS, step.G_TS, step.G_FS)
        assert step.G_af == pytest.approx(top - step.G_IS, abs=1e-12)
        assert step.G_ar == pytest.approx(top - step.G_FS, abs=1e-12)
        assert float(step.kf) == pytest.approx(
            float(step.prefactor) * math.exp(-step.G_af / kBT), rel=1e-9)
        assert float(step.kr) == pytest.approx(
            float(step.prefactor) * math.exp(-step.G_ar / kBT), rel=1e-9)
        assert float(step.prefactor) == pytest.approx(
            kBT / 4.135667516e-15, rel=1e-6)
    s = [sp for sp in analysis.species if sp['name'] == 's'][0]
    cvg = dict((sp['name'], sp.get('coverage')) for sp in analysis.species)
    assert s['coverage'] == pytest.approx(1 - cvg['CO_s'] - cvg['O_s'],
                                          abs=1e-12)
    text = str(analysis)
    assert 'Step 2: CO_s + O_s' in text and 'no transition state' in text
    rows = analysis.as_rows()
    assert [r['step'] for r in rows] == [0, 1, 2]
    assert rows[0]['flags'].startswith('no transition state')


def test_capped_transition_state_is_flagged(co_model):
    point, cvg = co_model.coverage_map[4]
    explainer = ModelExplainer(co_model)
    base = _quiet(explainer.explain_rates, point)
    params = list(co_model.scaler.get_rxn_parameters(point))
    i_ts = co_model.index_map()['surface_species'].index('O-CO_s')
    # put the CO oxidation TS 0.2 eV below its initial state
    params[i_ts] -= base.steps[2].G_TS - base.steps[2].G_IS + 0.2
    analysis = _quiet(explainer.explain_rates, point, coverages=cvg,
                      rxn_parameters=params)
    step = analysis.steps[2]
    assert step.G_TS == pytest.approx(step.G_IS - 0.2)
    assert step.G_af == 0
    assert step.G_ar == pytest.approx(step.G_IS - step.G_FS)
    assert any('0.200 eV below the initial state' in f for f in step.flags)
    assert not analysis.steps[1].flags


def test_theta_solver(tmp_path):
    m = _co_model(tmp_path, use_numbers_solver=False)
    assert m.index_map()['theta'] == ['CO_s', 'O_s']
    assert_matches_rate_map(m)
    analysis = _quiet(ModelExplainer(m).explain_rates, m.rate_map[4][0])
    cvg = dict((sp['name'], sp.get('coverage')) for sp in analysis.species)
    assert cvg['s'] == pytest.approx(1 - cvg['CO_s'] - cvg['O_s'], abs=1e-12)


@pytest.mark.parametrize('name', ['EtOH_second_order', 'HER'])
def test_tutorial_models(name, tmp_path):
    """Second-order interactions and an electrochemical model."""
    model = build_model(name, tmp_path)
    assert_matches_rate_map(model)
    if name == 'EtOH_second_order':
        analysis = _quiet(ModelExplainer(model).explain_rates,
                          model.rate_map[0][0])
        assert any(abs(s['G'] - s['G0']) > 1e-3 for s in analysis.species
                   if s['G0'] is not None)
        assert 'from interactions' in str(analysis)
