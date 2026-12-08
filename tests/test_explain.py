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
        assert not analysis.notes
        # residual = the solver's own steady-state function
        model.solver.get_rate_constants(
            list(model.scaler.get_rxn_parameters(point)), model._coverage)
        f = model.ideal_mean_field_steady_state(
            model.solver._kf, model.solver._kr, model._coverage,
            model.gas_pressures, model._mpfloat, model._matrix) \
            if model.adsorbate_interaction_model in (None, 'ideal') else None
        if f is not None:
            n_ads = len(model.adsorbate_names)
            ours = [s['dtheta_dt'] for s in analysis.species
                    if 'dtheta_dt' in s]
            for a, b in zip(ours, list(f)[:n_ads]):
                assert a == pytest.approx(float(b), rel=1e-6,
                                          abs=1e-12 * analysis.gross_rate)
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
    assert analysis.is_steady_state
    assert 'NOT at steady state' not in str(analysis)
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
    # put the CO oxidation TS 0.2 eV below its initial state
    shift = -(base.steps[2].G_TS - base.steps[2].G_IS + 0.2)
    analysis = _quiet(explainer.explain_rates, point, coverages=cvg,
                      energy_shifts={'O-CO_s': shift})
    step = analysis.steps[2]
    assert step.G_TS == pytest.approx(step.G_IS - 0.2)
    assert step.G_af == 0
    assert step.G_ar == pytest.approx(step.G_IS - step.G_FS)
    assert any('0.200 eV below the initial state' in f for f in step.flags)
    assert not analysis.steps[1].flags


def test_energy_shifts_equal_edited_rxn_parameters(co_model):
    point, cvg = co_model.coverage_map[4]
    explainer = ModelExplainer(co_model)
    params = list(co_model.scaler.get_rxn_parameters(point))
    params[co_model.index_map()['surface_species'].index('O_s')] += 0.1
    by_list = _quiet(explainer.explain_rates, point, rxn_parameters=params)
    by_name = _quiet(explainer.explain_rates, point,
                     energy_shifts={'O_s': 0.1})
    for a, b in zip(by_list.as_rows(), by_name.as_rows()):
        assert a == b
    assert 'O_s shifted by +0.100 eV' in by_name.notes


def test_what_if_input_errors(co_model):
    point = co_model.rate_map[4][0]
    explainer = ModelExplainer(co_model)
    with pytest.raises(ValueError, match='not an adsorbate or transition'):
        explainer.explain_rates(point, energy_shifts={'CO_g': 0.1})
    with pytest.raises(ValueError, match='rxn_parameters has 3 values; '
                                         'expected 4'):
        explainer.explain_rates(point, rxn_parameters=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='coverages has 2 values'):
        explainer.explain_rates(point, coverages=[0.5, 0.5])
    with pytest.raises(ValueError, match='do not pass coverages'):
        explainer.explain_rates(point, coverages=[0.1, 0.2, 0.7],
                                resolve=True)


def _check_resolve(model):
    point = model.rate_map[4][0]
    explainer = ModelExplainer(model)
    base = _quiet(explainer.explain_rates, point)
    coverage_before = list(model._coverage)

    fixed = _quiet(explainer.explain_rates, point,
                   energy_shifts={'O-CO_s': -0.2})
    assert not fixed.is_steady_state
    assert any('not re-solved' in n for n in fixed.notes)
    assert 'NOT at steady state' in str(fixed)
    # same coverages as the unmodified model, faster CO oxidation step
    assert [s.get('coverage') for s in fixed.species] == \
        [s.get('coverage') for s in base.species]
    assert float(fixed.steps[2].rate) > 10 * float(base.steps[2].rate)

    solved = _quiet(explainer.explain_rates, point,
                    energy_shifts={'O-CO_s': -0.2}, resolve=True)
    assert solved.is_steady_state
    assert 'coverages re-solved for the modified energies' in solved.notes
    r = [float(s.rate) for s in solved.steps]
    # CO adsorbed = CO oxidized = 2 x O2 dissociated, at a higher TOF
    assert r[0] == pytest.approx(r[2], rel=1e-8)
    assert r[0] == pytest.approx(2 * r[1], rel=1e-8)
    assert r[2] > 10 * float(base.steps[2].rate)

    # the model's own state is untouched
    assert list(model._coverage) == coverage_before
    again = _quiet(explainer.explain_rates, point)
    assert again.as_rows() == base.as_rows()
    return explainer, point


def test_resolve(co_model):
    _check_resolve(co_model)


def test_resolve_falls_back_to_smaller_steps(co_model, monkeypatch):
    explainer, point = ModelExplainer(co_model), co_model.rate_map[4][0]
    solver_class = type(co_model.solver)
    original = solver_class.get_coverage
    base = [float(x) for x in co_model.scaler.get_rxn_parameters(point)]
    calls = []   # get_coverage calls for modified energies (from resolve)

    def flaky(self, params, *args, **kwargs):
        if [float(x) for x in params] != base:
            calls.append(1)
            if len(calls) == 1:   # the one-step attempt fails
                raise ValueError('did not converge')
        return original(self, params, *args, **kwargs)

    monkeypatch.setattr(solver_class, 'get_coverage', flaky)
    solved = _quiet(explainer.explain_rates, point,
                    energy_shifts={'O-CO_s': -0.2}, resolve=True)
    assert solved.is_steady_state
    assert len(calls) == 3            # 1 failed + 2 half steps

    def never(self, params, *args, **kwargs):
        if [float(x) for x in params] != base:
            raise ValueError('did not converge')
        return original(self, params, *args, **kwargs)

    monkeypatch.setattr(solver_class, 'get_coverage', never)
    with pytest.raises(ValueError, match='even in 16 steps'):
        _quiet(explainer.explain_rates, point,
               energy_shifts={'O-CO_s': -0.2}, resolve=True)


def test_theta_solver(tmp_path):
    m = _co_model(tmp_path, use_numbers_solver=False)
    assert m.index_map()['theta'] == ['CO_s', 'O_s']
    assert_matches_rate_map(m)
    analysis = _quiet(ModelExplainer(m).explain_rates, m.rate_map[4][0])
    cvg = dict((sp['name'], sp.get('coverage')) for sp in analysis.species)
    assert cvg['s'] == pytest.approx(1 - cvg['CO_s'] - cvg['O_s'], abs=1e-12)
    _check_resolve(m)


@pytest.mark.parametrize('name', ['EtOH_second_order', 'HER'])
def test_tutorial_models(name, tmp_path):
    """Second-order interactions and an electrochemical model."""
    model = build_model(name, tmp_path)
    assert_matches_rate_map(model)
    if name == 'EtOH_second_order':
        explainer = ModelExplainer(model)
        point = model.rate_map[0][0]
        analysis = _quiet(explainer.explain_rates, point)
        assert any(abs(s['G'] - s['G0']) > 1e-3 for s in analysis.species
                   if s['G0'] is not None)
        assert 'from interactions' in str(analysis)
        # energies only: the model's interaction matrix is filled in
        n = len(model.index_map()['surface_species'])
        params = list(model.scaler.get_rxn_parameters(point))
        assert len(params) == n + n * n
        same = _quiet(explainer.explain_rates, point,
                      rxn_parameters=params[:n])
        assert any('interaction matrix from the model' in x
                   for x in same.notes)
        assert [r['rate'] for r in same.as_rows()] == \
            [r['rate'] for r in analysis.as_rows()]
        with pytest.raises(ValueError, match='%d \\(energies only\\)' % n):
            explainer.explain_rates(point, rxn_parameters=params[:n + 1])
        # interacting model re-solved after a shift
        solved = _quiet(explainer.explain_rates, point,
                        energy_shifts={'H_h': 0.2}, resolve=True)
        assert solved.is_steady_state


# ------------------------------------------------- explain_corrections

def _check_corrections(model, analysis):
    """Every free energy is E + its counted terms, and agrees with the
    free energies explain_rates uses."""
    rates = _quiet(ModelExplainer(model).explain_rates, analysis.descriptors)
    G_rates = dict((s['name'], s['G0'] if s['G0'] is not None else s['G'])
                   for s in rates.species)
    for s in analysis.species:
        assert not [t for t in s.terms if t.mode == 'unattributed'], s.name
        assert s.G is not None, s.name
        assert s.E + s.correction == pytest.approx(s.G, abs=1e-9), s.name
        if s.name in G_rates:
            assert G_rates[s.name] == pytest.approx(s.G, abs=1e-9), s.name
        for t in s.terms:
            if t.parts:
                assert sum(v for _, v in t.parts) == pytest.approx(
                    t.value, abs=1e-6), (s.name, t.mode)


def test_correction_components_sum_to_corrections(co_model):
    co_model.scaler.get_free_energies(co_model.rate_map[4][0])
    totals = {}
    for comp in co_model._correction_components:
        for sp, change in comp['changes'].items():
            totals[sp] = (change['value'] if change['replaced']
                          else totals.get(sp, 0.0) + change['delta'])
    assert set(totals) == set(co_model._correction_dict)
    for sp, value in co_model._correction_dict.items():
        assert totals[sp] == pytest.approx(value, abs=1e-12)


def test_explain_corrections(co_model):
    point = co_model.rate_map[4][0]
    analysis = _quiet(ModelExplainer(co_model).explain_corrections, point)
    _check_corrections(co_model, analysis)
    assert analysis.modes == [('gas', 'shomate_gas'),
                              ('adsorbate', 'frozen_adsorbate'),
                              ('pressure', 'static_pressure')]
    co = analysis.get('CO_g')
    assert [t.mode for t in co.terms] == ['shomate_gas']
    assert [label for label, _ in co.terms[0].parts] == \
        ['ZPE', 'thermal enthalpy', '-T*S']
    assert co.G == pytest.approx(1.923, abs=1e-3)
    site = analysis.get('s')
    assert site.G == 0.0 and not site.flags
    text = str(analysis)
    assert 'gas: shomate_gas' in text and 'thermal enthalpy' in text
    assert 'GeneralizedLinearScaler' in text
    wide = analysis.species_rows()
    row = [r for r in wide if r['species'] == 'CO_g'][0]
    assert row['E'] + row['gas'] + row['adsorbate'] == \
        pytest.approx(row['G'], abs=1e-9)
    long_rows = [r for r in analysis.as_rows() if r['species'] == 'CO_g']
    assert sum(r['value'] for r in long_rows if r['counted']) == \
        pytest.approx(co.G, abs=1e-9)


def test_unrecorded_change_is_reported(co_model):
    point = co_model.rate_map[4][0]
    explainer = ModelExplainer(co_model)
    _quiet(explainer.explain_corrections, point)
    # corrections are cached for an unchanged thermodynamic state, so a
    # change made behind ThermoCorrections' back survives the next call
    co_model._correction_dict['CO_s'] += 0.1
    try:
        analysis = _quiet(explainer.explain_corrections, point)
        co = analysis.get('CO_s')
        assert co.terms[-1].mode == 'unattributed'
        assert co.terms[-1].value == pytest.approx(0.1)
        assert co.E + co.correction == pytest.approx(co.G, abs=1e-9)
        assert any('outside the recorded stages' in f for f in co.flags)
    finally:
        co_model._correction_dict['CO_s'] -= 0.1


@pytest.mark.parametrize('name', ['HER', 'ORR_thermo'])
def test_explain_corrections_electrochemical(name, tmp_path):
    model = build_model(name, tmp_path)
    analysis = _quiet(ModelExplainer(model).explain_corrections,
                      model.rate_map[0][0])
    _check_corrections(model, analysis)
    assert 'U' in analysis.conditions
    if name == 'HER':
        # transition states without frequencies are averaged
        ts = analysis.get('pe-H_s')
        assert any('average of its initial and final' in f
                   for f in ts.flags)
        assert analysis.get('H2_g').terms[0].parts is not None  # ideal_gas
    else:
        modes = [m for _, m in analysis.modes]
        assert 'double_layer_henry' in modes
        assert 'generate_echem_TS_energies' in modes
        ts = [s for s in analysis.species if s.name.startswith('echemTS')][0]
        assert ts.E == 0
        assert ts.terms[-1].replaced and ts.terms[-1].value == ts.G
        assert all(t.superseded for t in ts.terms[:-1])
        assert any('barrier 0.26 eV' in f for f in ts.flags)
        assert '(replaces earlier terms)' in str(analysis)
