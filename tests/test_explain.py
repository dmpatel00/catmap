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


# ------------------------------------------------------------ explain_tof

def test_explain_tof(co_model):
    explainer = ModelExplainer(co_model)
    for point, ref in co_model.rate_map:
        analysis = _quiet(explainer.explain_tof, point)
        rates = [float(r) for r in ref]
        tof = dict((g.name, float(g.tof)) for g in analysis.gases)
        scale = max(abs(r) for r in rates) or 1.0
        assert tof['CO2_g'] == pytest.approx(rates[2], abs=1e-12 * scale)
        assert tof['CO_g'] == pytest.approx(-rates[0], abs=1e-12 * scale)
        assert tof['O2_g'] == pytest.approx(-rates[1], abs=1e-12 * scale)
    analysis = _quiet(explainer.explain_tof, co_model.rate_map[4][0])
    co2 = analysis.get('CO2_g')
    assert co2.equation == 'TOF(CO2_g) = + r[2]'
    assert co2.role == 'produced' and analysis.get('O2_g').role == 'consumed'
    assert co2.shares() == [1.0] and not co2.flags
    assert co2.rate_control is None       # not in output_variables
    text = str(analysis)
    assert 'CO2_g: TOF(CO2_g) = + r[2]' in text
    assert [r['gas'] for r in analysis.as_rows()] == ['CO2_g', 'CO_g', 'O2_g']
    one = _quiet(explainer.explain_tof, co_model.rate_map[4][0], gases='CO_g')
    assert [g.name for g in one.gases] == ['CO_g']
    with pytest.raises(ValueError, match='Not gases of this model'):
        explainer.explain_tof(co_model.rate_map[4][0], gases=['CO_s'])
    shifted = _quiet(explainer.explain_tof, co_model.rate_map[4][0],
                     energy_shifts={'O-CO_s': -0.2}, resolve=True)
    assert float(shifted.get('CO2_g').tof) > 10 * float(co2.tof)
    assert 'What-if:' in str(shifted)


def _co_variant(work, replace, **attrs):
    src = TUTORIALS / '2-creating_microkinetic_model'
    shutil.copy(src / 'energies.txt', work)
    text = (src / 'CO_oxidation.mkm').read_text()
    for old, new in replace:
        assert old in text
        text = text.replace(old, new)
    (work / 'CO_oxidation.mkm').write_text(text)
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


def test_tof_counts_each_step_once(tmp_path):
    """CO adsorbing in pairs: CatMAP's TOF for CO is -r[0], although each
    step consumes 2 CO; the explanation says so."""
    m = _co_variant(tmp_path, [("               '*_s + CO_g -> CO*', ",
                                "               '2*_s + 2CO_g -> 2CO*', ")])
    explainer = ModelExplainer(m)
    analysis = _quiet(explainer.explain_tof, [3.0, 1.75])
    co, co2 = analysis.get('CO_g'), analysis.get('CO2_g')
    assert co.terms[0].count == 2
    assert float(co.tof) == pytest.approx(-0.5 * float(co2.tof), rel=1e-8)
    assert any('counts its rate once' in f and '2 x r' in f
               for f in co.flags)
    assert not co2.flags
    # at [-1.0, 1.75] the TOFs are below the solver's residual
    tiny = _quiet(explainer.explain_tof, [-1.0, 1.75])
    assert any('not resolve' in f for f in tiny.get('CO2_g').flags)


def test_tof_rate_control(tmp_path):
    m = _co_model(tmp_path, output_variables=['coverage', 'rate',
                                              'rate_control'])
    point = m.rate_map[4][0]
    analysis = _quiet(ModelExplainer(m).explain_tof, point)
    drc = dict(analysis.get('CO2_g').rate_control)
    names = m.index_map()['surface_species']
    ref = [row for pt, row in m.rate_control_map
           if list(pt) == list(point)][0][list(m.gas_names).index('CO2_g')]
    for sp, value in drc.items():
        assert value == pytest.approx(float(ref[names.index(sp)]))
    assert 'degree of rate control' in str(analysis)
    # not shown for what-ifs (the map is for the unmodified model)
    shifted = _quiet(ModelExplainer(m).explain_tof, point,
                     energy_shifts={'O_s': 0.1})
    assert shifted.get('CO2_g').rate_control is None


# ------------------------------------------- re-loaded models and the CLI

@pytest.fixture(scope='module')
def co_log(tmp_path_factory):
    """Directory with CO_oxidation.log and its data file from a run."""
    work = tmp_path_factory.mktemp('log')
    _co_model(work)
    assert (work / 'CO_oxidation.log').exists()
    return work


def test_explain_reloaded_log(co_log, co_model):
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m = ReactionModel(setup_file='CO_oxidation.log')
            with pytest.raises(ValueError, match='model.run'):
                ModelExplainer(m).explain_rates([1.0, 1.75])
            m.run()     # re-loaded: sets up numerics, does not re-solve
        point = co_model.rate_map[4][0]
        ours = _quiet(ModelExplainer(m).explain_rates, point)
        ref = _quiet(ModelExplainer(co_model).explain_rates, point)
        assert ours.as_rows() == ref.as_rows()
    finally:
        os.chdir(cwd)


def test_cli_explain(co_log, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        cli.main('explain CO_oxidation.log --point=1.0,1.75 --tof '
                 '--gas=CO2_g')
        out = capsys.readouterr().out
        assert 'TOF(CO2_g) = + r[2]' in out and 'CO_g:' not in out
        cli.main('explain CO_oxidation.log --point=1.0,1.75 --rates '
                 '--shift=O-CO_s=-0.2 --resolve')
        out = capsys.readouterr().out
        assert 'O-CO_s shifted by -0.200 eV' in out
        assert 'coverages re-solved' in out
        cli.main('explain CO_oxidation.log --equations')
        out = capsys.readouterr().out
        assert 'Rate equations' in out and 'Step 2:' in out
        cli.main('explain CO_oxidation.log --point=1.0,1.75')
        out = capsys.readouterr().out
        for header in ['Model summary', 'Rate equations', 'Free energies at',
                       'Rates at', 'Turnover frequencies at']:
            assert header in out
        for bad in ['--rates', '--point=1 --rates', '--point=a,b --rates',
                    '--point=1,1.75 --shift=O_s --rates']:
            with pytest.raises(SystemExit):
                cli.main('explain CO_oxidation.log ' + bad)
            capsys.readouterr()
    finally:
        os.chdir(cwd)


def test_unsolvable_point_error(tmp_path):
    m = _co_variant(tmp_path, [("               '*_s + CO_g -> CO*', ",
                                "               '2*_s + 2CO_g -> 2CO*', ")])
    solved = [list(map(float, p)) for p, _ in m.coverage_map]
    assert [1.0, 1.75] not in solved   # the mapper failed here too
    with pytest.raises(ValueError, match='could not solve the steady state'):
        _quiet(ModelExplainer(m).explain_rates, [1.0, 1.75])


def test_summarize(co_model):
    summary = _quiet(ModelExplainer(co_model).summarize)
    modes = [(s.category, s.mode, s.automatic) for s in summary.stages]
    assert modes == [('gas', 'shomate_gas', False),
                     ('adsorbate', 'frozen_adsorbate', False),
                     ('pressure', 'static_pressure', False)]
    gas, _, pressure = summary.stages
    assert gas.parameters['temperature'] == co_model.temperature
    assert pressure.parameters['gas_pressures'] == dict(
        zip(co_model.gas_names, map(float, co_model.gas_pressures)))
    ts = dict(summary.transition_states)
    assert set(ts) == set(co_model.transition_state_names)
    assert ts['O-CO_s'].startswith('scaling: ')
    steps = sorted(i for _, s in summary.prefactors for i in s)
    assert steps == list(range(len(co_model.elementary_rxns)))
    assert summary.beta == {}
    text = str(summary)
    for header in ['Model summary', 'Thermodynamic corrections',
                   'Transition-state energies', 'Rate constants',
                   'gas_pressures', 'CO_g = 1']:
        assert header in text


def test_summarize_electrochemical(tmp_path):
    model = build_model('HER', tmp_path)
    summary = _quiet(ModelExplainer(model).summarize)
    echem = [s for s in summary.stages if s.category == 'electrochemical']
    assert echem[0].mode == model.electrochemical_thermo_mode
    # hbond_electrochemical builds on simple_electrochemical, so its
    # settings are listed too
    assert echem[0].parameters['voltage'] == model.voltage
    assert echem[0].parameters['beta'] == model.beta
    assert summary.beta['default'] == model.beta
    missing = dict(summary.missing_frequencies)
    assert 'pe-H_s' in missing and 'average' in missing['pe-H_s']
    assert 'beta (electrochemical symmetry factor)' in str(summary)


def test_energy_path(co_model):
    explainer = ModelExplainer(co_model)
    point = [1.0, 1.75]
    path = _quiet(explainer.energy_path, point)
    assert path.name == 'all steps'
    free = co_model.scaler.get_free_energies(point)
    E = dict(co_model._electronic_energy_dict)
    previous = path.levels[0]
    assert (previous.E, previous.G) == (0.0, 0.0)
    i = 1
    for n, rxn in enumerate(co_model.elementary_rxns):
        dG, Ga = co_model.get_rxn_energy(rxn, free)
        dE, _ = co_model.get_rxn_energy(rxn, E)
        if len(rxn) == 3:
            ts = path.levels[i]
            assert ts.kind == 'TS' and ts.step == n
            # the model's barrier, including the cap
            assert math.isclose(ts.G - previous.G, Ga, abs_tol=1e-9)
            i += 1
        state = path.levels[i]
        assert state.kind == 'state' and state.step == n
        assert math.isclose(state.G - previous.G, dG, abs_tol=1e-9)
        assert math.isclose(state.E - previous.E, dE, abs_tol=1e-9)
        previous = state
        i += 1
    # a step and its reverse come back to the start
    back = _quiet(explainer.energy_path, point, [1, -1])
    assert math.isclose(back.levels[-1].G, 0, abs_tol=1e-12)
    assert back.levels[-1].reverse
    for bad in ([0], [9], 'terraces'):
        with pytest.raises(ValueError):
            explainer.energy_path(point, bad)
    assert 'Energy path' in str(path)


def test_energy_path_capped(tmp_path):
    model = build_model('HER', tmp_path)
    path = _quiet(ModelExplainer(model).energy_path, [1.0, 3.0])
    capped = [l for l in path.levels if l.capped]
    assert [l.label for l in capped] == ['H-H_s + s']
    assert 'G_TS capped' in str(path)


def test_plots(co_model, tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    explainer = ModelExplainer(co_model)
    point = [1.0, 1.75]
    ax = _quiet(explainer.plot_corrections, point)
    analysis = explainer.explain_corrections(point)
    shown = [s for s in analysis.species
             if s.G is not None and s.kind != 'site']
    n_terms = sum(1 for s in shown for t in s.terms
                  if not t.superseded and t.value)
    assert len(ax.patches) == n_terms
    # frozen_adsorbate adds nothing, so it gets no legend entry
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ['gas', 'G - E']
    assert len(ax.get_yticklabels()) == len(shown)
    ax.figure.savefig(tmp_path / 'corrections.png')
    plt.close(ax.figure)
    ax = _quiet(explainer.plot_energy_path, point)
    path = explainer.energy_path(point)
    states = [l for l in path.levels if l.kind == 'state']
    assert len(ax.get_xticks()) == len(states)
    ax.figure.savefig(tmp_path / 'path.png')
    plt.close(ax.figure)


def test_cli_summary_path_plot(co_log, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        cli.main('explain CO_oxidation.log --summary')
        out = capsys.readouterr().out
        assert out.startswith('Model summary') and 'Rates at' not in out
        cli.main('explain CO_oxidation.log --point=1.0,1.75 --path '
                 '--mechanism=1,2,3')
        out = capsys.readouterr().out
        assert 'Energy path steps [1, 2, 3]' in out
        cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                 '--plot=explain.png')
        assert os.path.getsize('explain.png') > 0
        assert capsys.readouterr().out.strip() == ''
        with pytest.raises(SystemExit):
            cli.main('explain CO_oxidation.log --plot=x.png')
        capsys.readouterr()
    finally:
        os.chdir(cwd)


def test_number_format():
    import mpmath
    from catmap.analyze.explain import _fmt, _fmt_param
    assert _fmt(1.0) == '1.0' and _fmt(-3.0) == '-3.0' and _fmt(0.0) == '0.0'
    assert _fmt(1.75) == '1.75' and _fmt(1e-30) == '1e-30'
    assert _fmt(500) == '500' and _fmt(True) == 'True'
    assert _fmt(mpmath.mpf(1)) == '1.0'
    assert _fmt(mpmath.mpf('2.797e6')) == _fmt(2.797e6) == '2.797e+06'
    assert _fmt(mpmath.mpf('1e-400')) == '1.0e-400'
    assert _fmt_param({'a': 1.0, 'b': [2, 0.5]}) == 'a = 1.0, b = [2, 0.5]'


def test_point_between_solved_points(co_model):
    """A point that none of the first max_initial_guesses solved points
    leads to is solved from the others."""
    limit = co_model.max_initial_guesses
    assert limit == 3
    with pytest.raises(ValueError):
        _quiet(co_model.mapper.get_point_output, [1.0, 2.0])
    rates = _quiet(ModelExplainer(co_model).explain_rates, [1.0, 2.0])
    assert rates.steady_state_residual < 1e-40
    assert co_model.max_initial_guesses == limit


def test_report_numbers_keep_decimals(co_model):
    explainer = ModelExplainer(co_model)
    text = '\n'.join(str(x) for x in [
        _quiet(explainer.summarize),
        _quiet(explainer.explain_corrections, [1, 2]),
        _quiet(explainer.explain_tof, [1, 2])])
    assert 'O_s = 1.0, CO_s = 2.0' in text and '= 1, ' not in text
    assert 'T = 500.0 K' in text and '[-1.0, 3.0]' in text


def test_summary_marks_descriptor_settings(tmp_path):
    from test_echem_species import ALKALINE, run
    model = run(tmp_path, ALKALINE, 'input.mkm')   # voltage, temperature
    summary = _quiet(ModelExplainer(model).summarize)
    echem = [s for s in summary.stages if s.mode == 'simple_electrochemical']
    assert echem[0].parameters['voltage'].startswith('descriptor')
    assert echem[0].parameters['temperature'].startswith('descriptor')
    assert '  temperature      descriptor' in str(summary)


@pytest.fixture(scope='module')
def gc_work(tmp_path_factory):
    """The grand-canonical HER model with interactions of
    tutorials/explaining_models, run once: (directory, model)."""
    work = tmp_path_factory.mktemp('gc')
    src = TUTORIALS / 'explaining_models'
    for f in ['alkaline_HER_gc.mkm', 'input.txt']:
        shutil.copy(src / f, work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m = ReactionModel(setup_file='alkaline_HER_gc.mkm')
            m.run()
    finally:
        os.chdir(cwd)
    return work, m


def test_docs_example_gc_interactions(gc_work):
    """The numbers on docs/source/topics/explain_example.rst come from
    tutorials/explaining_models; keep them in step."""
    m = gc_work[1]
    explainer = ModelExplainer(m)
    point = [-1.0, 300.0]
    corrections = _quiet(explainer.explain_corrections, point)
    rates = _quiet(explainer.explain_rates, point)
    tof = _quiet(explainer.explain_tof, point, gases=['H2_g'])
    what_if = _quiet(explainer.explain_tof, point, gases=['H2_g'],
                     energy_shifts={'H_s': 0.1}, resolve=True)
    path = _quiet(explainer.energy_path, point, [1, 1, 2])
    doc = (Path(__file__).parent.parent / 'docs' / 'source' / 'topics' /
           'explain_example.rst').read_text()
    for quoted in [
            'electrochemical: grand_canonical                -0.150',
            'electrochemical: grand_canonical                +0.800',
            'H_s              adsorbate             0.000  (+0.490 from '
            'interactions)   theta = 0.4952',
            'H2O-ele_s        transition state      1.345  (+0.245 from '
            'interactions)',
            '= 5.002e+06 - 794.1 = 5.001e+06 1/s',
            '= 1.533e+12 - 1.533e+12 = 2.501e+06 1/s',
            'H2_g: TOF(H2_g) = + r[1] = 2.501e+06 1/s',
            '0     [TS] H2O-ele_s                         0.300     0.100'
            '     0.345    +0.245',
            '0     H_s + OH_g                            -0.680    -1.432'
            '    -0.451    +0.981']:
        assert quoted in doc, quoted
        assert any(quoted in str(r) for r in
                   (corrections, rates, tof, path)), quoted
    assert 'TOF(H2_g) = + r[1] = 1.72e+07 1/s' in str(what_if)
    shifted = _quiet(explainer.explain_rates, point,
                     energy_shifts={'H_s': 0.1}, resolve=True)
    assert '0.4477' in str(shifted) and 'G_af = 0.298 eV' in str(shifted)


def _path_barriers(path):
    """(step, reverse, barrier) of every TS on a path."""
    out = []
    for prev, level in zip(path.levels, path.levels[1:]):
        if level.kind == 'TS':
            out.append((level.step, level.reverse, level.G - prev.G))
    return out


def test_energy_path_with_interactions(gc_work):
    m = gc_work[1]
    explainer = ModelExplainer(m)
    point = [-1.0, 300.0]
    path = _quiet(explainer.energy_path, point, [1, 1, 2])
    assert path.interactions     # default for an interaction model
    rates = _quiet(explainer.explain_rates, point)
    G_af = {s.index: s.G_af for s in rates.steps}
    for step, reverse, barrier in _path_barriers(path):
        assert not reverse
        assert math.isclose(barrier, G_af[step], abs_tol=1e-9)
    # G0 is the path without interactions
    plain = _quiet(explainer.energy_path, point, [1, 1, 2],
                   interactions=False)
    assert not plain.interactions
    for a, b in zip(path.levels, plain.levels):
        assert math.isclose(a.G0, b.G, abs_tol=1e-9)
        assert math.isclose(a.E, b.E, abs_tol=1e-12)
    # one H_s after the first Volmer step: its interaction energy
    H = next(s for s in rates.species if s['name'] == 'H_s')
    assert math.isclose(path.levels[2].G - path.levels[2].G0,
                        H['G'] - H['G0'], abs_tol=1e-9)
    assert math.isclose(path.coverages['H_s'], H['coverage'])
    assert 'G - G0' in str(path) and 'theta(H_s) = 0.4952' in str(path)
    assert '-0.000' not in str(path)
    # a what-if path has the barriers of the what-if rates
    shifted = _quiet(explainer.energy_path, point, [1, 1, 2],
                     energy_shifts={'H_s': 0.1}, resolve=True)
    shifted_rates = _quiet(explainer.explain_rates, point,
                           energy_shifts={'H_s': 0.1}, resolve=True)
    G_af = {s.index: s.G_af for s in shifted_rates.steps}
    for step, _, barrier in _path_barriers(shifted):
        assert math.isclose(barrier, G_af[step], abs_tol=1e-9)
    assert any('H_s shifted' in n for n in shifted.notes)


def test_plot_corrections_with_interactions(gc_work):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m = gc_work[1]
    explainer = ModelExplainer(m)
    point = [-1.0, 300.0]
    rates = _quiet(explainer.explain_rates, point)
    G = {s['name']: s['G'] for s in rates.species}
    analysis = explainer.explain_corrections(point)
    ax = _quiet(explainer.plot_corrections, point)
    rows = [s for s in analysis.species
            if s.G is not None and s.kind != 'site']
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert 'H_s  (E = -0.34, theta = 0.50)' in labels
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ['electrochemical', 'interactions', 'G - E']
    # the diamonds are at G - E with interactions
    diamonds = [l for l in ax.get_lines() if l.get_marker() == 'D']
    for s, d in zip(rows, diamonds):
        assert math.isclose(d.get_xdata()[0], G[s.name] - s.E,
                            abs_tol=1e-9), s.name
    plt.close(ax.figure)
    ax = _quiet(explainer.plot_corrections, point, interactions=False)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ['electrochemical', 'G - E']
    plt.close(ax.figure)
    ax = _quiet(explainer.plot_corrections, point,
                energy_shifts={'H_s': 0.1})
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert 'what-if shift' in legend
    plt.close(ax.figure)
    ax = _quiet(explainer.plot_energy_path, point, [1, 1, 2])
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ['G (with interactions)', 'G without interactions',
                      'E (electronic energy)']
    plt.close(ax.figure)


def test_cli_path_interactions(gc_work, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(gc_work[0])
    try:
        cli.main('explain alkaline_HER_gc.log --point=-1.0,300.0 --path '
                 '--mechanism=1,1,2')
        assert 'G - G0' in capsys.readouterr().out
        cli.main('explain alkaline_HER_gc.log --point=-1.0,300.0 --path '
                 '--mechanism=1,1,2 --no-interactions')
        out = capsys.readouterr().out
        assert 'G - G0' not in out and 'no adsorbate interactions' in out
        cli.main('explain alkaline_HER_gc.log --point=-1.0,300.0 --path '
                 '--mechanism=1,1,2 --shift=H_s=0.1 --resolve')
        assert 'what-if: H_s shifted' in capsys.readouterr().out
    finally:
        os.chdir(cwd)
