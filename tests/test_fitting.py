"""catmap.fitting: predictions against catmap runs, derivatives against
differences, and fits to synthetic data."""
import contextlib
import io
import shutil

import numpy as np
import pytest

import tutorial_models as tm
from catmap import ReactionModel
from catmap.fitting import SITE_DENSITY, Fit, _soft
from catmap.solvers.float64_solver import Float64Solver

THERMAL = 'CO_oxidation_TP_descriptors'
HER = 'alkaline_HER_pH13_Pt'


def load(name, workdir, monkeypatch, **attrs):
    """A model that has not been run."""
    spec = tm.MODELS[name]
    source = spec.get('root', tm.TUTORIALS) / spec['dir']
    for f in [spec['mkm']] + spec.get('files', []):
        shutil.copy(source / f, workdir)
    mkm = workdir / spec['mkm']
    mkm.write_text(''.join('{} = {!r}\n'.format(*kv) for kv in spec.get(
        'mkm_vars', {}).items()) + mkm.read_text())
    monkeypatch.chdir(workdir)
    with contextlib.redirect_stdout(io.StringIO()):
        model = ReactionModel(setup_file=spec['mkm'])
    for k, v in {**spec.get('attrs', {}), **attrs}.items():
        setattr(model, k, v)
    return model


def run(model, corner, other, resolution=2):
    """Production rates and coverages from a normal catmap run between
    two corners of descriptor space, in a dictionary."""
    model.descriptor_ranges = [list(r) for r in zip(corner, other)]
    model.resolution = resolution
    model.output_variables = ['coverage', 'rate', 'production_rate']
    with contextlib.redirect_stdout(io.StringIO()):
        model.run()
    coverages = {tuple(map(float, d)): c for d, c in model.coverage_map}
    return {tuple(map(float, d)): (r, coverages[tuple(map(float, d))])
            for d, r in model.production_rate_map}


def thermal_rows():
    return [{'temperature': T, 'p:CO_g': co, 'p:O2_g': o2,
             'rate:CO2_g': 1., 'error': 0.05}
            for T in (440., 500., 560., 600.)
            for co, o2 in ((.01, .1), (.05, .1), (.2, .1), (.05, .02),
                           (.05, .5))]


def her_rows():
    return [{'voltage': v, 'pH': pH, 'current': -1., 'error': 0.05}
            for pH in (12., 13., 14.)
            for v in np.arange(-1.05, -.74, .05).round(3)]


def synthetic(model, rows, column, shifts, parameters, noise=True, **options):
    """Put the rates of the model with known shifts into the rows."""
    fit = Fit(model, rows, parameters, **options)
    x = np.array([shifts.get(n, 0.) for n in fit.names])
    values, problems = fit.predict(x)
    assert not any(problems)
    random = np.random.default_rng(1)
    for row, y in zip(rows, values):
        row[column] = y*10**(random.normal(0, row['error']) if noise else 0.)
    return rows


THERMAL_SHIFTS = {'CO_s': .03, 'O_s': .06, 'O-CO_s': -.02, 'O-O_s': -.05,
                  SITE_DENSITY: .2}
HER_PARAMETERS = {'H_a': .1, 'H-H_a': .1, 'H2O-ele_a': .1, 'H2OHele_a': .1,
                  'H_a&H_a': .1}
HER_SHIFTS = {'H_a': .05, 'H-H_a': -.06, 'H2O-ele_a': .07, 'H2OHele_a': .04,
              'H_a&H_a': -.03, SITE_DENSITY: .1}


@pytest.mark.parametrize('solver', ['SteadyStateSolver', 'Float64Solver'])
def test_predictions_match_a_run(solver, tmp_path, monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch)
    if solver == 'Float64Solver':
        model.solver = Float64Solver(model)
    results = run(model, (400., -8.), (1000., 3.), resolution=6)
    assert len(results) > 5
    rows = [{'temperature': T, 'logPressure': p, 'rate:CO2_g': 1.,
             'coverage:CO_s': .5, 'coverage:s': .5,
             'error:rate:CO2_g': .1, 'error:coverage:CO_s': .1,
             'error:coverage:s': .1} for T, p in results]
    model = load(THERMAL, tmp_path, monkeypatch, coverage_map=None)
    values, problems = Fit(model, rows, .1, site_density_factor=1).predict()
    assert not any(problems)
    g = model.gas_names.index('CO2_g')
    a = model.adsorbate_names.index('CO_s')
    expected = np.array([[float(r[g]), float(c[a]), float(c[-1])]
                         for r, c in results.values()])
    np.testing.assert_allclose(values.reshape(-1, 3), expected, rtol=1e-8)


def test_pressures_match_a_run(tmp_path, monkeypatch):
    """p:<gas> columns, also where only a pressure changes."""
    rows = [{'p:CO_g': p, 'rate:CO2_g': 1., 'error': .1} for p in (1., .5)]
    surface = 'Pt'
    got = Fit(load('CO_oxidation_interactions', tmp_path, monkeypatch), rows,
              .1, site_density_factor=1, surface=surface).predict()[0]
    expected = []
    for p in (1., .5):
        model = load('CO_oxidation_interactions', tmp_path, monkeypatch,
                     data_file='none.pkl', log_file='none.log')
        model.species_definitions['CO_g']['pressure'] = p
        model.solver = Float64Solver(model)
        i = model.surface_names.index(surface)
        point = [model.species_definitions[d]['formation_energy'][i]
                 for d in model.descriptor_names]
        results = run(model, point, [x + .1 for x in point])
        expected.append(results[tuple(point)][0][
            model.gas_names.index('CO2_g')])
        (tmp_path / 'none.pkl').unlink()
    np.testing.assert_allclose(got, expected, rtol=1e-8)
    assert got[0] != pytest.approx(got[1])


CASES = {
    'thermal': (THERMAL, thermal_rows, .1, {}),
    'HER': (HER, her_rows, HER_PARAMETERS, dict(site_density=1.5e15)),
    # energies from scaling relations, first- and second-order interactions
    'interactions': (
        'CO_oxidation_interactions',
        lambda: [{'temperature': T, 'p:CO_g': p, 'rate:CO2_g': 1.,
                  'coverage:CO_s': .5, 'error:rate:CO2_g': .1,
                  'error:coverage:CO_s': .02}
                 for T, p in ((500., 1.), (600., .1))],
        {'CO_s': .1, 'O_s': .1, 'O-CO_s': .1, 'CO_s&CO_s': .1,
         'O-CO_s&CO_s': .1}, dict(surface='Pt')),
    'second order': (
        'EtOH_second_order',
        lambda: [{'temperature': T, 'logPressure': 1., 'rate:CH4_g': 1., 'error': .1}
                 for T in (500., 550.)], dict(dict.fromkeys(
            ('CO_s', 'OH_s', 'H-CO_s', 'CO_s&CO_s', 'CO_s&H_h'), .1)), {}),
}


@pytest.mark.parametrize('case', CASES)
def test_derivatives(case, tmp_path, monkeypatch):
    name, rows, parameters, options = CASES[case]
    model = load(name, tmp_path, monkeypatch)
    fit = Fit(model, rows(), parameters, site_density_factor=2, **options)
    x = np.random.default_rng(3).normal(0, .02, len(fit.names))
    _, jacobian, problems = fit._evaluate(x)
    assert not any(problems)
    assert np.abs(jacobian).max() > 1e-3
    h = 1e-5
    for k, e in enumerate(np.eye(len(x))*h):
        change = (fit._evaluate(x + e)[0] - fit._evaluate(x - e)[0])/(2*h)
        np.testing.assert_allclose(jacobian[:, k], change, rtol=1e-5,
                                   atol=1e-5, err_msg=fit.names[k])


def _recovers(result, shifts):
    for name in result.names:
        assert abs(result.shifts[name] - shifts.get(name, 0.)) < \
            3*result.uncertainties[name], name


def test_recovers_thermal(tmp_path, monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch)
    options = dict(site_density_factor=2)
    rows = synthetic(model, thermal_rows(), 'rate:CO2_g', THERMAL_SHIFTS, .1,
                     **options)
    result = Fit(model, rows, .1, **options).run()
    _recovers(result, THERMAL_SHIFTS)
    assert result.uncertainties['CO_s'] < .01
    assert not result.other_minima and not result.failed_starts
    # only the barrier between O* and O-CO* matters
    text = result.summary()
    assert 'joint change of O_s (+), O-CO_s (+)' in text or \
        'joint change of CO_s' in text
    assert 'O-O_s and log10(site density) can not be separated' in text


def test_recovers_her(tmp_path, monkeypatch):
    model = load(HER, tmp_path, monkeypatch)
    options = dict(site_density_factor=2, site_density=1.5e15)
    rows = synthetic(model, her_rows(), 'current', HER_SHIFTS,
                     HER_PARAMETERS, **options)
    result = Fit(model, rows, HER_PARAMETERS, **options).run(starts=4)
    _recovers(result, HER_SHIFTS)
    # hardly any current goes through the Heyrovsky step
    assert any(w.startswith('H2OHele_a is not determined')
               for w in result.warnings)


def test_robust(tmp_path, monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch)
    options = dict(site_density_factor=1)
    rows = synthetic(model, thermal_rows(), 'rate:CO2_g',
                     dict(THERMAL_SHIFTS, **{SITE_DENSITY: 0}), .1, **options)
    for i in (2, 9, 16):
        rows[i]['rate:CO2_g'] *= 10
    results = [Fit(model, rows, .1, robust=robust, **options).run(starts=1)
               for robust in (False, True)]
    errors = [max(abs(r.shifts[n] - THERMAL_SHIFTS[n])/r.uncertainties[n]
                  for n in r.names) for r in results]
    assert errors[1] < 3 < errors[0]
    z = np.array([-5., -1e-9, 0., 1e-9, 1., 30.])
    soft, slope = _soft(z)
    np.testing.assert_allclose(soft**2, 2*(np.sqrt(1 + z*z) - 1), atol=1e-15)
    np.testing.assert_allclose(
        slope, (_soft(z + 1e-6)[0] - _soft(z - 1e-6)[0])/2e-6, atol=1e-8)


def _public(model):
    return {k: repr(v) for k, v in model.__dict__.items()
            if not callable(v) and k not in model._classes}


def test_model_unchanged_until_applied(tmp_path, monkeypatch):
    model = load(HER, tmp_path, monkeypatch)
    point, other = (-.9, 13.), (-.8, 14.)
    g = model.gas_names.index('H2_g')
    first = float(run(model, point, other)[point][0][g])
    before = _public(model)
    options = dict(site_density_factor=1, site_density=1.5e15)
    rows = synthetic(model, her_rows(), 'current', HER_SHIFTS,
                     HER_PARAMETERS, noise=False, **options)
    result = Fit(model, rows, HER_PARAMETERS, **options).run(starts=1)
    assert _public(model) == before

    result.apply(model)
    result.apply(model)  # the same shifts, not twice as much
    second = float(run(model, point, other)[point][0][g])
    check = Fit(load(HER, tmp_path, monkeypatch), [
        {'voltage': point[0], 'pH': point[1], 'rate:H2_g': 1., 'error': .1}],
        HER_PARAMETERS, site_density_factor=1)
    expected = check.predict([result.shifts[n] for n in check.names])[0][0]
    assert second == pytest.approx(expected, rel=1e-7)
    assert second != pytest.approx(first, rel=1e-2)
    # a further fit starts from the fitted energies
    again = Fit(model, rows, HER_PARAMETERS, **options)
    np.testing.assert_allclose(
        again.predict()[0], [t['predicted'] for t in result.table], rtol=1e-7)
    # and the setup file can have them
    mkm = tmp_path / tm.MODELS[HER]['mkm']
    shutil.copy(mkm, tmp_path / 'fitted.mkm')
    with open(tmp_path / 'fitted.mkm', 'a') as f:
        f.write('\n' + result.setup_text() + '\ndata_file = "new.pkl"\n')
    with contextlib.redirect_stdout(io.StringIO()):
        new = ReactionModel(setup_file='fitted.mkm')
    assert float(run(new, point, other)[point][0][g]) == pytest.approx(second, rel=1e-4)


def test_data_formats(tmp_path, monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch)
    (tmp_path / 'rates.csv').write_text(
        '# from the lab book\n'
        'temperature, p:CO_g, p:O2_g, rate:CO2_g, coverage:CO_s, '
        'error:rate:CO2_g, error:coverage:CO_s, #sample\n'
        '500, 0.1, 0.1, 2, , 0.1, , 7\n'
        '500, 0.1, 0.1, 2, 0.5, 0.1, 0.05, 8\n')
    fit = Fit(model, 'rates.csv', .1, site_density_factor=2)
    assert [y.name for y in fit.measurements] == [
        'rate:CO2_g', 'rate:CO2_g', 'coverage:CO_s']
    columns = {'temperature': [500.], 'p:CO_g': [.1], 'p:O2_g': [.1],
               'rate:CO2_g': [2.], 'error': [.1]}
    np.testing.assert_allclose(
        Fit(model, columns, .1, site_density_factor=2).predict()[0],
        fit.predict()[0][:1])


@pytest.mark.parametrize('row, parameters, options, message', [
    ({'temprature': 500.}, .1, {}, 'Unknown column'),
    ({'p:N2_g': 1.}, .1, {}, 'Unknown column'),
    ({'temperature': None}, .1, {}, 'descriptor temperature'),
    ({'error': None}, .1, {}, 'no positive error'),
    ({'rate:CO2_g': 0.}, .1, {}, 'no logarithm'),
    ({}, {'CO': .1}, {}, "'CO' is not one of"),
    ({}, {'CO_s': 0.}, {}, 'must be positive'),
    ({}, {'CO_s&CO_s': .1}, {}, 'no adsorbate interactions'),
    ({}, .1, {'site_density_factor': None}, 'site_density_factor'),
    ({'rate:O2_g': 1., 'error:rate:O2_g': .1, 'error:rate:CO2_g': .1}, .1, {},
     None),
])
def test_input_errors(row, parameters, options, message, tmp_path,
                      monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch, temperature=None)
    rows = [dict(thermal_rows()[0], **row)]
    options = dict(dict(site_density_factor=2), **options)
    if message is None:  # the wrong sign: O2 is consumed
        with pytest.raises(ValueError, match='not the same sign'):
            Fit(model, rows, parameters, **options).run(starts=2)
        return
    with pytest.raises(ValueError, match=message):
        Fit(model, rows, parameters, **options)


def test_zero_self_interaction(tmp_path, monkeypatch):
    model = load('CO_oxidation_interactions', tmp_path, monkeypatch)
    rows = [{'rate:CO2_g': 1., 'error': .1}]
    with pytest.raises(ValueError, match='exactly 0'):
        Fit(model, rows, {'O_s&O_s': .1}, site_density_factor=1, surface='Pt')


def test_steps_with_several_molecules(tmp_path, monkeypatch):
    """Rates count every molecule of a step, and currents every electron."""
    model = load('COR_C2_Cu100_pH13', tmp_path, monkeypatch)
    rows = [{'voltage': -1.2, 'temperature': 300., 'current': -1., 'rate:ele_g': -1.,
             'error:current': .1, 'error:rate:ele_g': .1}]
    fit = Fit(model, rows, .1, site_density_factor=1, site_density=1e15)
    (current, electrons), problems = fit.predict()
    assert not any(problems)
    assert current == pytest.approx(electrons*1.602176634e-19*1e15*1000)
    net = fit.model.solver._float64_network
    g = net.gases.index('ele_g')
    assert (net.tof[g] != net.gas_net[g]).any()
    out = fit.backend.evaluate(fit.inputs)
    # from the net rates of the steps
    solver = fit.model.solver
    solver._numbers = np.exp(out['ln_theta'][0]/2)
    solver.gas_pressures = np.exp(fit.inputs['ln_p'][0])
    rates = solver.get_rate(list(fit.inputs['parameters'][0]))
    assert electrons == pytest.approx(net.gas_net[g] @ np.array(rates))


def test_entropies(tmp_path, monkeypatch):
    """Derivatives, recovery, start values, and a run with the result."""
    shifts = dict(THERMAL_SHIFTS, **{'S(O-CO_s)': -.0008, 'S(O-O_s)': .0003})
    options = dict(site_density_factor=2, entropies=.001)
    model = load(THERMAL, tmp_path, monkeypatch)
    rows = synthetic(model, thermal_rows(), 'rate:CO2_g', shifts, .1,
                     **options)
    fit = Fit(model, rows, .1, **options)
    assert fit.names[-3:] == ['S(O-CO_s)', 'S(O-O_s)', SITE_DENSITY]
    x = np.array([shifts.get(n, 0.) for n in fit.names])
    jacobian = fit._evaluate(x)[1]
    for k in (-3, -2):
        e = np.zeros(len(x))
        e[k] = 1e-7
        change = (fit._evaluate(x + e)[0] - fit._evaluate(x - e)[0])/2e-7
        np.testing.assert_allclose(jacobian[:, k], change, rtol=1e-4,
                                   atol=1e-2)
    result = fit.run(starts=2)
    _recovers(result, shifts)
    energy = model.species_definitions['CO_s']['formation_energy'][0]
    assert result.start['CO_s'] == energy
    assert result.values['CO_s'] == energy + result.shifts['CO_s']
    assert 'S(O-CO_s)' in result.summary()

    # a run with the applied result gives the rates of the fit
    result.apply(model)
    again = Fit(model, rows, .1, **options)
    np.testing.assert_allclose(
        again.predict()[0]*10**result.shifts[SITE_DENSITY],
        [t['predicted'] for t in result.table], rtol=1e-7)
    for n in ('O-CO_s', 'S(O-CO_s)'):
        assert again.start[n] == pytest.approx(result.values[n], abs=1e-9)
    check = Fit(model, [{'temperature': T, 'logPressure': -1.,
                         'rate:CO2_g': 1., 'error': .1}
                        for T in (500., 600.)], .1, site_density_factor=1)
    model.solver = Float64Solver(model)
    results = run(model, (500., -1.), (600., 0.))
    g = model.gas_names.index('CO2_g')
    np.testing.assert_allclose(
        check.predict()[0],
        [float(results[T, -1.][0][g]) for T in (500., 600.)], rtol=1e-7)


def test_entropy_shift_in_enthalpies(tmp_path, monkeypatch):
    """G = H - T*S also with entropy_shifts."""
    dS = {'O-CO_s': -.0008}
    model = load(THERMAL, tmp_path, monkeypatch, coverage_map=None)
    fit = Fit(model, thermal_rows()[:1], .1, site_density_factor=1)
    scaler, point, T = fit.model.scaler, [500., -1.], 500.
    before = [dict(f(point)) for f in (
        scaler.get_free_energies, scaler.get_total_enthalpies,
        scaler.get_entropies)]
    fit.model.entropy_shifts = dS
    fit.model.entropy_shift_temperature = 300.
    after = [dict(f(point)) for f in (
        scaler.get_free_energies, scaler.get_total_enthalpies,
        scaler.get_entropies)]
    change = [float(a['O-CO_s'] - b['O-CO_s'])
              for a, b in zip(after, before)]
    np.testing.assert_allclose(change, [.16, -.24, -.0008], atol=1e-12)


def test_no_entropy_effect_at_model_temperature(tmp_path, monkeypatch):
    """The free energies of the model already have their entropy."""
    model = load(HER, tmp_path, monkeypatch)
    rows = [dict(her_rows()[0], temperature=T) for T in (280., 300., 320.)]
    options = dict(site_density_factor=1, site_density=1.5e15)
    fit = Fit(model, rows, HER_PARAMETERS, entropies=.001, **options)
    assert fit.reference_temperature == model.temperature == 300.
    x = np.array([-.001*n.startswith('S(') for n in fit.names])
    ratio = fit.predict(x)[0]/fit.predict()[0]
    assert ratio[1] == pytest.approx(1., abs=1e-12)
    assert ratio[0] > 1.5 and ratio[2] < 1/1.5


def test_entropies_need_temperatures(tmp_path, monkeypatch):
    model = load(THERMAL, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='different temperatures'):
        Fit(model, thermal_rows()[:3], .1, site_density_factor=2,
            entropies=.001)
