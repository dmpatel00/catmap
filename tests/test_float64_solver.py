"""Float64Solver against the stored references, against mpmath with 150
digits, and its automatic derivatives against differences."""
import contextlib
import io
import os
import shutil
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

import tutorial_models as tm
from catmap.dual import Dual

CONFIG = Path(__file__).parent / 'config'
# Allowed error of central differences to energies in models with transition
# states that are level with an end state. The derivatives jump there (by up
# to 1 in the ORR models, see test_level_transition_state).
LEVEL = {'ORR_thermo': None, 'ORR_scaling': None, 'COR_C2_Cu100_pH13': 1e-4}
FAST = [name for name in tm.MODELS if 'fast' in tm.tiers(name)]
R = 8.31447e-3/96.485307  # eV/K, as in get_apparent_activation_energy


def _run(name, workdir, monkeypatch, attrs=None, setup=None, **mkm_vars):
    """Results and model of a tutorial model, by default with Float64Solver."""
    spec = dict(tm.MODELS[name])
    spec.pop('ramp', None)  # not needed by this solver
    spec['mkm_vars'] = dict(spec.get('mkm_vars', {}), **mkm_vars)
    spec['fast'] = dict(spec['fast'] or {}, **(attrs or {}))
    monkeypatch.setitem(tm.MODELS, name, spec)
    models = []
    collect = tm.collect
    monkeypatch.setattr(tm, 'collect',
                        lambda model: models.append(model) or collect(model))
    workdir.mkdir()
    try:
        return tm.run_model(name, workdir, 'fast'), models[0]
    finally:
        monkeypatch.undo()


def _float64(name, tmp_path, monkeypatch, **kwargs):
    return _run(name, tmp_path / 'float64', monkeypatch,
                solver='Float64Solver', **kwargs)


def _at(model, descriptors):
    """Parameters at a descriptor point, which becomes the current one."""
    model._descriptors = list(descriptors)
    model.mapper._descriptors = list(descriptors)
    return list(model.scaler.get_rxn_parameters(list(descriptors)))


class HighPrecision:
    """The same model solved with mpmath in 150 digits, starting from the
    results of a Float64Solver model."""

    def __init__(self, name, model, workdir, monkeypatch):
        (d1, d2), _ = model.numbers_map[0]
        _, self.model = _run(
            name, workdir, monkeypatch, attrs=dict(
                descriptor_ranges=[[d1, d1], [d2, d2]], resolution=[1, 1],
                coverage_map=model.coverage_map[:1],
                numbers_map=model.numbers_map[:1],
                decimal_precision=150, tolerance=1e-100))
        self.solver = self.model.solver

    def parameters(self, descriptors):
        return [mp.mpf(p) for p in _at(self.model, descriptors)]

    def tof(self, parameters, numbers):
        self.solver.get_coverage(parameters, [mp.mpf(x) for x in numbers])
        self.solver.get_rate(parameters)
        return list(self.solver.get_turnover_frequency(parameters))

    def check(self, model, descriptors, numbers):
        """Compare coverages, net rates and TOFs with those of `model`."""
        p = _at(model, descriptors)
        solver = model.solver
        coverages = solver.get_coverage(p, numbers)
        rates, tof = solver.get_rate(p), solver.get_turnover_frequency(p)
        p = self.parameters(descriptors)
        tof_ref = self.tof(p, numbers)
        # smaller rates than this are rounding, also with 150 digits
        noise = 1e-90*max(solver.get_directional_rates(p))
        for values, reference in [
                (coverages, self.solver._coverage),
                (rates, self.solver.get_rate(p)), (tof, tof_ref)]:
            assert values == pytest.approx(
                [float(v) for v in reference][:len(values)],
                rel=1e-9, abs=noise), descriptors


def _different_points(results, reference):
    """Descriptor points at which results differ from the reference."""
    different = set()
    for var, expected in reference.items():
        for key, values in expected['points'].items():
            for a, b in zip(results[var]['points'].get(key, []), values):
                if abs(a - b) > tm.COMPARED[var] + tm.RTOL*abs(b):
                    different.add(key)
    return different


@pytest.mark.parametrize('name', FAST)
def test_tutorial_models(name, tmp_path, monkeypatch):
    """Results agree with the stored references. Some references are wrong or
    contain rounding errors (small rates between nearly equilibrated steps).
    Such points, and a few others, are compared with 150 digits."""
    results, model = _float64(name, tmp_path, monkeypatch)
    n_grid = np.prod([len(set(x)) for x in
                      model.mapper.process_resolution()])
    assert len(results['coverage']['points']) >= n_grid
    different = _different_points(results, tm.load_reference(name, 'fast'))
    n = len(model.numbers_map)
    points = [(d, x) for i, (d, x) in enumerate(model.numbers_map)
              if tm._point_key(d) in different or i in (0, n//2, n - 1)]
    if name == 'EtOH_second_order':
        # The mpmath solver does not reach 150 digits in this model.
        assert not different
        return
    high = HighPrecision(name, model, tmp_path / 'mpmath', monkeypatch)
    for d, x in points:
        high.check(model, d, x)


def _differences(function, n, h):
    """Central differences of function(i, change) for i < n, as columns."""
    return np.array([(np.array(function(i, h), object)
                      - np.array(function(i, -h), object))/(2*h)
                     for i in range(n)]).T


@pytest.mark.parametrize('name', [
    'CO_oxidation_refined', 'CO_oxidation_interactions', 'HER',
    'alkaline_HER_pH13_Pt'])
def test_rate_control_against_mpmath(name, tmp_path, monkeypatch):
    _, model = _float64(name, tmp_path, monkeypatch)
    high = HighPrecision(name, model, tmp_path / 'mpmath', monkeypatch)
    d, x = model.numbers_map[len(model.numbers_map)//2]
    drc = np.array(model.solver.get_rate_control(_at(model, d)))
    p = high.parameters(d)
    tof = high.tof(p, x)
    n = len(model.adsorbate_names) + len(model.transition_state_names)

    def changed(i, h):
        q = list(p)
        q[i] += h
        return high.tof(q, x)

    slopes = _differences(changed, n, mp.mpf('1e-25'))
    kT = high.solver._kB*high.solver.temperature
    assert any(tof)
    for values, row, t in zip(drc, slopes, tof):
        if abs(t) > 1e-60*max(abs(s) for s in tof):
            assert values[:n] == pytest.approx(
                [float(-kT*s/t) for s in row], rel=1e-9, abs=1e-9)
        assert not values[n:].any()


@pytest.mark.parametrize('name', [
    'CO_oxidation_refined', 'CO_oxidation_TP_descriptors',
    'CO_oxidation_interactions', 'EtOH_second_order', 'HER', 'electrons',
    'ORR_thermo', 'ORR_scaling', 'alkaline_HER_Pt', 'COR_C2_Cu100_pH13'])
def test_derivatives_against_differences(name, tmp_path, monkeypatch):
    """Every derivative, against differences of this solver's own results
    (which test_tutorial_models compares with mpmath)."""
    _, model = _float64(name, tmp_path, monkeypatch)
    solver = model.solver
    h = 1e-5
    n = len(model.adsorbate_names) + len(model.transition_state_names)
    for d, x in model.numbers_map[::max(1, len(model.numbers_map)//3)]:
        p = _at(model, d)
        T, pressures = float(solver.temperature), list(solver.gas_pressures)
        solver.get_coverage(p, x)
        tof = np.array(solver.get_turnover_frequency(p))
        used = tof != 0
        drc = np.array(solver.get_rate_control(p))
        solver.products = solver.reactants = None
        dsc = np.array(solver.get_selectivity_control(p))
        selectivity = np.array(solver.get_selectivity(p), float)
        order = np.array(solver.get_rxn_order(p))
        activation = np.array(solver.get_apparent_activation_energy(p))
        assert solver.temperature == T
        assert solver.get_turnover_frequency(p) == list(tof)

        def close(values, expected, abs=1e-6):
            assert np.asarray(values, float) == pytest.approx(
                np.asarray(expected, float), rel=1e-6, abs=abs)

        def change_energy(i, dG):
            q = list(p)
            q[i] += dG
            solver.get_coverage(q, x)
            return (solver.get_turnover_frequency(q)
                    + solver.get_selectivity(q))

        def change_pressure(i, relative):
            q = list(pressures)
            q[i] *= 1 + relative
            solver.gas_pressures = q
            solver.get_coverage(p, x)
            return solver.get_turnover_frequency(p)

        def change_temperature(_, relative):
            solver.temperature = T*(1 + relative)
            at = list(d)
            if 'temperature' in model.descriptor_names:
                at[model.descriptor_names.index('temperature')] = \
                    solver.temperature
            q = model.scaler.get_rxn_parameters(at)
            solver.get_coverage(q, x)
            return solver.get_turnover_frequency(q)

        kT = solver._kB*T
        error = LEVEL.get(name, 1e-6)
        if error:
            slopes = -kT*_differences(change_energy, len(p), h)
            close(drc[used][:, :n],
                  slopes[:len(tof)][used][:, :n]/tof[used][:, None], error)
            s = selectivity != 0
            close(dsc[s], slopes[len(tof):][s]/selectivity[s][:, None], error)
            assert not dsc[~s].any()
        slopes = _differences(change_pressure, len(pressures), h)
        solver.gas_pressures = pressures
        close(order[:, used].T, slopes[used]/tof[used][:, None])
        slopes = _differences(change_temperature, 1, h)[:, 0]
        solver.temperature = T
        close(activation[used], R*T*slopes[used]/tof[used])


def test_level_transition_state(tmp_path, monkeypatch):
    """Rate control is one-sided where a barrier is level with an end state:
    it is the response to lowering or to raising the energy."""
    _, model = _float64('ORR_thermo', tmp_path, monkeypatch)
    solver = model.solver
    n = len(model.adsorbate_names) + len(model.transition_state_names)
    h, n_tied = 1e-6, 0
    for d, x in model.numbers_map[::4]:
        p = _at(model, d)
        solver.get_coverage(p, x)
        tof = np.array(solver.get_turnover_frequency(p))
        j = int(np.argmax(abs(tof)))
        drc = solver.get_rate_control(p)[j]
        for i in range(n):
            sides = []
            for change in (-h, h):
                q = list(p)
                q[i] += change
                solver.get_coverage(q, x)
                new = solver.get_turnover_frequency(q)[j]
                sides.append(-solver._kB*solver.temperature
                             * (new/tof[j] - 1)/change)
            n_tied += abs(sides[0] - sides[1]) > 0.01
            assert min(abs(drc[i] - s) for s in sides) < 1e-3
    assert n_tied


def test_equilibrium_is_exact(tmp_path, monkeypatch):
    """At 0 V nothing drives hydrogen evolution in this model."""
    _, model = _float64('electrons', tmp_path, monkeypatch)
    rates = {tuple(d): r for d, r in model.rate_map}
    zero = [r for (voltage, _), r in rates.items() if abs(voltage) < 1e-9]
    assert zero and all(r == [0.]*len(r) for r in zero)
    d, x = next((d, x) for d, x in model.numbers_map if abs(d[0]) < 1e-9)
    p = _at(model, d)
    model.solver.get_coverage(p, x)
    assert not np.any(model.solver.get_rate_control(p))


def _config_model(tmp_path, monkeypatch, name, text='', **attrs):
    from catmap import ReactionModel
    shutil.copy(CONFIG / name / 'energies.txt', tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'input.mkm').write_text(
        "solver = 'Float64Solver'\n"
        + (CONFIG / name / 'input.mkm').read_text() + text)
    model = ReactionModel(setup_file='input.mkm')
    model.output_variables += ['coverage', 'rate', 'production_rate']
    model.data_file, model.log_file = 'out.pkl', 'out.log'
    for k, v in attrs.items():
        setattr(model, k, v)
    with contextlib.redirect_stdout(io.StringIO()):
        model.run()
    return model


def test_two_site_types(tmp_path, monkeypatch):
    model = _config_model(tmp_path, monkeypatch, 'two_site_numbers',
                          use_numbers_solver=True)
    labels = list(model.output_labels['coverage'])
    cvg = dict(zip(labels, model.coverage_map[0][1]))
    assert list(cvg) == ['O_s', 'CO_t', '*_s', '*_t']
    assert cvg['O_s'] + cvg['*_s'] == pytest.approx(1, abs=1e-12)
    assert cvg['CO_t'] + cvg['*_t'] == pytest.approx(1, abs=1e-12)


def test_settings_and_types(tmp_path, monkeypatch):
    coverages = []
    for numbers_type in ['squared', 'exponential']:
        workdir = tmp_path / numbers_type
        workdir.mkdir()
        model = _config_model(workdir, monkeypatch, 'CO_oxidation',
                              numbers_type=numbers_type, fix_x_star=False,
                              decimal_precision=100)
        assert type(model.solver).__name__ == 'Float64Solver'
        assert model.decimal_precision == 15
        values = model.coverage_map[0][1] + model.rate_map[0][1]
        assert all(type(v) is float for v in values)
        coverages.append(model.coverage_map[0][1])
        # every solved point stays a solution of the next run
        assert model.solver.get_residual(coverages[-1]) < 1e-9
    assert coverages[0] == pytest.approx(coverages[1], rel=1e-10)
    with pytest.raises(AttributeError, match='use_numbers_solver'):
        _config_model(tmp_path, monkeypatch, 'CO_oxidation',
                      use_numbers_solver=False)


def test_unsolvable_point_raises_value_error(tmp_path, monkeypatch):
    """The mapper needs a ValueError that ends in (resid=...)."""
    model = _config_model(tmp_path, monkeypatch, 'CO_oxidation')
    d, x = model.numbers_map[0]
    p = _at(model, d)
    p[0] = float('nan')
    with pytest.raises(ValueError, match=r'\(resid=1e99\)'):
        model.solver.get_coverage(p, x)


@pytest.mark.parametrize('name', ['CO_oxidation_refined', 'COR_C2_Cu100_pH13',
                                  'ORR_thermo'])
def test_solution_without_a_guess(name, tmp_path, monkeypatch):
    """_continuation, used where Newton's method fails from every guess."""
    _, model = _float64(name, tmp_path, monkeypatch)
    for d, x in model.numbers_map[::5]:
        p = _at(model, d)
        coverages = model.solver.get_coverage(p, x)
        u, _ = model.solver._point(p)._continuation()
        assert list(np.exp(u)) == pytest.approx(coverages, rel=1e-9)


def test_reactant_without_pressure(tmp_path, monkeypatch):
    """A product at zero pressure: its reaction order is 0, and the reverse
    of the step that makes it has no rate."""
    _, model = _float64('CO_oxidation', tmp_path, monkeypatch)
    solver = model.solver
    d, x = model.numbers_map[0]
    p = _at(model, d)
    pressures = list(solver.gas_pressures)
    i = model.gas_names.index('CO2_g')
    results = []
    for pressure in [1e-30, 0.]:
        solver.gas_pressures = pressures[:i] + [pressure] + pressures[i+1:]
        solver.get_coverage(p, x)
        results.append(solver.get_turnover_frequency(p)
                       + solver.get_rate(p)
                       + sum(solver.get_rate_control(p), []))
        order = solver.get_rxn_order(p)
    assert results[0] == pytest.approx(results[1], rel=1e-9, abs=1e-12)
    assert order[i] == [0.]*len(order[i])


def _activation_energies(model, monkeypatch, automatic):
    """Activation energies at a point, and how often the thermodynamics code
    ran with a dual number as temperature."""
    d, x = model.numbers_map[len(model.numbers_map)//2]
    p = _at(model, d)
    model.solver.get_coverage(p, x)
    scaler = type(model.scaler)
    original, n_dual = scaler.get_rxn_parameters, []

    def get_rxn_parameters(self, descriptors):
        if isinstance(self.temperature, Dual):
            if not automatic:
                raise TypeError
            parameters = original(self, descriptors)
            n_dual.append(1)
            return parameters
        return original(self, descriptors)

    with monkeypatch.context() as patch:
        patch.setattr(scaler, 'get_rxn_parameters', get_rxn_parameters)
        values = model.solver.get_apparent_activation_energy(p)
    assert _at(model, d) == p
    return values, len(n_dual)


@pytest.mark.parametrize('gas, adsorbate', [
    ('ideal_gas', 'harmonic_adsorbate'),
    ('shomate_gas', 'harmonic_adsorbate'),
    ('fixed_entropy_gas', 'harmonic_adsorbate'),
    ('frozen_fixed_entropy_gas', 'frozen_adsorbate'),
    ('zero_point_gas', 'harmonic_adsorbate'),
    ('fixed_enthalpy_entropy_gas', 'fixed_enthalpy_entropy_adsorbate')])
def test_temperature_dependence_of_energies(gas, adsorbate, tmp_path,
                                            monkeypatch):
    """dG/dT = -S of the thermodynamics modes, against differences."""
    _, model = _float64(
        'CO_oxidation_refined', tmp_path, monkeypatch, attrs=dict(
            gas_thermo_mode=gas, adsorbate_thermo_mode=adsorbate))
    if gas == 'fixed_enthalpy_entropy_gas':
        model.force_recalculation = True
        for i, species in enumerate(model.species_definitions.values()):
            species.update(zero_point_energy=0.1, enthalpy=0.02*i,
                           entropy=0.0002*i)
    values, n_dual = _activation_energies(model, monkeypatch, True)
    expected, _ = _activation_energies(model, monkeypatch, False)
    assert n_dual == 1
    assert any(expected)
    assert values == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize('name', ['CO_oxidation_refined', 'HER'])
def test_activation_energy_map(name, tmp_path, monkeypatch):
    """The same values while a map is calculated as afterwards."""
    spec = dict(tm.MODELS[name])
    spec['outputs'] = spec['outputs'] + ['apparent_activation_energy']
    monkeypatch.setitem(tm.MODELS, name, spec)
    _, model = _float64(name, tmp_path, monkeypatch)
    numbers = {tuple(d): x for d, x in model.numbers_map}
    for d, values in model.apparent_activation_energy_map[::5]:
        p = _at(model, d)
        model.solver.get_coverage(p, numbers[tuple(d)])
        assert values == pytest.approx(
            model.solver.get_apparent_activation_energy(p), rel=1e-9)
        assert any(values)


def test_dual_number_is_not_dropped():
    with pytest.raises(TypeError):
        float(Dual(300., np.ones(1)))
    assert Dual(300., np.ones(1)) != 300.
