"""The reported rates belong to the solved coverages, and the type of the
input numbers does not matter."""
import os
import shutil
import warnings

import numpy as np
import pytest

import tutorial_models as tm


def alkaline_her_with_gas_energies(workdir, **attrs):
    """The alkaline HER model on Pt with gas energies other than zero.

    The energy of a state of gases and free sites is then a sum of floats that
    is rounded to double precision."""
    source = os.path.join(tm.EXTRA_MODELS, 'alkaline_HER', 'Pt')
    shutil.copy(os.path.join(source, 'alkaline_HER.mkm'), str(workdir))
    with open(os.path.join(source, 'energy_input.txt')) as f:
        text = f.read()
    for gas, energy in [('H2O', '0.1234567'), ('H2', '0.0987654')]:
        old = '{}\t0.000000000000'.format(gas)
        assert text.count(old) == 1
        text = text.replace(old, '{}\t{}'.format(gas, energy))
    (workdir / 'energy_input.txt').write_text(text)
    from catmap import ReactionModel
    model = ReactionModel(setup_file='alkaline_HER.mkm')
    model.gas_thermo_mode = 'frozen_gas'
    model.descriptor_ranges = [[-0.6, -0.1], [13., 13.]]
    model.resolution = [6, 1]
    for name, value in attrs.items():
        setattr(model, name, value)
    model.run()
    return model


@pytest.mark.parametrize('attrs', [
    dict(use_numbers_solver=True), dict(use_numbers_solver=False),
    dict(solver_backend='c')], ids=['numbers', 'coverages', 'c'])
def test_net_rates_balance(attrs, tmp_path, monkeypatch, request):
    """At steady state H* is formed as fast as it is consumed: Volmer rate =
    2 Tafel + Heyrovsky. The Volmer step is close to equilibrium, so its net
    rate is wrong if the energies in the solver and in the rates differ in the
    last digit."""
    if attrs.get('solver_backend') == 'c':
        request.getfixturevalue('c_library')
        warnings.filterwarnings('error', message='.*C backend')
    monkeypatch.chdir(tmp_path)
    model = alkaline_her_with_gas_energies(tmp_path, **attrs)
    assert len(model.rate_map) >= 6
    for point, (volmer, tafel, heyrovsky) in model.rate_map:
        error = abs(volmer - 2*tafel - heyrovsky)
        assert error < 1e-9*abs(volmer), point


@pytest.mark.parametrize('name', ['CO_oxidation', 'CO_oxidation_interactions'])
@pytest.mark.parametrize('kind', [np.float32, np.longdouble])
def test_other_numpy_types(name, kind, tmp_path, monkeypatch):
    """A temperature and pressures from float32 or longdouble arrays
    work. Energies are then partly calculated in single precision."""
    from catmap import ReactionModel
    spec = tm.MODELS[name]
    maps = []
    for convert in [lambda value: value, float]:
        workdir = tmp_path / str(len(maps))
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        for f in [spec['mkm']] + spec['files']:
            shutil.copy(str(tm.TUTORIALS / spec['dir'] / f), str(workdir))
        model = ReactionModel(setup_file=spec['mkm'])
        model.resolution = 2
        model.temperature = convert(kind(512))
        model.species_definitions['CO_g']['pressure'] = convert(kind(0.3))
        model.species_definitions['O2_g']['pressure'] = convert(kind(0.7))
        model.run()
        assert model.rate_map
        maps.append([float(v) for _, values in
                     model.coverage_map + model.rate_map for v in values])
    assert maps[0] == pytest.approx(maps[1], rel=1e-4, abs=0)
