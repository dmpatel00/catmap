"""Regression tests for Python >= 3.12 / numpy >= 2 compatibility."""
import importlib
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from catmap import ReactionModel

ETOH = Path(__file__).parent.parent / 'tutorials' / 'second_order_interactions'


def test_mechanism_module_imports():
    """catmap.analyze.mechanism used the removed `imp` module."""
    mod = importlib.import_module('catmap.analyze.mechanism')
    assert isinstance(mod.found_tabulate, bool)


@pytest.fixture
def etoh_model(tmp_path, monkeypatch):
    """EtOH tutorial (fits interaction parameters) at a single point."""
    for f in ['EtOH.mkm', 'energies.txt']:
        shutil.copy(ETOH / f, tmp_path)
    monkeypatch.chdir(tmp_path)
    m = ReactionModel(setup_file='EtOH.mkm')
    m.resolution = 1
    m.descriptor_ranges = [[600, 600], [3, 3]]
    m.interaction_strength = 0.1  # as in the tutorial's mkm_job.py
    m.data_file = str(tmp_path / 'out.pkl')
    m.log_file = str(tmp_path / 'out.log')
    return m


def test_interaction_parameter_fitting(etoh_model):
    """fmin passes a length-1 array to the fitting target; numpy >= 2
    refused to assign it to a matrix element."""
    m = etoh_model
    m.output_variables += ['interaction_matrix']
    m.run()
    ai = m.thermodynamics.adsorbate_interactions
    assert 'Rh' in ai.fitting_info
    eps = np.array(m.interaction_matrix_map[0][1], float)
    assert np.all(np.isfinite(eps))
    assert np.any(eps != 0)
    assert len(m.coverage_map) == 1


def test_fitting_value_error_message(etoh_model, monkeypatch):
    """The ValueError handler used the Python 2 only `inst.message`."""
    m = etoh_model
    m.run()
    ai = m.thermodynamics.adsorbate_interactions

    def bad_fit(self):
        raise ValueError('boom')

    # ReactionModelWrapper forwards instance attributes to the model,
    # so patch the method on the class
    monkeypatch.setattr(type(ai), 'fit', bad_fit)
    with pytest.raises(UserWarning, match='Parameter fitting failed with ValueError: boom'):
        ai.parameterize_interactions()


# ------------------------------------------------------------------ ase >= 3.23

REFINING = Path(__file__).parent.parent / 'tutorials' / '3-refining_microkinetic_model'


def test_harmonic_thermo_empty_frequencies():
    """ase >= 3.23 builds HarmonicThermo([]) without a `modes` attribute;
    catmap must return zero corrections as older ase did."""
    from catmap.thermodynamics.enthalpy_entropy import harmonic_thermo
    for freqs in ([], (), None):
        therm = harmonic_thermo(freqs)
        assert therm.get_helmholtz_energy(500., verbose=False) == 0
        assert therm.get_entropy(500., verbose=False) == 0
        assert therm.get_internal_energy(500., verbose=False) == 0


def test_harmonic_thermo_nonempty_matches_ase():
    from ase.thermochemistry import HarmonicThermo
    from catmap.thermodynamics.enthalpy_entropy import harmonic_thermo
    freqs = [0.05, 0.1, 0.2]
    assert harmonic_thermo(freqs).get_helmholtz_energy(500., verbose=False) == \
        pytest.approx(HarmonicThermo(freqs).get_helmholtz_energy(500., verbose=False))


def test_harmonic_adsorbate_with_frequencyless_transition_states(tmp_path, monkeypatch):
    """The CO oxidation tutorial has transition states without frequencies;
    harmonic_adsorbate crashed on them with ase >= 3.23."""
    for f in ['CO_oxidation.mkm', 'energies.txt']:
        shutil.copy(REFINING / f, tmp_path)
    monkeypatch.chdir(tmp_path)
    m = ReactionModel(setup_file='CO_oxidation.mkm')
    m.gas_thermo_mode = 'ideal_gas'
    m.adsorbate_thermo_mode = 'harmonic_adsorbate'
    m.resolution = 1
    m.descriptor_ranges = [[r[0], r[0]] for r in m.descriptor_ranges]
    m.output_variables += ['free_energy']
    m.data_file = str(tmp_path / 'out.pkl')
    m.log_file = str(tmp_path / 'out.log')
    m.run()  # crashed here before the fix
    corrections = m.thermodynamics.harmonic_adsorbate()
    frequencyless = [s for s in m.transition_state_names
                     if not m.species_definitions[s].get('frequencies')]
    assert frequencyless  # the case this test is about
    for s in m.adsorbate_names + m.transition_state_names:
        assert np.isfinite(float(corrections[s]))


def test_select_gas_vibrations():
    """catmap picks gas vibrations itself so results do not depend on the
    ase version (older ase kept the last N, newer keeps the highest N and
    rejects short lists)."""
    from catmap.thermodynamics.enthalpy_entropy import select_gas_vibrations
    # CO: linear, 2 atoms -> 1 vibration; keep the highest
    assert select_gas_vibrations([0.269, 0.01], 'linear', 2) == [0.269]
    # H2O: nonlinear, 3 atoms -> 3 vibrations; extra low modes dropped
    assert sorted(select_gas_vibrations([0.2, 0.001, 0.45, 0.002, 0.46], 'nonlinear', 3)) \
        == [0.2, 0.45, 0.46]
    # too few: keep all of them
    assert select_gas_vibrations([0.1, 0.2], 'nonlinear', 9) == [0.1, 0.2]
    assert select_gas_vibrations([], 'monatomic', 1) == []


def test_ideal_gas_thermo_short_and_long_lists():
    from ase.build import molecule
    from catmap.thermodynamics.enthalpy_entropy import ideal_gas_thermo
    # ethanol needs 21 vibrations; catmap's built-in data has 19
    etoh = molecule('CH3CH2OH')
    short = [0.01 * i for i in range(1, 20)]
    H = ideal_gas_thermo(short, 'nonlinear', etoh, symmetrynumber=1,
                         spin=0).get_enthalpy(500., verbose=False)
    assert np.isfinite(H)
    # an oversized, unsorted list gives the same result as the highest modes
    co = molecule('CO')
    kw = dict(symmetrynumber=1, spin=0)
    H_long = ideal_gas_thermo([0.269, 0.01], 'linear', co, **kw).get_enthalpy(500., verbose=False)
    H_exact = ideal_gas_thermo([0.269], 'linear', co, **kw).get_enthalpy(500., verbose=False)
    assert H_long == pytest.approx(H_exact)


def test_fetch_all_output_variables_only_strings():
    """`if True in [...]` in solver_base leaked True into the list, which
    broke sorting output_variables = ['all']."""
    from catmap.functions import fetch_all_output_variables
    variables = fetch_all_output_variables()
    assert variables and all(isinstance(v, str) for v in variables)
    assert 'production_rate' in variables
    sorted(set(variables))


ORR_THERMO = Path(__file__).parent.parent / 'tutorials' / 'electrochemistry' / 'ORR_thermo'


def test_species_and_site_order_independent_of_hash_seed(tmp_path):
    """site_names and the element order of species compositions (which sets
    the order of atomic_reservoir_list, i.e. the initial guesses) came from
    unsorted sets, so they changed with PYTHONHASHSEED and the ORR tutorial
    solved or failed depending on the run."""
    import subprocess
    import sys
    for f in ['ORR.mkm', 'make_input.py']:
        shutil.copy(ORR_THERMO / f, tmp_path)
    # make the catmap under test importable from tmp_path
    repo_root = str(Path(__file__).parent.parent)
    base_env = dict(os.environ, PYTHONWARNINGS='ignore',
                    PYTHONPATH=os.pathsep.join(
                        [repo_root] + [p for p in [os.environ.get('PYTHONPATH')] if p]))
    subprocess.run([sys.executable, 'make_input.py'], cwd=tmp_path, check=True,
                   capture_output=True, env=base_env)
    code = ("from catmap import ReactionModel; m = ReactionModel(setup_file='ORR.mkm'); "
            "print(repr((tuple(m.site_names), tuple(m.adsorbate_names), "
            "tuple(m.transition_state_names), tuple(m.gas_names), "
            "[list(d.items()) for d in m.atomic_reservoir_list])))")
    outputs = set()
    for seed in ['0', '1', '6', '42']:
        env = dict(base_env, PYTHONHASHSEED=seed)
        res = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env,
                             check=True, capture_output=True, text=True)
        outputs.add(res.stdout.strip().splitlines()[-1])
    assert len(outputs) == 1
    sites = eval(outputs.pop())[0]
    assert list(sites) == sorted(sites)


def test_get_composition_order():
    from catmap.functions import get_composition
    assert list(get_composition('OOH')) == ['H', 'O']
    assert get_composition('CH3CH2OH') == {'C': 2, 'H': 6, 'O': 1}
