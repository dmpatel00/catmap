"""Regression tests for Python >= 3.12 / numpy >= 2 compatibility."""
import importlib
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
