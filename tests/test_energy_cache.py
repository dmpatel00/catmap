"""Energies are reused while a map is calculated (ScalerBase._last_energies),
and are the same as when they are calculated again each time."""
import importlib
import os
import sys

import pytest

import catmap
import tutorial_models as tm

EFFECTS = ['_gas_energies', '_site_energies', '_electronic_energy_dict',
           '_correction_dict', '_zpe_dict', '_enthalpy_dict', '_entropy_dict',
           'gas_pressures', 'temperature', 'voltage', 'pressure']


@pytest.fixture
def scaler_base():
    """catmap loads its scalers as the package 'scalers'."""
    path = os.path.dirname(catmap.__file__)
    if path not in sys.path:
        sys.path.append(path)
    return importlib.import_module('scalers.scaler_base').ScalerBase


def _effects(model):
    return {name: repr(getattr(model, name, None)) for name in EFFECTS}


@pytest.mark.parametrize('name', [
    'CO_oxidation',                  # energies as descriptors
    'CO_oxidation_TP_descriptors',   # temperature and pressure
    'CO_oxidation_interactions',
    'HER',                           # electrochemical, energies
    'alkaline_HER_Pt',               # electrochemical, voltage
])
def test_same_as_calculating_again(name, tmp_path, monkeypatch, scaler_base):
    original = scaler_base._cached_rxn_parameters
    hits = []

    def both(self, descriptors, calculate):
        model = self._rxm
        cache = model._energy_cache
        hit = bool(self._last_energies(descriptors))
        params = original(self, descriptors, calculate)
        if hit:
            hits.append(descriptors)
            effects = _effects(model)
            model._energy_cache = None
            try:
                assert repr(calculate(descriptors)) == repr(params)
            finally:
                model._energy_cache = cache
            assert _effects(model) == effects
        return params

    monkeypatch.setattr(scaler_base, '_cached_rxn_parameters', both)
    tm.run_model(name, tmp_path, 'fast', attrs=dict(resolution=2))
    assert hits


def _model(tmp_path, monkeypatch, name='HER'):
    """A model that has been run, with its scaler ready for direct calls."""
    models = []
    original = catmap.ReactionModel.run

    def run(self, *args, **kwargs):
        models.append(self)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(catmap.ReactionModel, 'run', run)
    tm.run_model(name, tmp_path, 'fast', attrs=dict(resolution=1))
    return models[-1]


def test_nothing_is_kept_after_a_run(tmp_path, monkeypatch):
    """Changing the model by hand between calls has an effect."""
    model = _model(tmp_path, monkeypatch)
    assert model._energy_cache is None
    point = list(model._descriptors)
    before = model.scaler.get_free_energies(point)
    model.species_definitions['H2_g']['formation_energy'] += 1
    after = model.scaler.get_free_energies(point)
    assert after['H2_g'] == pytest.approx(before['H2_g'] + 1)


def test_state_changes_during_a_run_are_noticed(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch)
    point = list(model._descriptors)
    model._energy_cache = {}
    first = model.scaler.get_rxn_parameters(point)
    first[0] = None  # callers may change what they get
    assert model.scaler.get_rxn_parameters(point)[0] is not None
    before = model.scaler.get_free_energies(point)
    model.temperature = model.temperature + 100
    hot = model.scaler.get_free_energies(point)
    assert hot != before
    model._energy_cache = None
    assert model.scaler.get_free_energies(point) == hot


def test_force_recalculation_of_the_user_is_respected(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, 'CO_oxidation')
    point = list(model._descriptors)
    model._energy_cache = {}
    model.force_recalculation = True
    model.scaler.get_free_energies(point)
    assert model._energy_cache == {}
