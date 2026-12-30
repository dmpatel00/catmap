"""Degrees of rate control are finite differences with a very small step, so
rounding differences between the solves they are made from show up in them."""
import os
import shutil

import mpmath as mp
import pytest
from catmap import ReactionModel

import tutorial_models as tm


@pytest.fixture
def run_point(tmp_path, monkeypatch):
    """Solve a tutorial model at one descriptor point."""
    def run(folder, files, point, **attrs):
        for name in files:
            shutil.copy(tm.TUTORIALS / folder / name, tmp_path)
        monkeypatch.chdir(tmp_path)
        m = ReactionModel(setup_file=files[0])
        m.descriptor_ranges = [[x, x] for x in point]
        m.resolution = 1
        for k, v in attrs.items():
            setattr(m, k, v)
        m.data_file = str(tmp_path / "out.pkl")
        m.log_file = str(tmp_path / "out.log")
        m.run()
        assert m.coverage_map
        return m
    return run


def _params(model):
    return model.scaler.get_rxn_parameters(model.coverage_map[0][0])


def _clear_caches(solver):
    solver._rate_constant_memoize.clear()
    solver._steady_state_memoize.clear()


def test_rate_control_does_not_depend_on_cached_values(run_point):
    """The solver first uses the energies as floats and then, for the finite
    differences, the same energies as mpf. The rate constants cached for the
    floats must not be used for the mpf energies."""
    model = run_point("electrochemistry/HER", ["HER.mkm", "HER_input.txt"],
                      [-0.2, 3.0])
    solver = model.solver
    params = _params(model)
    _clear_caches(solver)
    cold = solver.get_rate_control(params)
    _clear_caches(solver)
    rates = solver.get_turnover_frequency(params)  # caches the float energies
    warm = solver.get_rate_control(params)
    compared = [(c, w) for r, c, w in zip(rates, cold, warm) if abs(r) > 1e-8]
    assert compared
    for row_cold, row_warm in compared:
        assert row_warm == pytest.approx(row_cold, abs=1e-9)


def test_interacting_steady_state_cache_separates_number_types(run_point):
    # Energies of noninteracting species are used as they are. Those of other
    # species become mpf when the interactions (coverages) are added.
    species = ["CHO_s", "CO_s", "OH_s", "H-CO_s", "H-OH_s"]
    model = run_point("second_order_interactions", ["EtOH.mkm", "energies.txt"],
                      [600., 0.], interaction_strength=0.1,
                      noninteracting_species=species)
    solver = model.solver
    params = [float(x) for x in _params(model)]
    coverages = [mp.mpf(c) for c in solver._coverage]

    def dtheta_dt(number_type):
        solver._rxn_parameters = [number_type(x) for x in params]
        return list(solver.interacting_steady_state_function(coverages))

    _clear_caches(solver)
    expected = dtheta_dt(mp.mpf)
    _clear_caches(solver)
    assert dtheta_dt(float) != expected  # otherwise this tests nothing
    assert dtheta_dt(mp.mpf) == expected
