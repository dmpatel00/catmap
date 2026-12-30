"""Error and fallback paths of the solvers and mapper."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from catmap import ReactionModel

CONFIG = Path(__file__).parent / "config" / "CO_oxidation"


@pytest.fixture
def model(tmp_path):
    shutil.copy(CONFIG / "energies.txt", tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        m = ReactionModel(setup_file=str(CONFIG / "input.mkm"))
        m.output_variables += ["coverage", "production_rate"]
        m.data_file = str(tmp_path / "out.pkl")
        m.log_file = str(tmp_path / "out.log")
        m.run()
        yield m
    finally:
        os.chdir(cwd)


def _failing_jacobian(*args, **kwargs):
    raise ValueError("Solver cancellation. (resid=1e-3)")


def _params(model):
    return model.scaler.get_rxn_parameters(model.coverage_map[0][0])


def test_rate_control_jacobian_failure(model, monkeypatch):
    solver = model.solver
    monkeypatch.setitem(type(solver).get_rate_control.__globals__,
                        "numerical_jacobian", _failing_jacobian)
    with pytest.warns(UserWarning, match='rate control'):
        drc = solver.get_rate_control(_params(model))
    n_params = len(model.adsorbate_names + model.transition_state_names)
    assert np.shape(drc) == (len(model.gas_names), n_params)
    assert np.isnan(drc).all()


def test_selectivity_control_jacobian_failure(model, monkeypatch):
    solver = model.solver
    monkeypatch.setitem(type(solver).get_selectivity_control.__globals__,
                        "numerical_jacobian", _failing_jacobian)
    with pytest.warns(UserWarning, match='selectivity control'):
        dsc = solver.get_selectivity_control(_params(model))
    n_params = len(model.adsorbate_names + model.transition_state_names)
    assert np.shape(dsc) == (len(model.gas_names), n_params)
    assert np.isnan(dsc).all()


def test_rate_constant_memo_depends_on_temperature(model):
    solver = model.solver
    params = _params(model)
    cvgs = [0] * len(model.adsorbate_names)
    k_low = list(solver.get_rate_constants(params, cvgs))
    model.temperature = model.temperature * 1.1
    k_high = list(solver.get_rate_constants(params, cvgs))
    assert k_low != k_high


def test_bisect_interaction_strength_reports_strength(model, monkeypatch):
    solver = model.solver
    monkeypatch.setattr(type(solver), "get_steady_state_coverage",
                        lambda *args, **kwargs: ["solved"])
    n_tot = len(model.adsorbate_names + model.transition_state_names)
    params = [0.0] * (n_tot + n_tot**2)
    assert solver.bisect_interaction_strength(
        params, 0.0, ["guess"], 1.0, 2) == ["solved"]


def test_initial_guesses_from_map_are_limited(model, monkeypatch):
    mapper = model.mapper
    guesses = [[i] for i in (3, 1, 4, 0, 2)]
    model.coverage_map = [[[0.1 * i, 0.0], c] for i, c in enumerate(guesses)]
    model.max_initial_guesses = 2
    monkeypatch.setattr(type(model.solver), "get_residual",
                        lambda self, c: c[0])
    assert list(mapper.get_initial_coverage_from_map([0.0, 0.0])) == [[0], [1]]
