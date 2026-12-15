"""The numbers solver and the coverage solver solve the same model and only
report converged steady states."""
import os
import shutil
from pathlib import Path

import mpmath as mp
import pytest
from catmap import ReactionModel
from catmap.solvers.numbers_solver import (
    ExponentialNumbersToTheta, SquaredNumbersToTheta)

CONFIG = Path(__file__).parent / "config"
TUTORIALS = Path(__file__).parent.parent / "tutorials"


def _model(tmp_path, mkm, files, **attrs):
    for f in files:
        shutil.copy(f, tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        m = ReactionModel(setup_file=str(mkm))
        m.output_variables += ["coverage", "rate"]
        m.data_file = str(tmp_path / "out.pkl")
        m.log_file = str(tmp_path / "out.log")
        for k, v in attrs.items():
            setattr(m, k, v)
    finally:
        os.chdir(cwd)
    return m


def _run(m, tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        m.run()
    finally:
        os.chdir(cwd)


def _max_dtheta_dt(model, descriptors, coverages):
    """max |dtheta/dt| of the adsorbates, evaluated with the model's solver."""
    s = model.solver
    params = s.scaler.get_rxn_parameters(descriptors)
    s._rxn_parameters = params
    s.get_rate_constants(params, [0] * len(model.adsorbate_names))
    return max(abs(v) for v in s.ideal_steady_state_function(coverages))


@pytest.mark.parametrize("use_numbers_solver", [True, False])
def test_solution_meets_tolerance(tmp_path, use_numbers_solver):
    d = CONFIG / "CO_oxidation"
    m = _model(tmp_path, d / "input.mkm", [d / "energies.txt"],
               use_numbers_solver=use_numbers_solver)
    _run(m, tmp_path)
    (pt, cvgs), = m.coverage_map
    resid = _max_dtheta_dt(m, pt, cvgs)
    assert resid <= m.tolerance, float(resid)


def test_coverage_solver_rejects_cancelled_newton(tmp_path, monkeypatch):
    d = CONFIG / "CO_oxidation"
    m = _model(tmp_path, d / "input.mkm", [d / "energies.txt"],
               use_numbers_solver=False)
    _run(m, tmp_path)
    s = m.solver

    class CancelAfterOneStep:
        """Newton iterator that gives up after one step without
        reaching the tolerance (e.g. no damped step lowers the residual)."""
        def __init__(self, f, x0, *args, **kwargs):
            self.x0 = x0

        def __iter__(self):
            yield mp.matrix(self.x0), mp.mpf(1)

    monkeypatch.setitem(type(s).get_steady_state_coverage.__globals__,
                        "NewtonRoot", CancelAfterOneStep)
    pt = m.coverage_map[0][0]
    params = s.scaler.get_rxn_parameters(pt)
    s._descriptors = pt
    s.get_rate_constants(params, [0] * len(m.adsorbate_names))
    bad_guess = [mp.mpf("0.3")] * len(m.adsorbate_names)
    with pytest.raises(ValueError, match="resid="):
        s.get_steady_state_coverage(params, s.ideal_steady_state_function,
                                    s.ideal_steady_state_jacobian, bad_guess)


@pytest.mark.parametrize("converter", [SquaredNumbersToTheta,
                                       ExponentialNumbersToTheta])
def test_numbers_to_theta_uses_site_totals(converter):
    species = {"A_s": {"site": "s"}, "B_t": {"site": "t"}, "C_t": {"site": "t"},
               "s": {"site": "s", "total": 0.05},
               "t": {"site": "t", "total": 0.95}}
    kw = dict(adsorbate_names=["A_s", "B_t", "C_t"], site_names=["g", "s", "t"],
              species_definitions=species, math_obj=mp)
    with mp.workdps(50):
        x = [mp.mpf(v) for v in ("0.3", "-1.2", "0.7", "1.1", "0.4")]
        theta = converter.change_x_to_theta(x, **kw)
        # A_s, s on site s; B_t, C_t, t on site t
        assert mp.almosteq(theta[0] + theta[3], mp.mpf(0.05))
        assert mp.almosteq(theta[1] + theta[2] + theta[4], mp.mpf(0.95))
        # the conversion matrix is d theta / d x
        D = converter.get_conversion_matrix(x, mpfloat=mp.mpf, **kw)
        for i in range(len(x)):
            for k in range(len(x)):
                def theta_i(h):
                    xh = [xj + (h if j == k else 0) for j, xj in enumerate(x)]
                    return converter.change_x_to_theta(xh, **kw)[i]
                assert mp.almosteq(D[i, k], mp.diff(theta_i, 0),
                                   abs_eps=mp.mpf("1e-30"))


def test_solvers_agree_with_site_totals(tmp_path):
    """Tutorial 3 has sites with total 0.05 and 0.95."""
    d = TUTORIALS / "3-refining_microkinetic_model"
    rates = {}
    for numbers in (True, False):
        wd = tmp_path / str(numbers)
        wd.mkdir()
        m = _model(wd, d / "CO_oxidation.mkm", [d / "energies.txt"],
                   use_numbers_solver=numbers, resolution=3)
        _run(m, wd)
        rates[numbers] = {tuple(round(v, 6) for v in pt): r
                          for pt, r in m.rate_map}
    common = set(rates[True]) & set(rates[False])
    assert len(common) >= 4
    for pt in common:
        for a, b in zip(rates[True][pt], rates[False][pt]):
            if max(abs(a), abs(b)) > 1e-30:
                assert abs(a - b) <= 1e-6 * max(abs(a), abs(b)), (pt, a, b)


@pytest.mark.parametrize("numbers_type", ["squared", "exponential"])
def test_gauge_fixed_step_equals_pseudo_inverse_step(tmp_path, numbers_type):
    """The LU (gauge-fixed) Newton step of the numbers solver is the
    minimum-norm step given by the Moore-Penrose pseudo-inverse.
    Checked on tutorial 3 (two sites, totals 0.05 and 0.95)."""
    from catmap.solvers.numbers_solver import get_theta_converter, site_groups
    from catmap.solvers.solver_base import NewtonRootNumbers
    d = TUTORIALS / "3-refining_microkinetic_model"
    m = _model(tmp_path, d / "CO_oxidation.mkm", [d / "energies.txt"],
               numbers_type=numbers_type, resolution=2)
    _run(m, tmp_path)
    s = m.solver
    pt, x_sol = m.numbers_map[0]
    params = s.scaler.get_rxn_parameters(pt)
    s._descriptors = pt
    s._rxn_parameters = params
    s.get_rate_constants(params, [0] * len(m.adsorbate_names))
    conv = get_theta_converter(numbers_type)
    kw = dict(adsorbate_names=m.adsorbate_names, site_names=m.site_names,
              species_definitions=m.species_definitions, math_obj=mp)
    # a point away from the solution, so that the step is not zero
    x = mp.matrix([xi * mp.mpf("1.3") + mp.mpf("0.1") * (i % 3)
                   for i, xi in enumerate(x_sol)])
    theta = conv.change_x_to_theta(list(x), **kw)
    fxn = -mp.matrix(s.ideal_steady_state_function(theta))
    Jx = (s.ideal_steady_state_jacobian(theta)
          * conv.get_conversion_matrix(list(x), mpfloat=mp.mpf, **kw))
    newton = NewtonRootNumbers(
        None, list(x), mp, mp.matrix, mp.mpf, mp.qr_solve,
        verbose=0, fix_x_star=False, DEBUG=False, J=None, norm=None,
        max_damping=10, conversion_function=None, dtheta_dx_function=None,
        precision=m.decimal_precision, esites=len(m.site_names) - 1,
        site_groups=site_groups(m.adsorbate_names, m.site_names,
                                m.species_definitions),
        numbers_type=numbers_type)
    step_lu = newton.gauge_fixed_step(Jx, fxn, x)
    step_svd = newton.moore_penrose_inverse(M=Jx) * fxn
    assert mp.norm(step_lu) > 0
    assert mp.norm(step_lu - step_svd) <= mp.mpf("1e-40") * mp.norm(step_svd)
