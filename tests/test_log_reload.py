"""A model re-loaded from its .log file is the model that was run."""
import contextlib
import io
import os
import re

from catmap import ReactionModel
from test_echem_species import ALKALINE, run
from tutorial_models import build_model


def _reload(work, log):
    cwd = os.getcwd()
    os.chdir(work)
    try:
        before = os.path.getmtime(log)
        with contextlib.redirect_stdout(io.StringIO()):
            m = ReactionModel(setup_file=log)
            m.run()
        return m, os.path.getmtime(log) == before
    finally:
        os.chdir(cwd)


def _points(mapp):
    return {tuple(round(float(x), 9) for x in p): [float(v) for v in vals]
            for p, vals in mapp}


def test_mpmath_maps_are_saved_and_reused(tmp_path):
    """Every output map evaluates in the log header (on Python >= 3.13
    lines containing mpf(...) used to be dropped), so the reloaded model
    reuses the solution without solving again or rewriting its files."""
    model = run(tmp_path, ALKALINE, 'input.mkm')
    work = next(tmp_path.iterdir())
    log = (work / 'out.log').read_text()
    failed = re.findall(r'could not save (\w+) =', log)
    assert not [a for a in failed if a.endswith('_map')], failed
    assert '\ncoverage_map = [[' in log and 'mpf(' in log
    reloaded, untouched = _reload(work, 'out.log')
    assert untouched
    assert _points(reloaded.coverage_map) == _points(model.coverage_map)


def test_interaction_response_function_survives_reload(tmp_path):
    model = build_model('CO_oxidation_interactions', tmp_path)
    name = model.interaction_response_function.__name__
    assert name == 'smooth_piecewise_linear_response'
    log = (tmp_path / 'out.log').read_text()
    assert "\ninteraction_response_function = 'smooth_piecewise_linear'" in log
    reloaded, _ = _reload(tmp_path, 'out.log')
    assert reloaded.interaction_response_function.__name__ == name
    assert _points(reloaded.coverage_map) == _points(model.coverage_map)
