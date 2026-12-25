"""A run that starts from the coverage map of an earlier run (data_file
already present) must give the same results as a fresh run.

The earlier map is matched to the new grid after rounding the descriptors
to descriptor_decimal_precision. Its points used to be solved and stored
at their own descriptor values, so an earlier run with another resolution
put results for slightly different descriptors into the new map.
"""
import contextlib
import io
import os
import shutil
from pathlib import Path

import pytest

HER = Path(__file__).parent.parent / 'tutorials' / 'electrochemistry' / 'HER'
GRID = [[-1, 1], [-2, 3]]
# Rounds to the same two decimals as GRID but is 3 mV off.
SHIFTED_GRID = [[-1.003, 0.997], [-2.003, 2.997]]
RESOLUTION = [5, 5]


def _run(workdir, descriptor_ranges, use_numbers_solver):
    from catmap import ReactionModel
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = ReactionModel(setup_file='HER.mkm')
            model.use_numbers_solver = use_numbers_solver
            model.output_variables += ['production_rate']
            model.descriptor_ranges = descriptor_ranges
            model.resolution = RESOLUTION
            model.run()
    finally:
        os.chdir(cwd)
    return model


def _copy_inputs(workdir):
    workdir.mkdir()
    for f in ['HER.mkm', 'HER_input.txt']:
        shutil.copy(HER / f, workdir)
    return workdir


def _by_point(mapp):
    return {tuple(round(float(d), 8) for d in descriptors):
            [float(v) for v in values] for descriptors, values in mapp}


@pytest.mark.parametrize('use_numbers_solver', [True, False],
                         ids=['numbers', 'coverages'])
def test_resumed_run_matches_fresh_run(tmp_path, use_numbers_solver):
    fresh = _run(_copy_inputs(tmp_path / 'fresh'), GRID, use_numbers_solver)

    resumed_dir = _copy_inputs(tmp_path / 'resumed')
    _run(resumed_dir, SHIFTED_GRID, use_numbers_solver)  # writes HER.pkl
    assert (resumed_dir / 'HER.pkl').exists()
    resumed = _run(resumed_dir, GRID, use_numbers_solver)
    # Every point came from the earlier map (the path being tested).
    log = (resumed_dir / 'HER.log').read_text()
    assert log.count('initial_evaluation: success') == RESOLUTION[0]*RESOLUTION[1]

    for var in ['coverage_map', 'production_rate_map']:
        expected = _by_point(getattr(fresh, var))
        actual = _by_point(getattr(resumed, var))
        assert sorted(actual) == sorted(expected), var
        for point, values in expected.items():
            assert actual[point] == pytest.approx(values, rel=1e-8, abs=1e-30), \
                '{} at {}'.format(var, point)
