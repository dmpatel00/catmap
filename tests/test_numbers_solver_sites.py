"""Free-site coverages from the numbers solver in a model with two site
types: they must come out in a fixed order (site_names used to come from
an unsorted set, so the order changed with PYTHONHASHSEED) and be labelled
in output_labels['coverage']."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from catmap import ReactionModel

CONFIG = Path(__file__).parent / 'config' / 'two_site_numbers'
REPO_ROOT = Path(__file__).parent.parent


@pytest.fixture
def model(tmp_path, monkeypatch):
    shutil.copy(CONFIG / 'energies.txt', tmp_path)
    monkeypatch.chdir(tmp_path)
    m = ReactionModel(setup_file=str(CONFIG / 'input.mkm'))
    m.use_numbers_solver = True
    m.output_variables += ['coverage']
    m.data_file = str(tmp_path / 'out.pkl')
    m.log_file = str(tmp_path / 'out.log')
    return m


def test_free_site_labels_and_values(model):
    model.run()
    labels = list(model.output_labels['coverage'])
    assert labels == ['O_s', 'CO_t', '*_s', '*_t']
    cvg = dict(zip(labels, (float(c) for c in model.coverage_map[0][1])))
    assert len(cvg) == len(model.coverage_map[0][1])
    # each free site is what its own adsorbate leaves over (the two values
    # differ, so swapped sites would fail)
    assert cvg['*_s'] == pytest.approx(1 - cvg['O_s'], rel=1e-3)
    assert cvg['*_t'] == pytest.approx(1 - cvg['CO_t'], rel=1e-3)
    assert cvg['*_s'] != pytest.approx(cvg['*_t'], rel=0.1)


def test_free_site_order_independent_of_hash_seed(tmp_path):
    shutil.copy(CONFIG / 'energies.txt', tmp_path)
    code = (
        "import io, contextlib\n"
        "from catmap import ReactionModel\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    m = ReactionModel(setup_file={!r})\n"
        "    m.use_numbers_solver = True\n"
        "    m.output_variables += ['coverage']\n"
        "    m.data_file = 'out.pkl'; m.log_file = 'out.log'\n"
        "    m.run()\n"
        "print(repr((tuple(m.site_names), list(m.output_labels['coverage']),\n"
        "            ['%.6g' % float(c) for c in m.coverage_map[0][1]])))\n"
    ).format(str(CONFIG / 'input.mkm'))
    env = dict(os.environ, PYTHONWARNINGS='ignore',
               PYTHONPATH=os.pathsep.join(
                   [str(REPO_ROOT)] + [p for p in [os.environ.get('PYTHONPATH')] if p]))
    outputs = set()
    for seed in ['0', '1', '2', '3']:
        res = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True,
                             capture_output=True, text=True,
                             env=dict(env, PYTHONHASHSEED=seed))
        outputs.add(res.stdout.strip().splitlines()[-1])
    assert len(outputs) == 1, outputs
