"""The standalone script (model.create_standalone): file name, index
legend, and agreement of its rate_constants with the solver."""
import contextlib
import io
import os
import shutil
from pathlib import Path

import pytest

from catmap import ReactionModel

TUTORIALS = Path(__file__).parent.parent / 'tutorials'


@pytest.fixture(scope='module')
def co_run(tmp_path_factory):
    work = tmp_path_factory.mktemp('standalone')
    src = TUTORIALS / '2-creating_microkinetic_model'
    for f in ['CO_oxidation.mkm', 'energies.txt']:
        shutil.copy(src / f, work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m = ReactionModel(setup_file='CO_oxidation.mkm')
            m.resolution = 3
            m.create_standalone = True
            m.standalone_script = 'co_kinetics.py'
            m.run()
    finally:
        os.chdir(cwd)
    return m, work


def test_custom_filename(co_run):
    m, work = co_run
    assert (work / 'co_kinetics.py').exists()
    assert not (work / 'stand_alone.py').exists()


def test_explicit_argument_overrides_attribute(co_run, tmp_path):
    m, _ = co_run
    target = tmp_path / 'other.py'
    assert m.make_standalone(str(target)) == str(target)
    assert target.exists()


def test_legend(co_run):
    m, work = co_run
    text = (work / 'co_kinetics.py').read_text()
    header = text.split('\ndef ', 1)[0]
    for i, name in enumerate(m.adsorbate_names + m.transition_state_names):
        assert '#   Gf[%d]' % i in header and name in header
    for i, name in enumerate(m.gas_names):
        assert '#   p[%d]' % i in header and name in header
    # numbers solver: empty site is the coverage after the adsorbates
    assert '#   theta[%d]  s' % len(m.adsorbate_names) in header
    for i, rxn in enumerate(m.elementary_rxns):
        assert '#   r[%d]' % i in header
    assert header.count('prefactor = kB*T/h') == len(m.elementary_rxns)
    assert all(line.startswith('#') or not line.strip()
               for line in header.splitlines())


def test_rate_constants_match_solver(co_run):
    m, work = co_run
    ns = {}
    exec((work / 'co_kinetics.py').read_text(), ns)
    pt, cvg = m.coverage_map[0]
    params = m.scaler.get_rxn_parameters(pt)
    kf, kr, _, _ = ns['rate_constants'](
        params, cvg, m._gas_energies, m._site_energies, m.temperature,
        None, m._mpfloat, m._matrix, m._math.exp, m._math.sqrt,
        include_derivatives=False)
    m.solver.get_rate_constants(params, cvg)
    for a, b in zip(list(kf) + list(kr), list(m.solver._kf) + list(m.solver._kr)):
        assert float(a) == pytest.approx(float(b), rel=1e-10)
