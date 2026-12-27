"""The command catmap run."""
import os
import shutil

import pytest

from catmap import cli

TUTORIAL = os.path.join(os.path.dirname(__file__), '..', 'tutorials',
                        '2-creating_microkinetic_model')


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    shutil.copy(os.path.join(TUTORIAL, 'energies.txt'), str(tmp_path))
    with open(os.path.join(TUTORIAL, 'CO_oxidation.mkm')) as f:
        text = f.read()
    (tmp_path / 'model.mkm').write_text(text + '\nresolution = 3\n')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _spy(monkeypatch):
    """Records the backend each model is run with."""
    from catmap import ReactionModel
    used = []
    original = ReactionModel.run

    def run(self, **kwargs):
        used.append(self.solver_backend)
        return original(self, **kwargs)
    monkeypatch.setattr(ReactionModel, 'run', run)
    return used


def test_run(model_dir, monkeypatch, capsys):
    used = _spy(monkeypatch)
    assert cli.main('run model.mkm') == 0
    assert used == ['python']
    assert (model_dir / 'model.log').exists()
    # the 3x3 map, and points added in between to get there
    saved = int(capsys.readouterr().out.split('Saved ')[1].split()[0])
    assert saved >= 9


def test_run_with_backend(model_dir, monkeypatch, c_library):
    used = _spy(monkeypatch)
    assert cli.main('run model.mkm --backend c') == 0
    assert used == ['c']


def test_short_form_and_backend_of_the_file(model_dir, monkeypatch, c_library):
    used = _spy(monkeypatch)
    with open('model.mkm', 'a') as f:
        f.write("solver_backend = 'c'\n")
    assert cli.main('r model.mkm') == 0
    assert used == ['c']


@pytest.mark.parametrize('args', [
    'run', 'run missing.mkm', 'run model.mkm --backend fortran',
    'graphviz model.mkm --backend c', 'nonsense model.mkm'])
def test_wrong_arguments(args, model_dir, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
