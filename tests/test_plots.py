"""Plotting: log-scale maps, colorbar ticks, plot titles and free energy
diagrams (catmap.analyze)."""
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from catmap import ReactionModel, analyze  # noqa: E402
from catmap.analyze.analysis_base import log_colorbar_ticks  # noqa: E402
from catmap.analyze import labels  # noqa: E402

TUTORIALS = Path(__file__).parent.parent / 'tutorials'


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture(scope='module')
def co_model(tmp_path_factory):
    """The refined CO oxidation tutorial model (two site types, two
    mechanisms) at low resolution."""
    work = tmp_path_factory.mktemp('co')
    src = TUTORIALS / '3-refining_microkinetic_model'
    for f in ['CO_oxidation.mkm', 'energies.txt']:
        shutil.copy(src / f, work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        m = ReactionModel(setup_file='CO_oxidation.mkm')
        m.resolution = 5
        m.output_variables += ['production_rate']
        m.data_file = str(work / 'out.pkl')
        m.log_file = str(work / 'out.log')
        m.run()
    finally:
        os.chdir(cwd)
    return m


def vector_map(model, variable, **attrs):
    vm = analyze.VectorMap(model)
    vm.plot_variable = variable
    vm.log_scale = variable != 'coverage'
    vm.min, vm.max = (1e-25, 1e3) if vm.log_scale else (0, 1)
    for k, v in attrs.items():
        setattr(vm, k, v)
    return vm


# ------------------------------------------------------------ log-scale maps

def test_log_interpolation_keeps_sign_of_positive_data():
    """The sign used to come from a cubic interpolation of the raw values,
    which overshoots when they span many orders of magnitude: positive data
    came out negative in more than half the grid (white holes after log10)."""
    x, y = np.meshgrid(np.linspace(-1, 3, 15), np.linspace(-0.5, 4, 15))
    pts = list(zip(x.ravel(), y.ravel()))
    z = 10**(-25 + 20*np.exp(-((x.ravel() - 1.5)**2 + (y.ravel() - 2)**2)))
    mapp = [(p, [v]) for p, v in zip(pts, z)]
    arr = ReactionModel.map_to_array(mapp, [[-1, 3], [-0.5, 4]], [60, 60],
                                     log_interpolate=True)
    assert np.all(arr > 0)


def test_log_interpolation_with_zeros_and_negative_values():
    x, y = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))
    pts = list(zip(x.ravel(), y.ravel()))
    z = np.where(x.ravel() < 0.5, -1e-3, 1e-8)
    z[0] = 0.
    mapp = [(p, [v]) for p, v in zip(pts, z)]
    arr = ReactionModel.map_to_array(mapp, [[0, 1], [0, 1]], [20, 20],
                                     log_interpolate=True)[:, :, 0]
    assert np.all(np.isfinite(arr))
    assert np.all(arr[:, -1] > 0) and np.all(arr[1:, 0] < 0)


def test_log_map_has_no_holes(co_model):
    vm = vector_map(co_model, 'production_rate', threshold=1e-25)
    fig = vm.plot(save=False)
    for ax in fig.axes:
        for coll in ax.collections:
            if hasattr(coll, 'get_array') and coll.get_array() is not None:
                assert np.all(np.isfinite(coll.get_array()))


@pytest.mark.parametrize('lo, hi, n, expected', [
    (-25, 3, 6, [-25, -20, -15, -10, -5, 0]),
    (-10, 6, 6, [-10, -5, 0, 5]),
    (-200, 0, 6, [-200, -150, -100, -50, 0]),
    (-3.5, -0.2, 6, [-3, -2, -1]),
])
def test_log_colorbar_ticks_are_round(lo, hi, n, expected):
    assert list(log_colorbar_ticks(lo, hi, n)) == expected


def test_log_colorbar_ticks_less_than_a_decade():
    ticks = log_colorbar_ticks(0.2, 0.8, 6)
    assert ticks[0] == pytest.approx(0.2) and ticks[-1] == pytest.approx(0.8)


# ------------------------------------------------------ VectorMap options

def test_single_plot_mode(co_model):
    """plot_mode='single' referred to an undefined variable."""
    vm = vector_map(co_model, 'coverage', plot_mode='single')
    vm.plot(save=False)


def test_colorbar_label(co_model):
    """colorbar_label referred to an undefined variable."""
    vm = vector_map(co_model, 'coverage', colorbar_label='coverage [ML]')
    fig = vm.plot(save=False)
    assert 'coverage [ML]' in [ax.get_ylabel() for ax in fig.axes]


def test_label_template(co_model):
    """label_template used to be ignored."""
    vm = vector_map(co_model, 'coverage', label_template=r'$$\theta$$ ${i}')
    fig = vm.plot(save=False)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles and all(t.startswith(r'$\theta$ ') for t in titles)


def test_rate_titles_are_reactions(co_model):
    fig = vector_map(co_model, 'rate', unique_only=False).plot(save=False)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert r'*$_{\mathrm{s}}$ + CO(g) $\rightarrow$ CO*$_{\mathrm{s}}$' in titles
    assert r'2*$_{\mathrm{s}}$ + O$_{2}$(g) $\rightarrow$ 2O*$_{\mathrm{s}}$' in titles
    assert not any('[' in t for t in titles)


def test_plain_labels(co_model):
    fig = vector_map(co_model, 'coverage', pretty_labels=False).plot(save=False)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert 'CO_s' in titles


# --------------------------------------------------------------- labels

class _Model:
    site_names = ['s', 'g']
    species_definitions = {}

    def get_proton_species(self):
        return 'Hplus_g'

    def get_hydroxide_species(self):
        return 'OH_g'


class _TwoSiteModel(_Model):
    site_names = ['a', 'dl', 'g']


@pytest.mark.parametrize('name, expected', [
    ('CO2_g', 'CO$_{2}$(g)'),
    ('OH_s', 'OH*'),
    ('s', '*'),
    ('*_s', '*'),
    ('pe_g', 'H$^{+}$ + e$^{-}$'),
    ('ele_g', 'e$^{-}$'),
    ('Hplus_g', 'H$^{+}$'),
    ('OH_g', 'OH$^{-}$'),
    ('CH2CH3_s', 'CH$_{2}$CH$_{3}$*'),
])
def test_species_label(name, expected):
    assert labels.species_label(name, _Model()) == expected


def test_site_shown_when_there_are_several():
    assert labels.species_label('OOH_a', _TwoSiteModel()) == r'OOH*$_{\mathrm{a}}$'
    assert labels.species_label('dl', _TwoSiteModel()) == r'*$_{\mathrm{dl}}$'


def test_reaction_label_counts_repeated_species():
    rxn = [['H_s', 'H_s'], ['H-H_s', 's'], ['H2_g', 's', 's']]
    assert (labels.reaction_label(rxn, _Model())
            == r'2H* $\rightarrow$ H$_{2}$(g) + 2*')
    assert (labels.state_label(['pe_g', 'pe_g'], _Model())
            == '2(H$^{+}$ + e$^{-}$)')


# ---------------------------------------------------- free energy diagram

def test_free_energy_diagram(co_model):
    ma = analyze.MechanismAnalysis(co_model)
    ma.pressure_correction = False
    ma.include_labels = True
    fig = ma.plot(plot_variants=['Pt'], save=False)
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ['steps', 'terraces']
    assert list(ax.get_xticks()) == []
    texts = [t.get_text() for t in ax.texts]
    assert 'CO*$_{\\mathrm{s}}$' in texts and 'CO$_{2}$(g)' in texts
    # each label has the color of its line
    colors = {line.get_label(): line.get_color() for line in ax.lines
              if not line.get_label().startswith('_')}
    for t in ax.texts:
        site = 's' if '{s}' in t.get_text() else 't' if '{t}' in t.get_text() else None
        if site:
            assert t.get_color() == colors['steps' if site == 's' else 'terraces']


def test_free_energy_diagram_mechanisms_dict(co_model):
    ma = analyze.MechanismAnalysis(co_model)
    ma.pressure_correction = False
    fig = ma.plot(plot_variants=['Pt', 'Au'], save=False,
                  mechanisms={'CO on steps': [1, 1, 2, 3, 3]})
    legend = fig.axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ['Pt', 'Au']
    assert set(ma.data_dict) == {'CO on steps'}
