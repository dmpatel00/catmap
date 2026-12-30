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
from catmap.analyze.style import text_color as style_text_color  # noqa: E402
import matplotlib.colors as mpl_colors  # noqa: E402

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


def test_nan_points_are_left_out_of_interpolation():
    x, y = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    pts = list(zip(x.ravel(), y.ravel()))
    z = [px + 2*py for px, py in pts]
    z[12] = np.nan  # the center
    mapp = [(p, [v, np.nan]) for p, v in zip(pts, z)]
    arr = ReactionModel.map_to_array(mapp, [[0, 1], [0, 1]], [9, 9])
    xi, yi = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    assert arr[:, :, 0] == pytest.approx(xi + 2*yi)
    assert np.isnan(arr[:, :, 1]).all()

    mapp = [([v], [np.nan if v == 2 else 3.*v, np.nan]) for v in range(5)]
    arr = ReactionModel.map_to_array(mapp, [[0, 4]], [9, 1])
    assert arr[:, 0] == pytest.approx(3*np.linspace(0, 4, 9))
    assert np.isnan(arr[:, 1]).all()


def test_rate_control_map_with_failed_points(co_model, monkeypatch, tmp_path):
    rows = co_model.gas_names
    cols = co_model.adsorbate_names + co_model.transition_state_names
    points = [p for p, _ in co_model.coverage_map]
    # one failed point in the middle and one in a corner
    failed = [max(points), points[len(points)//2]]
    drc = [[p, [[np.nan if p in failed else p[0]]*len(cols)]*len(rows)]
           for p in points]
    monkeypatch.setattr(co_model, 'rate_control_map', drc, raising=False)
    monkeypatch.setitem(co_model.output_labels, 'rate_control', [rows, cols])
    mm = analyze.MatrixMap(co_model)
    mm.plot_variable = 'rate_control'
    mm.log_scale = False
    fig = mm.plot(save=str(tmp_path / 'drc.pdf'))
    assert any(ax.collections for ax in fig.axes)
    # equal columns still count as equal
    mm.unique_only = True
    assert len(mm.get_included_indices(*mm.get_pts_cols())) == 1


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

def _legend(fig):
    legend = fig.axes[0].get_legend()
    assert legend is not None
    return {t.get_text(): tuple(h.get_facecolor()[:3])
            for t, h in zip(legend.get_texts(), legend.legend_handles)}


def test_single_plot_mode(co_model):
    """plot_mode='single' referred to an undefined variable; it now has a
    legend with the color of each species."""
    vm = vector_map(co_model, 'coverage', plot_mode='single')
    colors = _legend(vm.plot(save=False))
    shown = [labels.label(l, co_model)
             for l in co_model.output_labels['coverage']]
    assert set(colors) <= set(shown) and len(colors) >= 2
    assert len(set(colors.values())) == len(colors)


def test_single_plot_mode_colors_stay_with_species(co_model):
    all_colors = _legend(vector_map(co_model, 'coverage',
                                    plot_mode='single').plot(save=False))
    one = sorted(all_colors)[-1]
    raw = [l for l in co_model.output_labels['coverage']
           if labels.label(l, co_model) == one]
    vm = vector_map(co_model, 'coverage', plot_mode='single', include_labels=raw)
    assert _legend(vm.plot(save=False)) == {one: all_colors[one]}


def test_single_plot_mode_without_legend(co_model):
    vm = vector_map(co_model, 'coverage', plot_mode='single', legend=False)
    assert vm.plot(save=False).axes[0].get_legend() is None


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
    # each label has the color of its line, darkened for reading on white
    colors = {line.get_label(): line.get_color() for line in ax.lines
              if not line.get_label().startswith('_')}
    for t in ax.texts:
        site = 's' if '{s}' in t.get_text() else 't' if '{t}' in t.get_text() else None
        if site:
            line_color = colors['steps' if site == 's' else 'terraces']
            assert np.allclose(mpl_colors.to_rgb(t.get_color()),
                               style_text_color(line_color))


def test_free_energy_diagram_mechanisms_dict(co_model):
    ma = analyze.MechanismAnalysis(co_model)
    ma.pressure_correction = False
    fig = ma.plot(plot_variants=['Pt', 'Au'], save=False,
                  mechanisms={'CO on steps': [1, 1, 2, 3, 3]})
    legend = fig.axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ['Pt', 'Au']
    assert set(ma.data_dict) == {'CO on steps'}


# ------------------------------------------------------------ point labels

from catmap.analyze import point_labels  # noqa: E402


def _boxes(fig, ax):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    return [(t, t.get_window_extent(r)) for t in ax.texts if t.get_visible()], r


def test_surface_labels_clear_of_markers_edges_and_each_other(co_model):
    fig = vector_map(co_model, 'coverage').plot(save=False)
    ax = fig.axes[0]
    boxes, r = _boxes(fig, ax)
    assert len(boxes) == len(co_model.descriptor_dict)
    ax_box = ax.get_window_extent(r)
    for i, (t, b) in enumerate(boxes):
        assert ax_box.x0 <= b.x0 and b.x1 <= ax_box.x1, t.get_text()
        assert ax_box.y0 <= b.y0 and b.y1 <= ax_box.y1, t.get_text()
        for t2, b2 in boxes[i+1:]:
            assert not b.overlaps(b2), (t.get_text(), t2.get_text())
        for x, y in co_model.descriptor_dict.values():
            px, py = ax.transData.transform((x, y))
            assert not b.contains(px, py), (t.get_text(), x, y)


def test_labels_flip_near_the_right_and_top_edges():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    pts = {'mid': (0.5, 0.5), 'right': (0.97, 0.5), 'top': (0.5, 0.97)}
    anns = {k: point_labels.label_point(ax, x, y, k) for k, (x, y) in pts.items()}
    fig.canvas.draw()
    assert anns['mid'].get_horizontalalignment() == 'left'
    assert anns['mid'].get_verticalalignment() == 'bottom'
    assert anns['right'].get_horizontalalignment() == 'right'
    assert anns['top'].get_verticalalignment() == 'top'


def test_crowded_points_get_separate_labels():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0.5, 0.51], [0.5, 0.5], 'o')
    point_labels.label_points(ax, [0.5, 0.51], [0.5, 0.5], ['Pd', 'Pt'])
    (_, b1), (_, b2) = _boxes(fig, ax)[0]
    assert not b1.overlaps(b2)


def test_explicit_label_position_is_kept():
    fig, ax = plt.subplots()
    ann = point_labels.label_point(ax, 0.5, 0.5, 'Pt', xytext=(-20, -20),
                                   textcoords='offset points')
    fig.canvas.draw()
    assert tuple(ann.xyann) == (-20, -20)


# ------------------------------------------------------------ scaling plot

from catmap.analyze.scaling import scaling_equation  # noqa: E402


@pytest.mark.parametrize('coefficients, expected', [
    ([0.6667, 0.6667, 1.83], '0.67 E(O*) + 0.67 E(CO*) + 1.83 [eV]'),
    ([1.0, 0, -0.5], 'E(O*) − 0.5 [eV]'),
    ([-2.0, 1.0, 0], '−2 E(O*) + E(CO*) [eV]'),  # no dangling '+'
    ([0, 0, 5.19], '5.19 [eV]'),
    ([0, 0, 0], '0 [eV]'),
])
def test_scaling_equation(coefficients, expected):
    assert scaling_equation(coefficients, ['O_s', 'CO_s'], _Model()) == expected


def _scaling_axes(fig):
    return [ax for ax in fig.axes if ax.get_title() != 'Scaling error']


def test_scaling_plot_labels_and_limits(co_model):
    sa = analyze.ScalingAnalysis(co_model)
    fig = sa.plot(save=False)
    titles = [ax.get_title() for ax in fig.axes]
    assert 'Scaling error' in titles
    panels = _scaling_axes(fig)
    assert not any('$' in t and '_{' not in t for t in titles)
    for ax in panels:
        assert ax.get_ylabel().startswith('E(') and ax.get_ylabel().endswith(') [eV]')
        assert ax.get_xlabel().endswith(' [eV]') and '*' in ax.get_xlabel()
        # markers are inside the limits, not on them
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        for line in ax.lines:
            if line.get_marker() == 'o':
                (x,), (y,) = line.get_data()
                assert x0 < x < x1 and y0 < y < y1


def test_scaling_plot_skip_constant(co_model):
    def make_constant(model):
        sa = analyze.ScalingAnalysis(model)
        x_axis = sa.x_axis_function
        first = sorted(model.descriptor_dict.values())[0]

        def x_axis_with_constant(descriptors, **kwargs):
            x, lab = x_axis(descriptors, **kwargs)
            x = dict(x)
            x['O-CO_s'] = x_axis(first, **kwargs)[0]['O-CO_s']
            return x, lab
        sa.x_axis_function = x_axis_with_constant
        return sa

    sa = make_constant(co_model)
    n_default = len(_scaling_axes(sa.plot(save=False)))
    sa = make_constant(co_model)
    sa.skip_constant = True
    n_skipped = len(_scaling_axes(sa.plot(save=False)))
    assert n_skipped == n_default - 1


# --------------------------------------------- default labels, panel grid

from catmap.analyze.analysis_base import grid_shape  # noqa: E402


@pytest.mark.parametrize('name, expected', [
    ('O_s', r'E(O*$_{\mathrm{s}}$) [eV]'),  # several site types: site shown
    ('OH_a', r'E(OH*$_{\mathrm{a}}$) [eV]'),
    ('temperature', 'T [K]'),
    ('logPressure', r'log$_{10}$(P / bar)'),
    ('voltage', 'U [V]'),
])
def test_descriptor_label(name, expected):
    assert labels.descriptor_label(name, _TwoSiteModel()) == expected


@pytest.mark.parametrize('variable, log, expected', [
    ('rate', True, r'log$_{10}$(rate / s$^{-1}$)'),
    ('rate', False, r'rate [s$^{-1}$]'),
    ('coverage', False, 'coverage [ML]'),
    ('selectivity', True, r'log$_{10}$(selectivity)'),
    ('some_new_output', False, 'some new output'),
])
def test_value_label(variable, log, expected):
    assert labels.value_label(variable, log=log) == expected


def test_default_axis_and_colorbar_labels(co_model):
    fig = vector_map(co_model, 'production_rate').plot(save=False)
    ax = fig.axes[0]
    assert ax.get_xlabel() == r'E(O*$_{\mathrm{s}}$) [eV]'
    assert ax.get_ylabel() == r'E(CO*$_{\mathrm{s}}$) [eV]'
    ylabels = [a.get_ylabel() for a in fig.axes]
    assert r'log$_{10}$(production rate / s$^{-1}$)' in ylabels


def test_colorbar_label_follows_plot_variable(co_model):
    vm = vector_map(co_model, 'coverage')
    assert 'coverage [ML]' in [a.get_ylabel() for a in vm.plot(save=False).axes]
    vm.plot_variable, vm.log_scale, vm.min, vm.max = 'rate', True, 1e-25, 1e3
    ylabels = [a.get_ylabel() for a in vm.plot(save=False).axes]
    assert r'log$_{10}$(rate / s$^{-1}$)' in ylabels and 'coverage [ML]' not in ylabels


def test_colorbar_label_can_be_turned_off(co_model):
    fig = vector_map(co_model, 'coverage', colorbar_label='').plot(save=False)
    assert 'coverage [ML]' not in [a.get_ylabel() for a in fig.axes]


def test_user_descriptor_labels_kept(co_model):
    fig = vector_map(co_model, 'coverage',
                     descriptor_labels=['x [eV]', 'y [eV]']).plot(save=False)
    assert fig.axes[0].get_xlabel() == 'x [eV]'


@pytest.mark.parametrize('n, shape', [
    (1, (1, 1)), (2, (1, 2)), (3, (1, 3)), (4, (2, 2)), (5, (2, 3)),
    (7, (2, 4)), (9, (3, 3)), (10, (2, 5)), (14, (3, 5)), (16, (4, 4)),
])
def test_grid_shape(n, shape):
    assert grid_shape(n) == shape


def test_grid_shape_columns():
    assert grid_shape(5, 2) == (3, 2)
    assert grid_shape(3, 10) == (1, 3)


def test_n_columns(co_model):
    def map_axes(fig):
        return [a for a in fig.axes if a.get_title()]
    fig = vector_map(co_model, 'coverage', n_columns=1).plot(save=False)
    axes = map_axes(fig)
    assert len(axes) > 1
    assert len({round(a.get_position().x0, 3) for a in axes}) == 1


# ------------------------------------------------------------------ style

import matplotlib as mpl  # noqa: E402
from catmap.analyze import style  # noqa: E402


def test_style_settings():
    assert style.rc_settings(None) is None
    default = style.rc_settings('default')
    assert default['mathtext.default'] == 'regular'
    assert default['pdf.fonttype'] == 42
    assert style.rc_settings('paper')['font.size'] < default['font.size'] \
        < style.rc_settings('talk')['font.size']
    assert style.rc_settings({'font.size': 20})['font.size'] == 20
    with pytest.raises(ValueError, match='Unknown plot_style'):
        style.rc_settings('fancy')


def test_style_does_not_leak(co_model):
    before = dict(mpl.rcParams)
    vector_map(co_model, 'coverage').plot(save=False)
    assert dict(mpl.rcParams) == before


def _tick_size(fig):
    return fig.axes[0].get_xticklabels()[0].get_fontsize()


def test_style_presets_change_sizes(co_model):
    sizes = {s: _tick_size(vector_map(co_model, 'coverage', plot_style=s)
                           .plot(save=False))
             for s in ['paper', 'default', 'talk']}
    assert sizes['paper'] < sizes['default'] < sizes['talk']


def test_style_none_uses_matplotlib_settings(co_model):
    fig = vector_map(co_model, 'coverage', plot_style=None).plot(save=False)
    assert _tick_size(fig) == mpl.font_manager.FontProperties(
        size=mpl.rcParams['xtick.labelsize']).get_size_in_points()


def test_no_gaps_between_contour_bands(co_model):
    fig = vector_map(co_model, 'coverage').plot(save=False)
    contour = fig.axes[0].collections[0]
    assert np.array_equal(contour.get_edgecolor(), contour.get_facecolor())


def test_saved_pdf_has_editable_fonts(co_model, tmp_path):
    out = tmp_path / 'coverage.pdf'
    vector_map(co_model, 'coverage').plot(save=str(out))
    data = out.read_bytes()
    assert b'/Type3' not in data and b'/FontFile' in data


def test_scaling_plot_grid_and_open_frame(co_model):
    sa = analyze.ScalingAnalysis(co_model)
    sa.open_frame = True
    fig = sa.plot(save=False)
    ax = fig.axes[0]
    assert any(l.get_visible() for l in ax.get_xgridlines())
    assert not ax.spines['top'].get_visible()
    assert not ax.spines['right'].get_visible()


def test_free_energy_diagram_open_frame(co_model):
    ma = analyze.MechanismAnalysis(co_model)
    ma.pressure_correction = False
    ma.open_frame = True
    ax = ma.plot(plot_variants=['Pt'], save=False).axes[0]
    assert not ax.spines['top'].get_visible()
    assert ax.spines['left'].get_visible()


# --------------------------------------------------------------- colormap

from catmap.analyze.analysis_base import get_colormap, COLORMAPS  # noqa: E402


def test_default_colormap_is_viridis(co_model):
    fig = vector_map(co_model, 'coverage').plot(save=False)
    assert fig.axes[0].collections[0].get_cmap().name == 'viridis'


@pytest.mark.parametrize('name', COLORMAPS)
def test_colormap_by_name(co_model, name):
    fig = vector_map(co_model, 'coverage', colormap=name).plot(save=False)
    assert fig.axes[0].collections[0].get_cmap().name == name


def test_colormap_object_and_unknown_name():
    assert get_colormap(plt.cm.turbo) is plt.cm.turbo
    with pytest.raises(ValueError, match='Unknown colormap'):
        get_colormap('not_a_colormap')


# ---------------------------------------------------------------- palette

from catmap.analyze.style import PALETTE, OKABE_ITO, get_colors as palette  # noqa: E402
from catmap.analyze.analysis_base import get_colors  # noqa: E402


def test_palette_is_okabe_ito_with_yellow_last():
    assert PALETTE[:len(OKABE_ITO)] == OKABE_ITO
    assert OKABE_ITO[-1].upper() == '#F0E442'
    assert len(set(PALETTE)) == len(PALETTE) == 12
    assert get_colors(3) == PALETTE[:3]
    assert palette(14)[12:] == PALETTE[:2]  # repeats only after 12
    assert get_colors(2, version='mpl') == ['C0', 'C1']


def test_text_color_is_darkened_but_keeps_hue():
    import colorsys
    yellow = mpl_colors.to_rgb('#F0E442')
    dark = style_text_color('#F0E442')
    h0, l0, _ = colorsys.rgb_to_hls(*yellow)
    h1, l1, _ = colorsys.rgb_to_hls(*dark)
    assert l1 <= 0.4 < l0 and h1 == pytest.approx(h0)
    assert style_text_color('#000000') == (0., 0., 0.)


def test_surface_colors_match_between_map_and_scaling_plot(co_model):
    fig = vector_map(co_model, 'coverage').plot(save=False)
    ax = fig.axes[0]
    map_colors = {}
    for t in ax.texts:  # each label belongs to the marker at its xy
        x, y = t.xy
        for line in ax.lines:
            xs, ys = line.get_data()
            if len(xs) == 1 and np.isclose(xs[0], x) and np.isclose(ys[0], y):
                map_colors[t.get_text()] = mpl_colors.to_hex(line.get_color())
    sa = analyze.ScalingAnalysis(co_model)
    sax = sa.plot(save=False).axes[0]
    scaling_colors = {}
    for t in sax.texts:
        x, y = t.xy
        for line in sax.lines:
            xs, ys = line.get_data()
            if len(xs) == 1 and np.isclose(xs[0], x) and np.isclose(ys[0], y):
                scaling_colors[t.get_text()] = mpl_colors.to_hex(line.get_color())
    common = set(map_colors) & set(scaling_colors)
    assert len(common) >= 3
    for s in common:
        assert map_colors[s] == scaling_colors[s], s
    assert set(map_colors.values()) <= {c.lower() for c in PALETTE}


def _diagram_widths(model, **attrs):
    ma = analyze.MechanismAnalysis(model)
    ma.pressure_correction = False
    for k, v in attrs.items():
        setattr(ma, k, v)
    ax = ma.plot(plot_variants=['Pt'], save=False).axes[0]
    return {round(line.get_linewidth(), 6) for line in ax.lines}


def test_free_energy_diagram_lines_follow_style(co_model):
    widths = {s: _diagram_widths(co_model, plot_style=s)
              for s in ['paper', 'default', 'talk']}
    assert all(len(w) == 1 for w in widths.values())  # levels and barriers
    assert widths['default'] == {2.0}  # unchanged default look
    assert max(widths['paper']) < 2.0 < min(widths['talk'])


def test_free_energy_diagram_explicit_line_width_kept(co_model):
    widths = _diagram_widths(co_model, plot_style='talk',
                             energy_line_args={'color': 'k', 'lw': 0.5},
                             barrier_line_args={'color': 'k', 'lw': 0.5})
    assert widths == {0.5}
