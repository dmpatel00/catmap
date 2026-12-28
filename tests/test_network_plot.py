"""Matplotlib plot of the reaction network (catmap.analyze.network_plot):
the layered layout and the figure of ModelExplainer.plot_mechanism_graph."""
import contextlib
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from catmap.analyze import ModelExplainer  # noqa: E402
from catmap.analyze.network_plot import (  # noqa: E402
    layered_layout, _crossings)

from test_explain import _quiet, co_log, gc_work  # noqa: E402,F401
from test_mechanism_graph import orr, refined  # noqa: E402,F401

GC_POINT = [-1.5, 300.0]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _check_layout(nodes, edges, widths, pos, routes, gap):
    layers = {}
    for n, (x, y) in pos.items():
        layers.setdefault(y, []).append((x, n))
    for row in layers.values():
        row.sort()
        for (x1, a), (x2, b) in zip(row, row[1:]):
            assert x2 - x1 >= (widths.get(a, 1) + widths.get(b, 1)) / 2 \
                + gap - 1e-9, (a, b)
    for u, v in edges:
        route = routes[(u, v)]
        # one routing point per layer between the ends
        assert len(route) == abs(round(pos[v][1] - pos[u][1])) - 1 \
            or pos[u][1] == pos[v][1]


def test_layout_dag():
    nodes = ['a', 'b', 'c', 'd', 'e']
    edges = [('a', 'b'), ('b', 'c'), ('c', 'd'), ('a', 'd'), ('e', 'c')]
    pos, routes = layered_layout(nodes, edges, sources=['a'], sinks=['d'],
                                 node_gap=0.3)
    layer = {n: p[1] for n, p in pos.items()}
    assert all(layer[u] < layer[v] for u, v in edges)
    assert layer['a'] == 0 and layer['d'] == max(layer.values())
    # a node without predecessors sits just above its successor
    assert layer['e'] == layer['c'] - 1
    assert len(routes[('a', 'd')]) == 2
    _check_layout(nodes, edges, {}, pos, routes, 0.3)


def test_layout_cycle_and_ordering():
    # a cycle (b -> c -> b) is laid out without error
    nodes = ['a', 'b', 'c', 'd']
    edges = [('a', 'b'), ('b', 'c'), ('c', 'b'), ('c', 'd')]
    pos, routes = layered_layout(nodes, edges)
    assert set(pos) == set(nodes) and set(routes) == set(edges)
    # the barycenter sweeps remove the crossing of a twisted ladder
    nodes = ['a1', 'a2', 'b2', 'b1']
    edges = [('a1', 'b1'), ('a2', 'b2')]
    pos, _ = layered_layout(nodes, edges)
    assert (pos['a1'][0] < pos['a2'][0]) == (pos['b1'][0] < pos['b2'][0])
    layers = [['a1', 'a2'], ['b2', 'b1']]
    assert _crossings(layers, {'a1': ['b1'], 'a2': ['b2']}) == 1


def _boxes(ax):
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    out = []
    for t in ax.texts:
        patch = t.get_bbox_patch()
        if patch is None:
            continue
        bb = patch.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        out.append((t.get_text(), (x0, y0, x1, y1)))
    return out


def test_plot_at_point(refined):
    explainer = ModelExplainer(refined)
    ax = _quiet(explainer.plot_mechanism_graph, [2.0, 1.75])
    fig = ax.figure
    texts = [t.get_text() for t in ax.texts]
    graph = _quiet(explainer.mechanism_graph, [2.0, 1.75])
    for n in graph.species:
        assert n.tex in texts
    for n in graph.steps:
        assert str(n.step) in texts
    assert r'$\times$2' in texts
    assert ax.get_title().startswith('Reaction network, E(O*$_{')
    # two colorbars: rates and coverages
    labels = [a.get_xlabel() for a in ax.child_axes]
    assert any('net rate' in l for l in labels)
    assert any('coverage' in l for l in labels)
    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    assert len(arrows) == len(graph.edges)
    # arrows start and end outside the node boxes, and nothing is outside
    # the axes
    fig.canvas.draw()
    nodes = [b for text, b in _boxes(ax) if text in
             [n.tex for n in graph.species] + [str(i) for i in range(9)]]
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    for arrow in arrows:
        verts = arrow._path_original.vertices   # the routed edge
        for p in (verts[0], verts[-1]):
            assert not any(b[0] + 1e-6 < p[0] < b[2] - 1e-6 and
                           b[1] + 1e-6 < p[1] < b[3] - 1e-6 for b in nodes)
        drawn = arrow.get_window_extent(renderer)
        assert drawn.x0 >= frame.x0 - 1 and drawn.x1 <= frame.x1 + 1
        assert drawn.y0 >= frame.y0 - 1 and drawn.y1 <= frame.y1 + 1
    # no two nodes overlap
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or \
                b[3] <= a[1]
    # the fastest step is the darkest, the slowest the lightest
    color = {}
    for t in ax.texts:
        if t.get_text().isdigit() and t.get_bbox_patch() is not None:
            color[int(t.get_text())] = sum(
                t.get_bbox_patch().get_facecolor()[:3])
    rates = {n.step: abs(float(n.value)) for n in graph.steps}
    # (nearly equal rates can share a color of the 256-entry colormap)
    assert color[max(rates, key=rates.get)] == min(color.values())
    assert color[min(rates, key=rates.get)] == max(color.values())


def test_plot_options(refined, gc_work, orr):
    explainer = ModelExplainer(refined)
    # structure only: no colorbars, no values
    ax = _quiet(explainer.plot_mechanism_graph)
    assert not ax.child_axes
    assert ax.get_title() == 'Reaction network, structure only'
    # annotations, one mechanism, left to right, on given axes
    fig, given = plt.subplots()
    ax = _quiet(explainer.plot_mechanism_graph, [2.0, 1.75],
                mechanism='terraces', direction='LR', annotate='both',
                ax=given)
    assert ax is given
    texts = '\n'.join(t.get_text() for t in ax.texts)
    assert r'24.5 s$^{-1}$' in texts and 'G$_{a}$ 0.46 / 2.93 eV' in texts
    assert ax.get_title().startswith('Mechanism terraces')
    # hidden species are listed with their labels
    ax = _quiet(ModelExplainer(orr).plot_mechanism_graph, [0.6, 300.0],
                hide='pe_g')
    texts = [t.get_text() for t in ax.texts]
    assert 'pe_g' not in texts
    assert '+ H$^{+}$ + e$^{-}$' in texts
    for bad in (dict(direction='up'), dict(annotate='all')):
        with pytest.raises(ValueError):
            _quiet(explainer.plot_mechanism_graph, [2.0, 1.75], **bad)
    # graph.plot is the same drawing
    graph = _quiet(ModelExplainer(gc_work[1]).mechanism_graph, GC_POINT)
    ax = graph.plot(annotate='rate')
    assert r'3.3$\times$10$^{7}$ s$^{-1}$' in [t.get_text() for t in ax.texts]


def test_cli_plot_network(co_log, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                     '--plot-network=net.png --hide=CO_g')
        assert 'Saved net.png' in capsys.readouterr().err
        with open('net.png', 'rb') as f:
            assert f.read(8) == b'\x89PNG\r\n\x1a\n'
        cli.main('explain CO_oxidation.log --plot-network=net.pdf')
        assert os.path.getsize('net.pdf') > 0
        capsys.readouterr()
        with pytest.raises(SystemExit):
            cli.main('explain CO_oxidation.log --plot-network=net.png '
                     '--mechanism=nothing')
        capsys.readouterr()
    finally:
        os.chdir(cwd)


def test_docs_page():
    from pathlib import Path
    docs = Path(__file__).parent.parent / 'docs' / 'source'
    assert (docs / '_static' / 'mechanism_plot_CO.png').exists()
    page = (docs / 'topics' / 'mechanism_graph.rst').read_text()
    assert "plot_mechanism_graph([2.0, 1.75], annotate='rate')" in page
    assert '--plot-network' in (docs / 'topics' /
                                'explain_command.rst').read_text()


def _places(ax):
    """{text: position} of the node labels, and the limits of the axes."""
    return ({t.get_text(): t.get_position() for t in ax.texts
             if t.get_bbox_patch() is not None
             and t.get_zorder() == 4},
            ax.get_xlim(), ax.get_ylim())


def _arrow_ends(ax):
    return [(tuple(p._path_original.vertices[0]),
             tuple(p._path_original.vertices[-1]))
            for p in ax.patches if isinstance(p, FancyArrowPatch)]


def _reversed(graph, step):
    """A copy of the graph with one step running the other way."""
    import copy
    new = copy.deepcopy(graph)
    node = new.nodes['step:%d' % step]
    node.reverse = not node.reverse
    for e in new.edges:
        if e.step == step:
            e.source, e.target = e.target, e.source
    return new


@pytest.mark.parametrize('direction', ['TB', 'LR'])
def test_layout_from_reversed_step(orr, direction):
    # reversing a step moves the nodes, unless the layout is fixed; the
    # arrows of the step then run the other way along the same routes
    graph = _quiet(ModelExplainer(orr).mechanism_graph, [0.6, 300.0],
                   hide='pe_g')
    kw = dict(annotate='both', direction=direction)
    moved = 0
    for step in [n.step for n in graph.steps]:
        other = _reversed(graph, step)
        assert other._ends() != graph._ends() or other.edges != graph.edges
        reference = graph.plot(**kw)
        moved += _places(other.plot(**kw)) != _places(reference)
        fixed = other.plot(layout_from=graph, **kw)
        assert _places(fixed) == _places(reference)
        for e, a, b in zip(graph.edges, _arrow_ends(reference),
                           _arrow_ends(fixed)):
            want = a[::-1] if e.step == step else a
            for p, q in zip(want, b):
                assert p == pytest.approx(q, abs=0.02)
        plt.close('all')
    assert moved


def test_layout_from_explainer(refined):
    explainer = ModelExplainer(refined)
    points = [2.0, 1.75], [1.0, 1.75]
    # the rates written next to the steps don't change the positions
    kw = dict(annotate='both')
    a, b = [_quiet(explainer.plot_mechanism_graph, p,
                   layout_from='structure', **kw) for p in points]
    assert _places(a) == _places(b)
    assert [t.get_text() for t in a.texts] != [t.get_text() for t in b.texts]
    # another point: the layout that point has by itself
    own = _quiet(explainer.plot_mechanism_graph, points[0], **kw)
    c = _quiet(explainer.plot_mechanism_graph, points[1],
               layout_from=points[0], **kw)
    assert _places(c) == _places(own)
    # one mechanism in its place in the whole network
    whole = _quiet(explainer.mechanism_graph)
    full = _places(whole.plot())
    part = _places(_quiet(explainer.plot_mechanism_graph,
                          mechanism='terraces', layout_from=whole))
    assert len(part[0]) < len(full[0])
    assert all(full[0][k] == v for k, v in part[0].items())
    assert part[1:] == full[1:]


def test_layout_from_errors(refined):
    explainer = ModelExplainer(refined)
    with pytest.raises(ValueError, match="'structure'"):
        _quiet(explainer.plot_mechanism_graph, layout_from='first')
    part = _quiet(explainer.mechanism_graph, mechanism='terraces')
    with pytest.raises(ValueError, match='does not contain'):
        _quiet(explainer.plot_mechanism_graph, layout_from=part)
