"""ModelExplainer.rate_graph (catmap.analyze.rate_graph): the graph of the
equations from the model inputs to the rates and TOFs, checked against the
reactions and the numbers of explain_rates / explain_corrections /
explain_tof."""
import os
import re
import shutil
from collections import Counter

import pytest

from catmap.analyze import ModelExplainer, RateGraph

# fixtures and helpers of the explainer tests (one model run per module)
from test_explain import _quiet, co_log, co_model, gc_work  # noqa: F401

GC_POINT = [-1.0, 300.0]


def _graph(model, *args, **kwargs):
    return _quiet(ModelExplainer(model).rate_graph, *args, **kwargs)


def _state_species(graph, nid):
    """Species of a state node, from its input edges (G' -> species)."""
    out = Counter()
    for e in graph.inputs(nid):
        src = graph.nodes[e.source]
        if src.species is None:
            continue
        m = re.match(r'x (\d+)$', e.label)
        out[src.species] += int(m.group(1)) if m else 1
    return out


@pytest.mark.parametrize('which', ['co', 'gc'])
def test_state_edges_match_reactions(which, co_model, gc_work):
    model = co_model if which == 'co' else gc_work[1]
    point = model.coverage_map[0][0] if which == 'co' else GC_POINT
    graph = _graph(model, point)
    for i, rxn in enumerate(model.elementary_rxns):
        assert _state_species(graph, 'IS:%d' % i) == Counter(rxn[0])
        assert _state_species(graph, 'FS:%d' % i) == Counter(rxn[-1])
        if len(rxn) == 3 and rxn[1]:
            assert _state_species(graph, 'TS:%d' % i) == Counter(rxn[1])
        else:
            assert {e.source for e in graph.inputs('TS:%d' % i)} == \
                {'IS:%d' % i, 'FS:%d' % i}
        for key in ('Gaf', 'Gar'):
            assert {e.source for e in graph.inputs('%s:%d' % (key, i))} == \
                {'IS:%d' % i, 'TS:%d' % i, 'FS:%d' % i}
        assert {e.source for e in graph.inputs('r:%d' % i)} >= \
            {'kf:%d' % i, 'kr:%d' % i, 'theta'}


def test_values_match_explainer(gc_work):
    model = gc_work[1]
    explainer = ModelExplainer(model)
    graph = _graph(model, GC_POINT)
    rates = _quiet(explainer.explain_rates, GC_POINT)
    corrections = _quiet(explainer.explain_corrections, GC_POINT)
    tof = _quiet(explainer.explain_tof, GC_POINT)
    for step in rates.steps:
        i = step.index
        for nid, ref in [('IS', step.G_IS), ('TS', step.G_TS),
                         ('FS', step.G_FS), ('Gaf', step.G_af),
                         ('Gar', step.G_ar), ('kf', step.kf),
                         ('kr', step.kr), ('r', step.rate)]:
            assert float(graph.nodes['%s:%d' % (nid, i)].value) == \
                pytest.approx(float(ref), rel=1e-12, abs=1e-15), (nid, i)
    for sp in corrections.species:
        if sp.G is None:
            continue
        assert graph.nodes['E:' + sp.name].value == pytest.approx(sp.E)
        assert graph.nodes['G:' + sp.name].value == pytest.approx(sp.G)
    for s in rates.species:
        if s['kind'] in ('adsorbate', 'transition state'):
            assert graph.nodes['Gi:' + s['name']].value == \
                pytest.approx(s['G'])
    for g in tof.gases:
        assert float(graph.nodes['TOF:' + g.name].value) == \
            pytest.approx(float(g.tof), rel=1e-12)
    assert 'theta(H_s) = 0.4952' in graph.nodes['theta'].value


def test_corrections_and_interactions(gc_work):
    graph = _graph(gc_work[1], GC_POINT)
    edges = {(e.source, e.target): e for e in graph.edges}
    # grand-canonical correction of H_s reads the voltage descriptor
    assert edges[('E:H_s', 'G:H_s')].label == 'grand_canonical -0.150'
    assert ('D:voltage', 'G:H_s') in edges
    # hydrogen electrode: G(OH_g) from G(H2O_g) and G(H2_g)
    assert {'G:H2O_g', 'G:H2_g'} <= {e.source for e in
                                     graph.inputs('G:OH_g')}
    # interactions at the steady-state coverages
    assert edges[('G:H_s', 'Gi:H_s')].label == 'interactions +0.490'
    assert edges[('theta', 'Gi:H_s')].feedback
    assert edges[('r:0', 'theta')].feedback
    # the rate constants depend on the temperature descriptor
    assert ('D:temperature', 'kf:0') in edges
    # the state energies use the energies with interactions
    assert _state_species(graph, 'FS:0') == Counter(['H_s', 'OH_g'])
    assert 'Gi:H_s' in {e.source for e in graph.inputs('FS:0')}


def test_upstream_stops_at_coverages(gc_work):
    graph = _graph(gc_work[1], GC_POINT)
    up = graph.upstream('r:1')
    assert 'theta' in up and 'r:0' not in up and 'kf:0' not in up
    assert {'G:H_s', 'E:H_s', 'D:voltage', 'D:temperature'} <= up
    assert 'r:0' in graph.upstream('theta')


def test_focus(gc_work):
    model = gc_work[1]
    full = _graph(model, GC_POINT)
    step = _graph(model, GC_POINT, step=1)
    assert set(step.nodes) == full.upstream('r:1')
    gas = _graph(model, GC_POINT, gas='H2_g')
    assert [n.id for n in gas.nodes.values() if n.kind == 'tof'] == \
        ['TOF:H2_g']
    assert set(gas.nodes) == full.upstream('TOF:H2_g')
    both = _graph(model, GC_POINT, step=[0], gas=['H2_g'])
    assert set(both.nodes) == full.upstream('r:0', 'TOF:H2_g')
    assert all(e.source in both.nodes and e.target in both.nodes
               for e in both.edges)
    with pytest.raises(ValueError, match='numbered 0 to 1'):
        _graph(model, GC_POINT, step=2)
    with pytest.raises(ValueError, match='not a gas'):
        _graph(model, GC_POINT, gas='CO_g')


def test_structure_only(gc_work):
    model = gc_work[1]
    graph = _graph(model)
    assert not graph.has_values
    assert all(n.value is None for n in graph.nodes.values())
    assert 'structure only' in str(graph)
    # the first solved point is the reference potential of the
    # grand-canonical correction, which changes nothing there; its edges
    # are still in the graph
    assert model.coverage_map[0][0][0] == pytest.approx(-0.5)
    edges = {(e.source, e.target): e for e in graph.edges}
    assert edges[('E:H_s', 'G:H_s')].label == 'grand_canonical'
    assert ('D:voltage', 'G:H_s') in edges
    assert set(graph.nodes) == set(_graph(model, GC_POINT).nodes)
    assert '0.' not in graph.to_mermaid()
    with pytest.raises(ValueError, match='need a descriptor point'):
        _graph(model, energy_shifts={'H_s': 0.1})


def test_linear_scaler_edges(co_model):
    point = co_model.coverage_map[0][0]
    graph = _graph(co_model, point)
    names = co_model.descriptor_names
    E = graph.nodes['E:O-CO_s']
    row = co_model.scaler.coefficient_matrix[
        (co_model.adsorbate_names + co_model.transition_state_names)
        .index('O-CO_s')]
    assert E.value == pytest.approx(
        sum(c * d for c, d in zip(row, list(point) + [1])))
    sources = {e.source for e in graph.inputs('E:O-CO_s')}
    assert sources == {'D:' + d for d, c in zip(names, row) if c}
    # descriptors that are adsorbate energies themselves
    assert [e.label for e in graph.inputs('E:' + names[0])] == ['=']
    # thermal gas corrections read the temperature setting
    assert ('S:temperature', 'G:CO_g') in {(e.source, e.target)
                                           for e in graph.edges}


def test_what_if_shift(gc_work):
    model = gc_work[1]
    graph = _graph(model, GC_POINT, energy_shifts={'H_s': 0.1})
    node = graph.nodes['G:H_s']
    assert node.value == pytest.approx(-0.39)
    assert 'what-if shift (+0.100)' in node.equation
    assert 'shift +0.100' in graph.inputs('G:H_s')[0].label
    assert any('H_s shifted' in n for n in graph.notes)


def test_exports(gc_work, tmp_path):
    graph = _graph(gc_work[1], GC_POINT, gas='H2_g')
    dot = graph.to_dot()
    assert dot.startswith('digraph rate_graph {')
    assert dot.count(' -> ') == len(graph.edges)
    assert 'style=dashed' in dot and 'rank=same' in dot
    assert '"G(H_s)\\n-0.490 eV"' in dot
    mermaid = graph.to_mermaid()
    assert mermaid.startswith('flowchart LR')
    assert mermaid.count('-->') + mermaid.count('-.->') == len(graph.edges)
    assert '["G(H_s)<br/>-0.490 eV"]' in mermaid
    assert '["G(H_s)"]' in graph.to_mermaid(values=False)
    text = str(graph)
    assert "G'(H_s) = 0.000 eV" in text
    assert "<- G(H_s) [interactions +0.490]" in text
    for name, head in [('g.dot', 'digraph'), ('g.mmd', 'flowchart')]:
        assert graph.render(str(tmp_path / name)) == str(tmp_path / name)
        assert (tmp_path / name).read_text().startswith(head)
    with pytest.raises(ValueError, match='extension'):
        graph.render(str(tmp_path / 'graph'))
    svg = tmp_path / 'g.svg'
    if shutil.which('dot'):
        graph.render(str(svg))
        assert '<svg' in svg.read_text()
        assert sorted(os.listdir(tmp_path)) == ['g.dot', 'g.mmd', 'g.svg']
    else:
        with pytest.raises(RuntimeError, match='Graphviz'):
            graph.render(str(svg))


def test_render_without_dot(gc_work, tmp_path, monkeypatch):
    graphviz = pytest.importorskip('graphviz')

    def missing(*args, **kwargs):
        raise graphviz.ExecutableNotFound(['dot'])
    monkeypatch.setattr(graphviz.Source, 'render', missing)
    graph = _graph(gc_work[1], GC_POINT, step=1)
    with pytest.raises(RuntimeError, match='.dot or .mmd'):
        graph.render(str(tmp_path / 'g.png'))


def test_networkx(gc_work):
    nx = pytest.importorskip('networkx')
    g = _graph(gc_work[1], GC_POINT).to_networkx()
    assert isinstance(g, nx.DiGraph)
    assert g.nodes['G:H_s']['label'] == 'G(H_s)'
    assert g.edges['theta', 'r:0']['feedback']


def test_subgraph_is_rate_graph(gc_work):
    graph = _graph(gc_work[1], GC_POINT)
    sub = graph.focus('kf:0')
    assert isinstance(sub, RateGraph)
    assert set(sub.nodes) == graph.upstream('kf:0')
    assert graph.node('G(H_s)').id == 'G:H_s'
    with pytest.raises(KeyError):
        graph.node('nothing')


def test_cli_graph(co_log, gc_work, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                 '--graph=co.mmd --step=2')
        captured = capsys.readouterr()
        assert captured.out == ''
        assert 'Saved co.mmd' in captured.err
        text = open('co.mmd').read()
        assert 'r[2]' in text and 'r[0]' not in text
        cli.main('explain CO_oxidation.log --graph=co.dot')
        assert 'structure only' in open('co.dot').read()
        capsys.readouterr()
        for bad in ['--step=1 --rates --point=1.0,1.75',
                    '--graph=co --point=1.0,1.75',
                    '--graph=co.dot --shift=O_s=0.1']:
            with pytest.raises(SystemExit):
                cli.main('explain CO_oxidation.log ' + bad)
            capsys.readouterr()
    finally:
        os.chdir(cwd)
    os.chdir(gc_work[0])
    try:
        cli.main('explain alkaline_HER_gc.log --point=-1.0,300.0 '
                 '--graph=h2.dot --gas=H2_g --shift=H_s=0.1')
        assert 'shift +0.100' in open('h2.dot').read()
        capsys.readouterr()
    finally:
        os.chdir(cwd)


def test_docs_page(gc_work):
    """The listing quoted on docs/source/topics/rate_graph.rst."""
    graph = _graph(gc_work[1], GC_POINT, gas='H2_g')
    doc = (os.path.join(os.path.dirname(__file__), '..', 'docs', 'source',
                        'topics', 'rate_graph.rst'))
    text = open(doc).read()
    for quoted in ["  G'(H_s) = 0.000 eV",
                   "      <- G(H_s) [interactions +0.490], coverages "
                   "(steady state) [coverages]",
                   "  G_IS[1] = 0.001 eV",
                   "      <- G'(H_s) [x 2]"]:
        assert quoted in text, quoted
        assert quoted in str(graph), quoted
