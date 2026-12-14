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
    graph = _graph(model, point, sites=True)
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
    graph = _graph(model, GC_POINT, sites=True)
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
    assert 'theta(H_s) = 0.495,' in graph.nodes['theta'].value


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
    # the temperature -> kf, kr edges are noted on the temperature node
    implicit = [e for e in graph.edges if e.implicit]
    assert {(e.source, e.target) for e in implicit} == {
        ('D:temperature', 'kf:1'), ('D:temperature', 'kr:1')}
    assert dot.count(' -> ') == len(graph.edges) - len(implicit)
    assert '"temperature\\n300.0 K\\nused by every kf, kr"' in dot
    full_dot = graph.to_dot(all_edges=True)
    assert full_dot.count(' -> ') == len(graph.edges)
    assert 'used by every kf, kr' not in full_dot
    assert 'style=dashed' in dot and 'rank=same' in dot
    assert '"G(H_s)\\n-0.490 eV"' in dot
    mermaid = graph.to_mermaid()
    assert mermaid.startswith('flowchart LR')
    assert mermaid.count('-->') + mermaid.count('-.->') == \
        len(graph.edges) - len(implicit)
    assert 'used by every kf, kr' in mermaid
    full_mermaid = graph.to_mermaid(all_edges=True)
    assert full_mermaid.count('-->') + full_mermaid.count('-.->') == \
        len(graph.edges)
    assert '["G(H_s)<br/>-0.490 eV"]' in mermaid
    assert '["G(H_s)"]' in graph.to_mermaid(values=False)
    text = str(graph)
    assert "G'(H_s) = 0.000 eV" in text
    assert "<- G(H_s) [interactions +0.490]" in text
    for name, head in [('g.dot', 'digraph'), ('g.mmd', 'flowchart')]:
        assert graph.render(str(tmp_path / name)) == str(tmp_path / name)
        assert (tmp_path / name).read_text().startswith(head)
    graph.render(str(tmp_path / 'g.dot'), all_edges=True)
    assert (tmp_path / 'g.dot').read_text() == full_dot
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
        cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                 '--graph=co.dot --step=2')
        default = open('co.dot').read()
        cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                 '--graph=co.dot --step=2 --all-edges --sites')
        full = open('co.dot').read()
        capsys.readouterr()
        assert 'used by every kf, kr' in default
        assert 'used by every kf, kr' not in full
        assert '"G(s)' not in default and '"G(s)' in full
        assert full.count(' -> ') > default.count(' -> ')
        for bad in ['--step=1 --rates --point=1.0,1.75',
                    '--all-edges --rates --point=1.0,1.75',
                    '--sites --tof --point=1.0,1.75',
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
    """The examples of docs/source/topics/rate_graph.rst and the "As a
    graph" section of explain_example.rst are at the point with the largest
    H2 production, and quote its numbers."""
    model = gc_work[1]
    i = model.gas_names.index('H2_g')
    point = max(model.production_rate_map, key=lambda e: float(e[1][i]))[0]
    assert [float(x) for x in point] == pytest.approx([-1.5, 300.0])
    graph = _graph(model, point, gas='H2_g')
    rates = _quiet(ModelExplainer(model).explain_rates, point)
    topics = os.path.join(os.path.dirname(__file__), '..', 'docs', 'source',
                          'topics')
    text = open(os.path.join(topics, 'rate_graph.rst')).read()
    for quoted in ["  G'(H_s) = -0.015 eV",
                   "      <- G(H_s) [interactions +0.775], coverages "
                   "(steady state) [coverages]",
                   "  G_IS[1] = -0.029 eV",
                   "      <- G'(H_s) [x 2]"]:
        assert quoted in text, quoted
        assert quoted in str(graph), quoted
    assert "rate_graph([-1.5, 300.0], gas='H2_g')" in text
    assert '--point=-1.5,300.0 --graph=h2.svg --gas=H2_g' in text
    example = open(os.path.join(topics, 'explain_example.rst')).read()
    section = example[example.index('As a graph'):]
    tof = graph.nodes['TOF:H2_g'].value
    ref = _graph(model, GC_POINT, gas='H2_g').nodes['TOF:H2_g'].value
    for quoted, value in [
            ('1.66e+07 1/s', '%.2e 1/s' % float(tof)),
            ('6.7 times', '%.1f times' % (float(tof) / float(ref))),
            ('lowers it by 0.450 eV', 'lowers it by %.3f eV' % -float(
                [e for e in graph.inputs('G:H_s')
                 if e.source == 'E:H_s'][0].label.split()[-1])),
            ('theta = 0.638', 'theta = %.3f' % rates.species[0]['coverage']),
            ('+0.775 eV', '%+.3f eV' % (graph.nodes['Gi:H_s'].value -
                                        graph.nodes['G:H_s'].value)),
            ('G_af = 0.029 eV', 'G_af = %.3f eV'
             % graph.nodes['Gaf:1'].value)]:
        assert quoted in section, quoted
        assert quoted == value, (quoted, value)


def test_sites(gc_work, co_model):
    graph = _graph(gc_work[1], GC_POINT)
    assert 'G:s' not in graph.nodes and 'E:s' not in graph.nodes
    assert 'energies of the empty sites (s) are 0 and not shown' in \
        graph.notes
    # the state energy still lists the site in its equation
    assert graph.nodes['FS:1'].equation == 'G(H2_g) + G(s) + G(s)'
    full = _graph(gc_work[1], GC_POINT, sites=True)
    assert {'G:s', 'E:s'} <= set(full.nodes)
    assert not any('empty sites' in n for n in full.notes)
    assert set(full.nodes) - set(graph.nodes) == {'G:s', 'E:s'}


def test_labels_only_on_the_correction_edge(tmp_path):
    from tutorial_models import build_model
    model = build_model('ORR_thermo', tmp_path)
    graph = _graph(model, model.coverage_map[0][0], gas='H2O_g')
    into_G = [e for e in graph.edges
              if graph.nodes[e.target].kind == 'free_energy']
    ts = [e for e in into_G if e.target.startswith('G:echemTS')]
    assert ts and any(e.source.startswith('G:') for e in ts)
    for e in into_G:
        if e.source.startswith('E:') or e.partial:
            continue
        assert e.label == '', e
    # the correction stages are on the edge from E and in the equation
    for nid in {e.target for e in ts}:
        (edge,) = [e for e in graph.inputs(nid) if e.source.startswith('E:')]
        assert 'generate_echem_TS_energies' in edge.label
        assert 'generate_echem_TS_energies' in graph.nodes[nid].equation


def test_number_format():
    from catmap.analyze.rate_graph import _num
    assert [_num(x) for x in (0.43691, 18.47, 300.0, 1604.0, 0.0012941,
                              2.5e6, -1.0, 0.0)] == [
        '0.437', '18.5', '300.0', '1.60e+03', '0.00129', '2.50e+06',
        '-1.0', '0.0']


def test_cli_suggests_focus_for_large_graphs(co_log, capsys, monkeypatch):
    from catmap import cli
    monkeypatch.setattr(cli, 'GRAPH_NODES_READABLE', 10)
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        cli.main('explain CO_oxidation.log --point=1.0,1.75 --graph=co.dot')
        assert 'hard to read; --gas=NAME or --step=N' in \
            capsys.readouterr().err
        cli.main('explain CO_oxidation.log --point=1.0,1.75 --graph=co.dot '
                 '--gas=CO2_g')
        assert 'hard to read' not in capsys.readouterr().err
    finally:
        os.chdir(cwd)


def test_averaged_transition_state_corrections(tmp_path):
    """A transition state without frequencies gets the average of the
    thermal corrections of its IS and FS adsorbates (pe-H_s in the HER
    tutorial: (H_s + nothing)/2)."""
    from tutorial_models import build_model
    model = build_model('HER', tmp_path)
    point = model.coverage_map[0][0]
    graph = _graph(model, point)
    corrections = _quiet(ModelExplainer(model).explain_corrections, point)
    edges = {(e.source, e.target): e for e in graph.edges}
    mode = 'harmonic_adsorbate'

    def correction(name):
        return sum(t.value for t in corrections.get(name).terms
                   if t.mode == mode and not t.superseded)

    averaged = {}
    for (src, dst), e in edges.items():
        if e.partial:
            assert e.label == 'avg. ' + mode
            averaged.setdefault(dst[2:], []).append(src[2:])
    assert averaged == {'H-H_s': ['H_s'], 'O-pe_s': ['O_s', 'OH_s'],
                        'pe-H_s': ['H_s'], 'pe-OH_s': ['OH_s']}
    for ts in averaged:
        rxn = [r for r in model.elementary_rxns
               if len(r) == 3 and ts in r[1]][0]
        IS = [s for s in rxn[0] if s in model.adsorbate_names]
        FS = [s for s in rxn[-1] if s in model.adsorbate_names]
        assert correction(ts) == pytest.approx(
            (sum(map(correction, IS)) + sum(map(correction, FS))) / 2)
    assert graph.nodes['G:H-H_s'].equation.startswith(
        'E + harmonic_adsorbate (+0.159; average of the IS (H_s + H_s) and '
        'FS (none) corrections)')
    # only the correction of H_s reaches pe-H_s, not its free energy
    assert not {'G:H_s', 'E:H_s'} & graph.upstream('G:pe-H_s')
    assert 'G:H_s' in graph.upstream('r:3')
    focused = graph.focus('r:3')
    assert ('G:H_s', 'G:pe-H_s') in {(e.source, e.target)
                                     for e in focused.edges}
    dot = focused.to_dot()
    assert dot.count('style=dotted') == 1
    assert '-.->|"avg. harmonic_adsorbate"|' in focused.to_mermaid()
    # in a structure-only graph too
    structure = _graph(model)
    assert {(e.source, e.target) for e in structure.edges if e.partial} == \
        {(s, d) for (s, d), e in edges.items() if e.partial}
    assert 'harmonic_adsorbate (average of the IS (H_s) and FS (none) ' \
        'corrections)' in structure.nodes['G:pe-H_s'].equation
