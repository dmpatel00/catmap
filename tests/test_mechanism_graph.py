"""ModelExplainer.mechanism_graph (catmap.analyze.mechanism_graph): the
reaction network of a model, checked against its reactions and the numbers
of explain_rates."""
import contextlib
import io
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

from catmap import ReactionModel
from catmap.analyze import ModelExplainer, MechanismGraph
from catmap.analyze.mechanism_graph import build_mechanism_graph

# fixtures and helpers of the explainer tests (one model run per module)
from test_explain import _quiet, co_log, co_model, gc_work  # noqa: F401
from tutorial_models import build_model

GC_POINT = [-1.5, 300.0]
DOCS = Path(__file__).parent.parent / 'docs' / 'source'


def _graph(model, *args, **kwargs):
    return _quiet(ModelExplainer(model).mechanism_graph, *args, **kwargs)


@pytest.fixture(scope='module')
def refined(tmp_path_factory):
    """CO oxidation on steps and terraces (two rxn_mechanisms), at a point
    where some steps run in reverse."""
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model('CO_oxidation_refined',
                            tmp_path_factory.mktemp('refined'))
    return model


@pytest.fixture(scope='module')
def orr(tmp_path_factory):
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model('ORR_thermo', tmp_path_factory.mktemp('orr'))
    return model


def _drawn_species(graph, step):
    """{species: signed stoichiometry} of a step as drawn, in the forward
    direction of the reaction (products positive)."""
    node = graph.nodes['step:%d' % step]
    sign = -1 if node.reverse else 1
    out = Counter()
    for e in graph.edges:
        if e.step != step:
            continue
        if e.target == node.id:
            out[graph.nodes[e.source].name] -= sign * e.stoichiometry
        else:
            out[graph.nodes[e.target].name] += sign * e.stoichiometry
    return out


def _net(model, rxn, sites):
    IS, FS = Counter(rxn[0]), Counter(rxn[-1])
    out = Counter()
    for sp in set(IS) | set(FS):
        if not sites and sp in model.site_names:
            continue
        if FS[sp] != IS[sp]:
            out[sp] = FS[sp] - IS[sp]
    return out


@pytest.mark.parametrize('sites', [False, True])
@pytest.mark.parametrize('which', ['co', 'gc', 'refined'])
def test_edges_match_reactions(which, sites, co_model, gc_work, refined):
    model = {'co': co_model, 'gc': gc_work[1], 'refined': refined}[which]
    for point in (None, model.coverage_map[0][0]):
        graph = _graph(model, point, sites=sites)
        assert [n.step for n in graph.steps] == \
            list(range(len(model.elementary_rxns)))
        for i, rxn in enumerate(model.elementary_rxns):
            want = _net(model, rxn, sites)
            want = Counter({('*_' + k if k in model.site_names else k): v
                            for k, v in want.items()})
            assert _drawn_species(graph, i) == want, (i, rxn)
        kinds = {n.kind for n in graph.species}
        assert ('site' in kinds) == sites
        assert not any(n.name in (model.transition_state_names or [])
                       for n in graph.species)


def test_values_match_explainer(gc_work, refined):
    for model in (gc_work[1], refined):
        point = [float(x) for x in model.coverage_map[-1][0]]
        rates = _quiet(ModelExplainer(model).explain_rates, point)
        graph = _graph(model, point, sites=True)
        assert graph.descriptors == point
        for st in rates.steps:
            node = graph.node(st.index)
            assert float(node.value) == pytest.approx(float(st.rate))
            assert node.data['G_af'] == pytest.approx(st.G_af)
            assert node.data['G_ar'] == pytest.approx(st.G_ar)
            # arrows follow the net rate
            assert node.reverse == (float(st.rate) < 0)
        info = {s['name']: s for s in rates.species}
        for n in graph.species:
            if n.kind == 'adsorbate':
                assert n.value == pytest.approx(info[n.name]['coverage'])
            elif n.kind == 'site':
                assert n.value == pytest.approx(info[n.name[2:]]['coverage'])
            else:
                assert n.value == pytest.approx(info[n.name]['pressure'])
        # gas production is the model's production rate
        production = [v for k, v in model.production_rate_map
                      if [float(x) for x in k] == point][0]
        for n in graph.species:
            if n.kind == 'gas':
                want = float(production[model.gas_names.index(n.name)])
                # CatMAP's production rate is clipped at 0 (consumption)
                assert max(0.0, n.data['production']) == pytest.approx(
                    want, rel=1e-6, abs=1e-30)


def test_reverse_steps_and_listing(refined):
    point = [2.0, -0.5]
    graph = _graph(refined, point)
    reverse = sorted(n.step for n in graph.steps if n.reverse)
    assert reverse == [0, 7, 8]
    # CO_s -> step 0 -> CO_g: CO desorbs from the steps
    assert ('sp:CO_s', 'step:0') in {(e.source, e.target)
                                     for e in graph.edges}
    text = str(graph)
    assert text.startswith('Reaction network at O_s = 2.0, CO_s = -0.5: '
                           '9 steps, 8 species')
    assert '0: *_s + CO_g -> CO_s' in text
    assert '(net reverse)' in text and 'negligible' in text
    assert 'in steps' in text and 'in terraces' in text
    assert 'CO2_g: p = 0.0 bar, produced 5.06e-24 1/s' in text


def test_mechanism(refined):
    point = [2.0, -0.5]
    graph = _graph(refined, point, mechanism='steps')
    assert graph.mechanism == 'steps'
    assert {n.step: n.count for n in graph.steps} == {0: 2, 1: 1, 2: 2}
    assert {n.name for n in graph.species} == \
        {'CO_g', 'O2_g', 'CO2_g', 'CO_s', 'O_s'}
    text = str(graph)
    assert text.startswith("Mechanism 'steps' at")
    assert "steps of mechanism 'steps' (1-based in rxn_mechanisms): " \
        "1 x 2, 2, 3 x 2" in text
    # widths and negligible steps are relative to the whole model
    full = _graph(refined, point)
    assert graph.rate_scale == full.rate_scale
    assert graph._negligible(graph.node(1)) and \
        not graph._negligible(graph.node(0))
    # a list of 1-based steps, negative for reverse; the name is found
    assert _graph(refined, None, mechanism=[4, 4, 5, 6, 7, 7]).mechanism \
        == 'terraces'
    rev = _graph(refined, None, mechanism=[-1, 2])
    assert rev.mechanism == 'steps -1,2'
    assert rev.node(0).reverse and not rev.node(1).reverse
    assert ('step:0', 'sp:CO_g') in {(e.source, e.target)
                                     for e in rev.edges}
    assert '(reverse)' in str(rev)
    for bad in ('nothing', [0], [10], [1.5]):
        with pytest.raises(ValueError):
            _graph(refined, None, mechanism=bad)


def test_hide(gc_work, orr):
    graph = _graph(gc_work[1], GC_POINT, hide=['ele_g', 'H2O_g'])
    assert {n.name for n in graph.species} == {'OH_g', 'H2_g', 'H_s'}
    assert graph.node(0).hidden == {'ele_g': -1, 'H2O_g': -1}
    assert 'consumes ' in graph.to_dot()
    assert 'not drawn: ele_g, H2O_g (listed on their steps)' in str(graph)
    orr_graph = _graph(orr, [0.6, 300.0], hide='pe_g')
    assert 'sp:pe_g' not in orr_graph.nodes
    assert 'consumes pe_g' in orr_graph._step_lines(orr_graph.node(2), True)
    # in a step drawn in reverse, the reactants are released
    reverse = _graph(orr, None, mechanism=[-14], hide='pe_g')
    assert 'releases pe_g' in reverse._step_lines(reverse.node(13), False)
    with pytest.raises(ValueError, match='no species'):
        _graph(gc_work[1], None, hide='nothing_g')


def test_structure_needs_no_run(gc_work, tmp_path):
    for f in ['alkaline_HER_gc.mkm', 'input.txt']:
        shutil.copy(Path(gc_work[0]) / f, tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = ReactionModel(setup_file='alkaline_HER_gc.mkm')
    finally:
        os.chdir(cwd)
    graph = build_mechanism_graph(model)
    assert not graph.has_values
    assert len(graph.steps) == 2
    assert 'structure only' in str(graph)
    with pytest.raises(ValueError, match='What-if'):
        build_mechanism_graph(model, energy_shifts={'H_s': 0.1})


def test_exports(gc_work, refined, tmp_path):
    graph = _graph(refined, [2.0, -0.5])
    dot = graph.to_dot()
    assert dot.startswith('digraph mechanism_graph {')
    assert 'penwidth=' in dot and 'style=dashed' in dot
    assert 'rank=source' in dot and 'rank=sink' in dot
    assert 'label="x 2"' in dot
    assert 'r = ' not in graph.to_dot(values=False)
    mmd = graph.to_mermaid()
    assert mmd.startswith('flowchart TB')
    assert '-.->' in mmd and 'class ' in mmd
    for ext in ('dot', 'mmd'):
        path = graph.render(str(tmp_path / ('g.' + ext)))
        assert open(path).read() == (dot if ext == 'dot' else mmd)
    with pytest.raises(ValueError, match='extension'):
        graph.render(str(tmp_path / 'g'))
    if shutil.which('dot'):
        graph.render(str(tmp_path / 'g.svg'))
        assert '<svg' in open(tmp_path / 'g.svg').read()
        assert not os.path.exists(tmp_path / 'g')
    nx = pytest.importorskip('networkx')
    g = graph.to_networkx()
    assert isinstance(g, nx.DiGraph)
    assert g.nodes['step:2']['reaction'].startswith('CO_s + O_s')
    assert g.edges['sp:O_t', 'step:6']['stoichiometry'] == 1
    assert isinstance(graph, MechanismGraph)


def test_what_if(gc_work):
    base = _graph(gc_work[1], GC_POINT)
    shifted = _graph(gc_work[1], GC_POINT, energy_shifts={'H_s': 0.2})
    assert float(shifted.node(1).value) != float(base.node(1).value)
    assert any(n.startswith('what-if: ') for n in shifted.notes)
    assert any(n.startswith('not at steady state') for n in shifted.notes)


def test_cli(co_log, capsys):
    from catmap import cli
    cwd = os.getcwd()
    os.chdir(co_log)
    try:
        cli.main('explain CO_oxidation.log --mechanism-graph=net.dot')
        captured = capsys.readouterr()
        assert captured.out == ''
        assert 'Saved net.dot (3 steps, 5 species)' in captured.err
        assert 'structure only' in open('net.dot').read()
        cli.main('explain CO_oxidation.log --point=1.0,1.75 '
                 '--mechanism-graph=net.mmd --mechanism=1,3 --sites '
                 '--hide=CO_g')
        text = open('net.mmd').read()
        capsys.readouterr()
        assert 'r = ' in text and 'step 1' not in text
        assert '*_s' in text and 'CO_g' in text and '(CO_g' not in text
        for bad in ['--hide=CO_g --rates --point=1.0,1.75',
                    '--mechanism-graph=net.dot --mechanism=nothing',
                    '--mechanism-graph=net.dot --hide=nothing_g',
                    '--mechanism-graph=net --point=1.0,1.75',
                    '--mechanism-graph=net.dot --shift=O_s=0.1']:
            with pytest.raises(SystemExit):
                cli.main('explain CO_oxidation.log ' + bad)
            capsys.readouterr()
    finally:
        os.chdir(cwd)


def test_create_graph_fixed(refined):
    """MechanismAnalysis.create_graph (catmap graphviz) selects the steps of
    a mechanism 1-based and leaves the model's reactions alone."""
    import copy
    from catmap.analyze.mechanism import MechanismAnalysis
    before = copy.deepcopy(refined.elementary_rxns)
    with contextlib.redirect_stdout(io.StringIO()):
        analysis = MechanismAnalysis(refined)
    analysis.create_graph(exclude_ts=True)
    assert refined.elementary_rxns == before
    source = analysis.create_graph(mechanism='steps').source
    edges = set(re.findall(r'"?([\w-]+)"? -> "?([\w-]+)"?', source))
    assert ('CO_g', 'CO_s') in edges and ('CO_g', 'CO_t') not in edges


def test_docs_page(orr, refined):
    page = (DOCS / 'topics' / 'mechanism_graph.rst').read_text()
    assert (DOCS / '_static' / 'mechanism_graph_ORR.png').exists()
    graph = _graph(orr, [0.6, 300.0], hide='pe_g')
    gas = {n.name: n.data['production'] for n in graph.species
           if n.kind == 'gas'}
    r = {n.step: float(n.value) for n in graph.steps}
    quoted = {
        'O2 consumed': '%.3g' % -gas['O2_g'],
        'H2O produced': '%.3g' % gas['H2O_g'],
        'H2O2 produced': '%.2e' % gas['H2O2_g'],
        'step 3': '%.3g' % r[3],
        'step 9': '%.3g' % r[9],
        'step 6': '%.3g' % r[6],
    }
    assert quoted == {'O2 consumed': '18.6', 'H2O produced': '37.1',
                      'H2O2 produced': '8.54e-07', 'step 3': '18.5',
                      'step 9': '0.0704', 'step 6': '0.00217'}
    for value in quoted.values():
        assert value in page, value
    assert (DOCS / '_static' / 'mechanism_graph_CO.png').exists()
    i = refined.gas_names.index('CO2_g')
    best = max(refined.production_rate_map,
               key=lambda e: float(e[1][i]))[0]
    assert [float(x) for x in best] == [2.0, 1.75]
    full = _graph(refined, best)
    assert '%.3g of the %.3g CO2' % (float(full.node(6).value),
                                     full.node('CO2_g').data['production']) \
        == '28.5 of the 36.1 CO2'
    assert '28.5 of the 36.1 CO2' in page
    listing = str(_graph(refined, best, mechanism='terraces')).splitlines()
    block = page.split('.. code-block:: text')[1].split('\n\n', 1)[1]
    block = block.split('\nStep numbers')[0]
    shown = [line[4:] for line in block.splitlines() if line.strip()]
    assert len(shown) == 14
    for line in shown:
        assert line in listing, line
