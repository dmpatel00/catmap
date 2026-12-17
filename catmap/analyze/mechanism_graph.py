"""Reaction network graph of a CatMAP model.

``MechanismGraph`` shows the elementary steps of a model as a network: the
gases and adsorbates are nodes, every step is a node of its own, and the
edges go from the reactants of a step to the step and from the step to its
products (``x 2`` for two of a species). It is built by
``ModelExplainer.mechanism_graph`` or ``build_mechanism_graph``.

At a descriptor point the graph carries the steady state: the coverage of
every adsorbate, the pressure and net production of every gas, and the net
rate and forward/reverse barriers of every step. Arrows then follow the net
direction of each step, and the line width follows its net rate on a log
scale, so the main pathways stand out. Steps whose net rate is negligible
next to the fastest step are drawn grey and dashed.

``mechanism`` limits the graph to one entry of ``rxn_mechanisms`` (or a
list of 1-based steps, negative for a step run in reverse), as for
``ModelExplainer.energy_path``.

Example::

    graph = ModelExplainer(model).mechanism_graph([-1.0, 300.0])
    print(graph)                 # text listing of the steps and species
    graph.render('network.svg')  # needs the Graphviz "dot" program
"""
import math
from collections import Counter
from dataclasses import dataclass, field

from .labels import descriptor_label, species_label
from .rate_graph import _num, save_graph

__all__ = ['MechanismGraph', 'MechanismNode', 'MechanismEdge',
           'build_mechanism_graph']

#: Steps whose absolute net rate is below this fraction of the fastest
#: step's are drawn as negligible.
NEGLIGIBLE = 1e-8
#: Decades of net rate between the widest and the thinnest drawn edge.
WIDTH_DECADES = 8
#: r_reverse/r_forward (in the net direction) above which a step is noted
#: as near equilibrium.
NEAR_EQUILIBRIUM = 0.99


@dataclass
class MechanismNode:
    """A species or an elementary step.

    ``kind`` is ``gas``, ``adsorbate``, ``site`` or ``step``. Species nodes
    have ``name``; step nodes have ``step`` (0-based, as in
    ``explain_rates``), ``reaction`` and ``transition_state``. At a point,
    ``value`` is the coverage (adsorbates, free sites) or pressure (gases,
    bar) of a species, or the net rate of a step (1/s per site); ``data``
    holds the rest (``production`` of gases; ``G_af``, ``G_ar``,
    ``rate_forward``, ``rate_reverse`` of steps). ``hidden`` maps the
    species of a step left out of the drawing (``hide``) to their net
    stoichiometry (negative for consumed).
    """
    id: str
    kind: str
    label: str
    name: str = None
    step: int = None
    reaction: str = ''
    transition_state: str = None
    value: object = None
    data: dict = field(default_factory=dict)
    mechanisms: list = field(default_factory=list)
    count: int = 1          # times the step is used in the mechanism
    reverse: bool = False   # drawn from products to reactants
    hidden: dict = field(default_factory=dict)   # hidden species: net
    #: matplotlib (mathtext) label for plots, e.g. 'CO$_{2}$(g)', 'O*'
    tex: str = ''


@dataclass
class MechanismEdge:
    """A reactant (``source`` species to step) or a product (step to
    ``target`` species) of a step, ``stoichiometry`` times. Edges are
    stored in the direction of the drawing: reversed for a step whose
    net rate (or mechanism direction) is from its products to its
    reactants."""
    source: str
    target: str
    stoichiometry: int = 1
    step: int = None

    @property
    def label(self):
        return 'x %d' % self.stoichiometry if self.stoichiometry > 1 else ''


@dataclass
class MechanismGraph:
    """Reaction network of a model, optionally with the steady state at
    one point (``descriptors``)."""
    nodes: dict
    edges: list
    descriptor_names: list
    descriptors: list = None
    mechanism: str = None
    notes: list = field(default_factory=list)
    #: absolute net rate of the fastest step of the whole model (1/s), the
    #: reference for line widths and negligible steps
    rate_scale: float = None
    #: matplotlib labels of the descriptors, for plot titles
    descriptor_labels: list = None
    #: matplotlib labels of the hidden species (``hide``)
    hidden_labels: dict = field(default_factory=dict)

    @property
    def has_values(self):
        return self.descriptors is not None

    def node(self, ref):
        """A node by id (``'step:0'``, ``'sp:CO_s'``), species name or
        step index."""
        if isinstance(ref, int) and not isinstance(ref, bool):
            ref = 'step:%d' % ref
        for key in (ref, 'sp:%s' % ref):
            if key in self.nodes:
                return self.nodes[key]
        raise KeyError('No node %r in the graph' % (ref,))

    @property
    def steps(self):
        return [n for n in self.nodes.values() if n.kind == 'step']

    @property
    def species(self):
        return [n for n in self.nodes.values() if n.kind != 'step']

    # ----------------------------------------------------------- text
    def _point_text(self):
        if self.descriptors is None:
            return 'structure only (no point)'
        return ', '.join('%s = %s' % (n, _num(v)) for n, v in
                         zip(self.descriptor_names, self.descriptors))

    def _title(self):
        what = ('Mechanism %r' % self.mechanism) if self.mechanism \
            else 'Reaction network'
        return '%s at %s' % (what, self._point_text())

    def _max_rate(self):
        if self.rate_scale is not None:
            return self.rate_scale
        rates = [abs(float(n.value)) for n in self.steps
                 if n.value is not None]
        return max(rates) if rates else 0.0

    @staticmethod
    def _hidden_lines(n):
        lines = []
        for verb, sign in (('consumes', -1), ('releases', 1)):
            names = ['%s%s' % ('%d ' % abs(c) if abs(c) > 1 else '', sp)
                     for sp, c in n.hidden.items()
                     if c * sign * (-1 if n.reverse else 1) > 0]
            if names:
                lines.append('%s %s' % (verb, ', '.join(names)))
        return lines

    def _negligible(self, node):
        if node.kind != 'step' or node.value is None:
            return False
        top = self._max_rate()
        return top == 0 or abs(float(node.value)) <= NEGLIGIBLE * top

    def _near_equilibrium(self, node):
        d = node.data
        if 'rate_forward' not in d:
            return False
        fwd, rev = abs(float(d['rate_forward'])), abs(float(d['rate_reverse']))
        big, small = max(fwd, rev), min(fwd, rev)
        return big > 0 and small / big >= NEAR_EQUILIBRIUM

    def _step_lines(self, n, values):
        head = 'step %d' % n.step
        if n.count > 1:
            head += ' (x %d)' % n.count
        lines = [head]
        if n.transition_state:
            lines.append('via ' + n.transition_state)
        lines += self._hidden_lines(n)
        if values and n.value is not None:
            r = float(n.value)
            lines.append('r = %s 1/s' % _num(r))
            lines.append('G_af = %.3f, G_ar = %.3f eV'
                         % (n.data['G_af'], n.data['G_ar']))
            if self._negligible(n):
                lines.append('negligible')
            elif self._near_equilibrium(n):
                lines.append('near equilibrium')
        elif n.reverse:
            lines.append('reverse')
        return lines

    def _species_lines(self, n, values):
        lines = [n.label]
        if not values or n.value is None:
            return lines
        if n.kind == 'gas':
            lines.append('p = %s bar' % _num(n.value))
            prod = n.data.get('production')
            if prod:
                lines.append('%s %s 1/s' % ('produced' if prod > 0
                                            else 'consumed', _num(abs(prod))))
        elif n.kind == 'site':
            lines.append('free = %s' % _num(n.value))
        else:
            lines.append('theta = %s' % _num(n.value))
        return lines

    def __str__(self):
        lines = ['%s: %d steps, %d species'
                 % (self._title(), len(self.steps), len(self.species))]
        lines += ['  * ' + n for n in self.notes]
        lines += ['', 'Steps']
        for n in self.steps:
            text = '  %d: %s' % (n.step, n.reaction)
            if n.count > 1:
                text += '  (x %d)' % n.count
            if n.reverse and not self.has_values:
                text += '  (reverse)'
            lines.append(text)
            if self.has_values and n.value is not None:
                extra = ''
                if self._negligible(n):
                    extra = ', negligible'
                elif self._near_equilibrium(n):
                    extra = ', near equilibrium'
                lines.append('      r = %s 1/s%s, G_af = %.3f eV, '
                             'G_ar = %.3f eV%s'
                             % (_num(n.value), ' (net reverse)'
                                if float(n.value) < 0 else '',
                                n.data['G_af'], n.data['G_ar'], extra))
            if n.mechanisms and not self.mechanism:
                lines.append('      in ' + ', '.join(n.mechanisms))
        lines += ['', 'Species']
        for n in self.species:
            text = ', '.join(self._species_lines(n, self.has_values))
            lines.append('  ' + text.replace(', ', ': ', 1))
        return '\n'.join(lines)

    # ----------------------------------------------------------- export
    def _short_ids(self):
        return {nid: 'n%d' % i for i, nid in enumerate(self.nodes)}

    def _width(self, step_node):
        top = self._max_rate()
        if step_node.value is None or top == 0 or \
                self._negligible(step_node):
            return 1.0
        frac = 1 + math.log10(abs(float(step_node.value)) / top) \
            / WIDTH_DECADES
        return round(1.0 + 4.0 * max(frac, 0.0), 2)

    def _ends(self):
        """Gases that only enter (sources) or only leave (sinks) the
        drawn network."""
        into, out = set(), set()
        for e in self.edges:
            if self.nodes[e.source].kind == 'gas':
                into.add(e.source)
            if self.nodes[e.target].kind == 'gas':
                out.add(e.target)
        return sorted(into - out), sorted(out - into)

    _DOT_STYLE = {
        'gas': 'shape=box, style="rounded,filled", fillcolor="#dcf1e2", '
               'penwidth=1.4',
        'adsorbate': 'shape=ellipse, style=filled, fillcolor="#e8edfb"',
        'site': 'shape=ellipse, style="filled,dashed", fillcolor="#ffffff"',
        'step': 'shape=box, style="filled", fillcolor="#fff1d9", '
                'fontsize=9',
    }

    def to_dot(self, values=None, rankdir='TB'):
        """Graphviz DOT text.

        :param values: show the values at the point (default: if the graph
            has them).
        :param rankdir: ``TB`` (top to bottom, default) or ``LR``.
        """
        values = self.has_values if values is None else values
        ids = self._short_ids()

        def q(text):
            return '"%s"' % text.replace('\\', '\\\\').replace('"', '\\"')

        out = ['digraph mechanism_graph {',
               '  rankdir=%s; labelloc=t; label=%s; fontname="Helvetica";'
               % (rankdir, q(self._title())),
               '  node [fontname="Helvetica", fontsize=11, '
               'color="#555555"];',
               '  edge [fontname="Helvetica", fontsize=9, color="#555555", '
               'fontcolor="#444444", arrowsize=0.7];']
        for n in self.nodes.values():
            lines = (self._step_lines(n, values) if n.kind == 'step'
                     else self._species_lines(n, values))
            style = self._DOT_STYLE[n.kind]
            if values and self._negligible(n):
                style += ', color="#aaaaaa", fontcolor="#888888", ' \
                         'fillcolor="#f6f6f6"'
            out.append('  %s [label=%s, %s];'
                       % (ids[n.id], q('\n'.join(lines)).replace('\n', '\\n'),
                          style))
        sources, sinks = self._ends()
        if sources:
            out.append('  { rank=source; %s; }'
                       % '; '.join(ids[s] for s in sources))
        if sinks:
            out.append('  { rank=sink; %s; }'
                       % '; '.join(ids[s] for s in sinks))
        for e in self.edges:
            step = self.nodes['step:%d' % e.step]
            attrs = []
            if e.label:
                attrs.append('label=%s' % q(e.label))
            if values and step.value is not None:
                if self._negligible(step):
                    attrs.append('style=dashed, color="#aaaaaa"')
                else:
                    attrs.append('penwidth=%s' % self._width(step))
            out.append('  %s -> %s%s;' % (
                ids[e.source], ids[e.target],
                ' [%s]' % ', '.join(attrs) if attrs else ''))
        out.append('}')
        return '\n'.join(out) + '\n'

    def to_mermaid(self, values=None, direction='TB'):
        """Mermaid flowchart text (renders on GitHub and with
        sphinxcontrib-mermaid)."""
        values = self.has_values if values is None else values
        ids = self._short_ids()

        def q(text):
            return '"%s"' % text.replace('"', '#quot;')

        out = ['flowchart %s' % direction]
        for n in self.nodes.values():
            lines = (self._step_lines(n, values) if n.kind == 'step'
                     else self._species_lines(n, values))
            shape = {'gas': '(%s)', 'adsorbate': '([%s])', 'site': '([%s])',
                     'step': '[%s]'}[n.kind]
            out.append('  %s%s' % (ids[n.id], shape % q('<br/>'.join(lines))))
        for e in self.edges:
            step = self.nodes['step:%d' % e.step]
            arrow = '-.->' if values and self._negligible(step) else '-->'
            label = '|%s|' % q(e.label) if e.label else ''
            out.append('  %s %s%s %s' % (ids[e.source], arrow, label,
                                         ids[e.target]))
        out += ['  classDef gas fill:#dcf1e2,stroke:#333333',
                '  classDef adsorbate fill:#e8edfb,stroke:#555555',
                '  classDef site fill:#ffffff,stroke:#555555,'
                'stroke-dasharray:4 3',
                '  classDef step fill:#fff1d9,stroke:#555555']
        groups = {}
        for n in self.nodes.values():
            groups.setdefault(n.kind, []).append(ids[n.id])
        for cls, members in groups.items():
            out.append('  class %s %s' % (','.join(members), cls))
        return '\n'.join(out) + '\n'

    def to_networkx(self):
        """A ``networkx.DiGraph`` with the node and edge fields as
        attributes (needs networkx)."""
        try:
            import networkx as nx
        except ImportError as e:   # pragma: no cover
            raise ImportError('MechanismGraph.to_networkx needs networkx '
                              '(pip install networkx)') from e
        from dataclasses import asdict
        g = nx.DiGraph(point=self.descriptors,
                       descriptor_names=self.descriptor_names,
                       mechanism=self.mechanism)
        for n in self.nodes.values():
            attrs = asdict(n)
            attrs.pop('id')
            g.add_node(n.id, **attrs)
        for e in self.edges:
            g.add_edge(e.source, e.target, stoichiometry=e.stoichiometry,
                       step=e.step)
        return g

    def plot(self, ax=None, **kwargs):
        """Draw the graph with matplotlib (no Graphviz needed); see
        ``catmap.analyze.network_plot.plot_mechanism_graph`` for the
        options. Returns the axes."""
        from .network_plot import plot_mechanism_graph
        return plot_mechanism_graph(self, ax=ax, **kwargs)

    def render(self, filename, values=None):
        """Save the graph; the format follows the file extension, as for
        ``RateGraph.render`` (.dot, .mmd, or .svg/.png/.pdf with the
        Graphviz ``dot`` program).

        :returns: the file name.
        """
        return save_graph(self, filename, values=values)


# ---------------------------------------------------------------- builder
def _mechanism_steps(model, mechanism):
    """(name, {0-based step: (count, reverse)}) for a mechanism argument."""
    n = len(model.elementary_rxns)
    mechanisms = getattr(model, 'rxn_mechanisms', None) or {}
    if mechanism is None:
        return None, {i: (1, False) for i in range(n)}
    if isinstance(mechanism, str):
        if mechanism not in mechanisms:
            raise ValueError('No mechanism %r; the model defines %s'
                             % (mechanism, list(mechanisms) or 'none'))
        name, steps = mechanism, list(mechanisms[mechanism])
    else:
        steps = list(mechanism)
        name = {tuple(v): k for k, v in mechanisms.items()}.get(
            tuple(steps), 'steps %s' % ','.join(str(s) for s in steps))
    for st in steps:
        if isinstance(st, bool) or not isinstance(st, int) or st == 0 \
                or abs(st) > n:
            raise ValueError('Steps are 1-based (negative for reverse) and '
                             'between 1 and %d, got %r' % (n, st))
    used = {}
    for st in steps:
        i = abs(st) - 1
        count, signs = used.get(i, (0, set()))
        signs.add(st < 0)
        used[i] = (count + 1, signs)
    return name, {i: (count, signs == {True})
                  for i, (count, signs) in sorted(used.items())}


def _species_kind(model, name):
    if name.startswith('*_') or name in (model.site_names or []):
        return 'site'
    if name in (model.gas_names or []):
        return 'gas'
    if name in (getattr(model, 'transition_state_names', None) or []):
        return 'transition_state'
    return 'adsorbate'


def _rxn_text(model, rxn):
    def name(sp):
        return '*_' + sp if sp in (model.site_names or []) else sp
    parts = [' + '.join(name(sp) for sp in state) for state in rxn]
    return ' -> '.join(parts) if len(parts) == 2 else \
        '%s <-> %s -> %s' % tuple(parts)


def build_mechanism_graph(model, explainer=None, descriptors=None,
                          mechanism=None, sites=False, hide=(), **what_if):
    """See ``ModelExplainer.mechanism_graph``. The structure (without
    ``descriptors``) needs only the model's reactions, not a solved
    model or an explainer."""
    name, used = _mechanism_steps(model, mechanism)
    hide = [hide] if isinstance(hide, str) else list(hide or ())
    known = {sp for rxn in model.elementary_rxns for state in rxn
             for sp in state}
    unknown = [sp for sp in hide if sp not in known]
    if unknown:
        raise ValueError('hide: no species %s in the reactions'
                         % ', '.join(unknown))
    if descriptors is None and what_if:
        raise ValueError('What-if options need a descriptor point.')
    rates = None
    if descriptors is not None:
        if explainer is None:
            from .explain import ModelExplainer
            explainer = ModelExplainer(model)
        point = [float(x) for x in descriptors]
        if len(point) != len(model.descriptor_names):
            raise ValueError('The point needs %d values (%s)' % (
                len(model.descriptor_names),
                ', '.join(model.descriptor_names)))
        rates = explainer.explain_rates(point, **what_if)

    membership = {}
    mechanisms = getattr(model, 'rxn_mechanisms', None) or {}
    for mname, msteps in mechanisms.items():
        for st in msteps:
            membership.setdefault(abs(st) - 1, [])
            if mname not in membership[abs(st) - 1]:
                membership[abs(st) - 1].append(mname)

    nodes, edges, notes = {}, [], []
    hidden_sites = set()

    def species_node(sp):
        kind = _species_kind(model, sp)
        if kind == 'site' and not sites:
            hidden_sites.add(sp)
            return None
        if kind == 'site' and not sp.startswith('*_'):
            sp = '*_' + sp   # as in the reaction text
        nid = 'sp:%s' % sp
        if nid not in nodes:
            nodes[nid] = MechanismNode(nid, kind, sp, name=sp,
                                       tex=species_label(sp, model))
        return nid

    for i, (count, reverse) in used.items():
        rxn = model.elementary_rxns[i]
        IS, FS = Counter(rxn[0]), Counter(rxn[-1])
        ts = [s for s in rxn[1] if _species_kind(model, s) ==
              'transition_state'] if len(rxn) == 3 else []
        step = MechanismNode('step:%d' % i, 'step', 'step %d' % i, step=i,
                             reaction=_rxn_text(model, rxn),
                             transition_state=' + '.join(ts) or None,
                             mechanisms=membership.get(i, []), count=count,
                             reverse=reverse)
        if rates is not None:
            r = rates.steps[i]
            step.value = r.rate
            step.reverse = float(r.rate) < 0
            step.data = dict(G_af=float(r.G_af), G_ar=float(r.G_ar),
                             G_IS=float(r.G_IS), G_FS=float(r.G_FS),
                             rate_forward=r.rate_forward,
                             rate_reverse=r.rate_reverse)
        nodes[step.id] = step
        for sp in sorted(set(IS) | set(FS), key=lambda s: (
                s not in IS, list(rxn[0] + rxn[-1]).index(s))):
            net = FS[sp] - IS[sp]
            if net == 0:
                continue   # spectator, on both sides
            if sp in hide:
                step.hidden[sp] = net
                continue
            nid = species_node(sp)
            if nid is None:
                continue
            # reactants point into the step, products out of it; both
            # flip for a step drawn in reverse
            into_step = (net < 0) != step.reverse
            ends = (nid, step.id) if into_step else (step.id, nid)
            edges.append(MechanismEdge(*ends, abs(net), i))

    # species in the order of the model: gases, adsorbates, sites
    order = {'gas': 0, 'adsorbate': 1, 'site': 2}
    species = sorted((n for n in nodes.values() if n.kind != 'step'),
                     key=lambda n: order[n.kind])
    steps = [n for n in nodes.values() if n.kind == 'step']
    nodes = {n.id: n for n in species + steps}

    rate_scale = None
    if rates is not None:
        info = {s['name']: s for s in rates.species}
        for n in species:
            key = n.name[2:] if n.kind == 'site' and n.name.startswith('*_') \
                else n.name
            s = info.get(key)
            if s is None:
                continue
            n.value = s.get('pressure') if n.kind == 'gas' \
                else s.get('coverage')
            if n.kind == 'gas':
                n.data['production'] = float(sum(
                    (r[-1].count(n.name) - r[0].count(n.name)) * float(st.rate)
                    for r, st in zip(model.elementary_rxns, rates.steps)))
        notes += ['what-if: ' + t for t in rates.notes]
        rate_scale = max([abs(float(st.rate)) for st in rates.steps]
                         or [0.0])
        if not rates.is_steady_state:
            notes.append('not at steady state: max |dtheta/dt| = %s 1/s'
                         % _num(rates.steady_state_residual))
        notes.append('arrows follow the net rate of each step; line width '
                     'follows |r| over %d decades below the fastest step'
                     % WIDTH_DECADES)
    if name and rates is not None:
        notes.append('gas production is that of the whole model')
    if name:
        notes.append('steps of mechanism %r (1-based in rxn_mechanisms): %s'
                     % (name, ', '.join(
                         '%d%s' % (i + 1, ' x %d' % c if c > 1 else '')
                         for i, (c, _) in used.items())))
    if hide:
        notes.append('not drawn: %s (listed on their steps)'
                     % ', '.join(hide))
    if hidden_sites:
        notes.append('free sites (%s) are not shown'
                     % ', '.join(sorted(hidden_sites)))
    return MechanismGraph(
        nodes=nodes, edges=edges,
        descriptor_names=list(model.descriptor_names),
        descriptors=None if rates is None else rates.descriptors,
        mechanism=name, notes=notes,
        rate_scale=None if rates is None else rate_scale,
        descriptor_labels=[descriptor_label(d, model)
                           for d in model.descriptor_names],
        hidden_labels={sp: species_label(sp, model) for sp in hide})
