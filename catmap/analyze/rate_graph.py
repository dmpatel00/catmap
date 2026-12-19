"""Dependency graph of a CatMAP rate calculation.

``RateGraph`` is the network of equations that takes a model from its
inputs (descriptors, temperature, electronic energies) to the free
energies, the initial, transition and final state energies of each step,
the barriers, rate constants, rates and turnover frequencies. It is built
by ``ModelExplainer.rate_graph``:

* inputs to free energies from the scaler and the record of the
  thermodynamic corrections (``ThermoCorrections._correction_components``);
* free energies to rates from the compiled ``rate_constants`` and
  ``elementary_rates`` functions, so the edges are what the solver runs;
* rates to turnover frequencies as in ``explain_tof``.

The steady-state coverages depend on every rate, and every rate depends on
the coverages. They are one node, ``theta``, whose edges are marked as
``feedback``; ``RateGraph.upstream`` stops there, so the inputs of one rate
do not grow to the whole model.

Example::

    graph = ModelExplainer(model).rate_graph([-1.0, 300.0], gas='H2_g')
    print(graph)                 # text listing, stage by stage
    graph.to_mermaid()           # flowchart text (GitHub, Sphinx)
    graph.to_dot()               # Graphviz input
    graph.render('h2.svg')       # needs the Graphviz "dot" program
"""
import os
import re
from collections import Counter
from dataclasses import dataclass, field

__all__ = ['RateGraph', 'GraphNode', 'GraphEdge', 'STAGES']

#: Stage (column) names, in order from inputs to turnover frequencies.
STAGES = ['inputs', 'electronic energy', 'free energy', 'interactions',
          'state energy', 'barrier', 'rate constant', 'rate', 'TOF']

# settings that become input nodes of their own when a correction mode reads
# them; other settings a mode reads are listed in the node's equation
_CONDITIONS = ('temperature', 'voltage', 'pH', 'pressure', 'logPressure')

_SPECIES_REF = re.compile(r'\bG\(([^()]+)\)')


@dataclass
class GraphNode:
    """One quantity of the rate calculation.

    ``kind`` is one of ``descriptor``, ``setting``, ``electronic_energy``,
    ``free_energy``, ``interaction``, ``state``, ``barrier``,
    ``rate_constant``, ``rate``, ``tof`` or ``solver``. ``value`` is its
    value at the graph's point (eV for energies, 1/s for rate constants,
    rates and TOFs), or None for a structure-only graph.
    """
    id: str
    kind: str
    label: str
    stage: int
    value: object = None
    unit: str = ''
    equation: str = ''
    source: str = ''
    species: str = None
    step: int = None


@dataclass
class GraphEdge:
    """``source`` is used to compute ``target``.

    ``label`` names the operation (a correction mode, ``sum``, ``x 2``,
    ``max``, ...). ``feedback`` edges go to or from the steady-state
    coverages. ``implicit`` edges are those from the temperature to every
    rate constant: drawings leave them out unless ``all_edges=True`` and
    note on the temperature node that every kf and kr uses it.
    ``partial`` edges carry only a correction of the source, not its free
    energy: a transition state without vibrational frequencies gets the
    average of the thermal corrections of its initial and final state
    adsorbates. They are drawn dotted, and ``upstream`` does not follow
    them (the electronic energy of the source does not reach the target).
    """
    source: str
    target: str
    label: str = ''
    feedback: bool = False
    implicit: bool = False
    partial: bool = False


def _num(x):
    """3 significant figures; mpmath numbers beyond the float range too."""
    try:
        import mpmath
        if isinstance(x, mpmath.mpf) and x != 0 and \
                not 1e-300 < abs(x) < 1e300:
            return mpmath.nstr(x, 3)
    except ImportError:   # pragma: no cover
        pass
    x = float(x)
    if x != 0 and not 1e-3 <= abs(x) < 1e3:
        return '%.2e' % x
    text = '%.3g' % x
    return text if ('.' in text or 'e' in text or 'n' in text) \
        else text + '.0'


def _value_text(node):
    if node.value is None:
        return ''
    if isinstance(node.value, str):
        return node.value
    if node.unit == 'eV':
        return '%.3f eV' % float(node.value)
    return ('%s %s' % (_num(node.value), node.unit)).strip()


@dataclass
class RateGraph:
    """Dependency graph from the model inputs to the rates and TOFs.

    ``nodes`` maps node ids to ``GraphNode`` in stage order; ``edges`` is a
    list of ``GraphEdge``. ``descriptors`` is the point the values belong
    to (None for a structure-only graph).
    """
    nodes: dict
    edges: list
    descriptor_names: list
    descriptors: list = None
    notes: list = field(default_factory=list)

    @property
    def has_values(self):
        return self.descriptors is not None

    # ----------------------------------------------------------- queries
    def node(self, ref):
        """A node by id (``'r:0'``, ``'G:H_s'``) or by label (``'G(H_s)'``)."""
        if ref in self.nodes:
            return self.nodes[ref]
        for n in self.nodes.values():
            if n.label == ref:
                return n
        raise KeyError('No node %r in the graph' % (ref,))

    def inputs(self, ref):
        """Edges into a node."""
        nid = self.node(ref).id
        return [e for e in self.edges if e.target == nid]

    def upstream(self, *refs):
        """Ids of the given nodes and everything they are computed from.

        The search does not continue past the coverages (``theta``) unless
        ``theta`` is one of ``refs``: they depend on every rate.
        """
        start = [self.node(r).id for r in refs]
        seen, stack = set(start), list(start)
        parents = {}
        for e in self.edges:
            parents.setdefault(e.target, []).append((e.source, e.partial))
        while stack:
            nid = stack.pop()
            if nid == 'theta' and nid not in start:
                continue
            for p, partial in parents.get(nid, []):
                if partial:
                    continue
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def subgraph(self, ids):
        """A new RateGraph with only the given node ids."""
        ids = set(ids)
        return RateGraph(
            nodes={k: v for k, v in self.nodes.items() if k in ids},
            edges=[e for e in self.edges
                   if e.source in ids and e.target in ids],
            descriptor_names=self.descriptor_names,
            descriptors=self.descriptors, notes=list(self.notes))

    def focus(self, *refs):
        """The subgraph of the given nodes and their ``upstream`` nodes."""
        return self.subgraph(self.upstream(*refs))

    # ----------------------------------------------------------- text
    def _point_text(self):
        if self.descriptors is None:
            return 'structure only (no point)'
        return ', '.join('%s = %s' % (n, _num(v)) for n, v in
                         zip(self.descriptor_names, self.descriptors))

    def _label(self, node, values, note=''):
        text = _value_text(node) if values else ''
        lines = [node.label] + ([text] if text else [])
        return tuple(lines + ([note] if note else []))

    def _drawn(self, all_edges):
        """Edges to draw, and a note for nodes whose implicit edges are
        left out."""
        if all_edges:
            return list(self.edges), {}
        notes = {}
        for e in self.edges:
            if e.implicit:
                notes[e.source] = 'used by every kf, kr'
        return [e for e in self.edges if not e.implicit], notes

    def __str__(self):
        lines = ['Rate graph at %s: %d nodes, %d edges'
                 % (self._point_text(), len(self.nodes), len(self.edges))]
        lines += ['  * ' + n for n in self.notes]
        sections = [(name[0].upper() + name[1:],
                     [n for n in self.nodes.values()
                      if n.stage == stage and n.kind != 'solver'])
                    for stage, name in enumerate(STAGES)]
        sections.append(('Steady state', [n for n in self.nodes.values()
                                          if n.kind == 'solver']))
        for title, nodes in sections:
            if not nodes:
                continue
            lines += ['', title]
            for n in nodes:
                head = n.label
                if self.has_values and n.value is not None:
                    head += ' = ' + _value_text(n)
                ins = ['%s%s' % (self.nodes[e.source].label,
                                 ' [%s]' % e.label if e.label else '')
                       for e in self.inputs(n.id)]
                lines.append('  %s' % head)
                if ins:
                    lines.append('      <- ' + ', '.join(ins))
        return '\n'.join(lines)

    # ----------------------------------------------------------- export
    def _short_ids(self):
        return {nid: 'n%d' % i for i, nid in enumerate(self.nodes)}

    _DOT_STYLE = {
        'descriptor': 'fillcolor="#ffffff", penwidth=1.6',
        'setting': 'fillcolor="#ffffff"',
        'electronic_energy': 'fillcolor="#f3f3f3"',
        'free_energy': 'fillcolor="#e8edfb"',
        'interaction': 'fillcolor="#fbe3ea"',
        'state': 'fillcolor="#e8edfb"',
        'barrier': 'fillcolor="#e8edfb"',
        'rate_constant': 'fillcolor="#fff1d9"',
        'rate': 'fillcolor="#fff1d9"',
        'tof': 'fillcolor="#dcf1e2", penwidth=1.6',
        'solver': 'fillcolor="#fbe3ea", style="rounded,filled,dashed"',
    }

    def to_dot(self, values=None, rankdir='LR', all_edges=False):
        """Graphviz DOT text, one rank per stage.

        :param values: show the values at the point (default: if the graph
            has them).
        :param all_edges: also draw the edges from the temperature to every
            rate constant (``implicit`` edges).
        """
        values = self.has_values if values is None else values
        ids = self._short_ids()
        edges, notes = self._drawn(all_edges)

        def q(text):
            return '"%s"' % text.replace('\\', '\\\\').replace('"', '\\"')

        title = 'Rate graph at %s' % self._point_text()
        out = ['digraph rate_graph {',
               '  rankdir=%s; labelloc=t; label=%s; fontname="Helvetica";'
               % (rankdir, q(title)),
               '  node [shape=box, style="rounded,filled", '
               'fontname="Helvetica", fontsize=11, color="#555555"];',
               '  edge [fontname="Helvetica", fontsize=9, color="#777777", '
               'fontcolor="#444444"];']
        for n in self.nodes.values():
            label = '\\n'.join(
                t.replace('\\', '\\\\').replace('"', '\\"')
                for t in self._label(n, values, notes.get(n.id, '')))
            out.append('  %s [label="%s", %s];'
                       % (ids[n.id], label, self._DOT_STYLE.get(n.kind, '')))
        for stage in range(len(STAGES)):
            members = [ids[n.id] for n in self.nodes.values()
                       if n.stage == stage and n.kind != 'solver']
            if members:
                out.append('  { rank=same; %s; }' % '; '.join(members))
        for e in edges:
            attrs = []
            if e.label:
                attrs.append('label=%s' % q(e.label))
            if e.feedback:
                attrs.append('style=dashed')
                if e.target == 'theta':
                    attrs.append('constraint=false')
            if e.partial:
                attrs.append('style=dotted')
            out.append('  %s -> %s%s;' % (
                ids[e.source], ids[e.target],
                ' [%s]' % ', '.join(attrs) if attrs else ''))
        out.append('}')
        return '\n'.join(out) + '\n'

    _MERMAID_CLASS = {
        'descriptor': 'input', 'setting': 'input',
        'electronic_energy': 'energy', 'free_energy': 'energy',
        'interaction': 'interaction', 'state': 'energy', 'barrier': 'energy',
        'rate_constant': 'kinetic', 'rate': 'kinetic', 'tof': 'tof',
        'solver': 'solver'}

    def to_mermaid(self, values=None, direction='LR', all_edges=False):
        """Mermaid flowchart text (renders on GitHub and with
        sphinxcontrib-mermaid).

        :param values: show the values at the point (default: if the graph
            has them).
        :param all_edges: also draw the edges from the temperature to every
            rate constant (``implicit`` edges).
        """
        values = self.has_values if values is None else values
        ids = self._short_ids()
        edges, notes = self._drawn(all_edges)

        def q(text):
            return '"%s"' % text.replace('"', '#quot;')

        out = ['flowchart %s' % direction]
        for n in self.nodes.values():
            label = q('<br/>'.join(self._label(n, values,
                                               notes.get(n.id, ''))))
            shape = '([%s])' if n.kind == 'solver' else '[%s]'
            out.append('  %s%s' % (ids[n.id], shape % label))
        for e in edges:
            arrow = '-.->' if e.feedback or e.partial else '-->'
            label = '|%s|' % q(e.label) if e.label else ''
            out.append('  %s %s%s %s' % (ids[e.source], arrow, label,
                                         ids[e.target]))
        out += [
            '  classDef input fill:#ffffff,stroke:#333333,stroke-width:2px',
            '  classDef energy fill:#e8edfb,stroke:#555555',
            '  classDef interaction fill:#fbe3ea,stroke:#555555',
            '  classDef kinetic fill:#fff1d9,stroke:#555555',
            '  classDef tof fill:#dcf1e2,stroke:#333333,stroke-width:2px',
            '  classDef solver fill:#fbe3ea,stroke:#333333,'
            'stroke-dasharray:4 3']
        groups = {}
        for n in self.nodes.values():
            groups.setdefault(self._MERMAID_CLASS.get(n.kind, 'energy'),
                              []).append(ids[n.id])
        for cls, members in groups.items():
            out.append('  class %s %s' % (','.join(members), cls))
        return '\n'.join(out) + '\n'

    def to_networkx(self):
        """A ``networkx.DiGraph`` with the node and edge fields as
        attributes (needs networkx)."""
        try:
            import networkx as nx
        except ImportError as e:   # pragma: no cover
            raise ImportError('RateGraph.to_networkx needs networkx '
                              '(pip install networkx)') from e
        from dataclasses import asdict
        g = nx.DiGraph(point=self.descriptors,
                       descriptor_names=self.descriptor_names)
        for n in self.nodes.values():
            attrs = asdict(n)
            attrs.pop('id')
            g.add_node(n.id, **attrs)
        for e in self.edges:
            g.add_edge(e.source, e.target, label=e.label, feedback=e.feedback,
                       implicit=e.implicit, partial=e.partial)
        return g

    def render(self, filename, values=None, all_edges=False):
        """Save the graph; the format follows the file extension.

        ``.dot``/``.gv``: DOT text. ``.mmd``/``.mermaid``: Mermaid text.
        Any other extension (``.svg``, ``.png``, ``.pdf``, ...) is drawn
        by Graphviz, which needs the ``dot`` program installed.
        ``values`` and ``all_edges`` are as for ``to_dot``.

        :returns: the file name.
        """
        return save_graph(self, filename, values=values, all_edges=all_edges)


def save_graph(graph, filename, **kwargs):
    """Save ``graph`` (with ``to_dot`` and ``to_mermaid`` methods taking
    ``kwargs``) in the format of the file extension; see
    ``RateGraph.render``."""
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    if ext in ('dot', 'gv'):
        text = graph.to_dot(**kwargs)
    elif ext in ('mmd', 'mermaid'):
        text = graph.to_mermaid(**kwargs)
    elif not ext:
        raise ValueError('Give the file an extension (.svg, .png, .pdf, '
                         '.dot or .mmd) to choose the format.')
    else:
        return render_dot(graph.to_dot(**kwargs), filename, ext)
    with open(filename, 'w') as f:
        f.write(text)
    return filename


def render_dot(dot_text, filename, fmt):
    """Draw DOT text into ``filename`` with the Graphviz ``dot`` program."""
    hint = ('Save a .dot or .mmd file instead, or install Graphviz '
            '(https://graphviz.org/download/).')
    try:
        import graphviz
    except ImportError as e:
        raise RuntimeError('Drawing a .%s file needs the graphviz Python '
                           'package. %s' % (fmt, hint)) from e
    try:
        graphviz.Source(dot_text).render(outfile=filename, format=fmt,
                                         cleanup=True)
    except graphviz.ExecutableNotFound as e:
        raise RuntimeError('Drawing a .%s file needs the Graphviz "dot" '
                           'program, which was not found. %s'
                           % (fmt, hint)) from e
    # graphviz also writes the DOT source next to the output
    source = os.path.splitext(filename)[0]
    if os.path.isfile(source) and source != filename:
        os.remove(source)
    return filename


# ---------------------------------------------------------------- builder
class _Builder:
    def __init__(self, explainer, descriptors, values, sites=False):
        self.explainer = explainer
        self.values = values
        self.sites = sites
        self.hidden_sites = []
        self.model = explainer.model
        self.nodes = {}
        self.edges = []
        self.notes = []
        self.descriptors = descriptors

    def add(self, nid, kind, label, stage, **kw):
        if nid not in self.nodes:
            self.nodes[nid] = GraphNode(nid, kind, label, stage, **kw)
        return self.nodes[nid]

    def link(self, source, target, label='', feedback=False, implicit=False,
             partial=False):
        for e in self.edges:
            if (e.source, e.target) == (source, target):
                if label and label not in e.label.split('; '):
                    e.label = '; '.join(x for x in (e.label, label) if x)
                # a full dependency includes the partial one
                e.partial = e.partial and partial
                return
        self.edges.append(GraphEdge(source, target, label, feedback,
                                    implicit, partial))

    # ------------------------------------------------------------ inputs
    def inputs(self):
        model = self.model
        for i, name in enumerate(model.descriptor_names):
            self.add('D:' + name, 'descriptor', name, 0,
                     value=self.descriptors[i],
                     unit=_UNITS.get(name, ''),
                     equation='descriptor', source='descriptor point')
        if 'temperature' not in model.descriptor_names:
            self.add('S:temperature', 'setting', 'temperature', 0,
                     value=float(model.temperature), unit='K',
                     equation='setting', source='setup file')

    def condition_node(self, name):
        """The input node of a descriptor or condition setting, created
        when first needed; None for other settings."""
        if name in self.model.descriptor_names:
            return 'D:' + name
        if name == 'temperature':
            return 'S:temperature'
        return None

    @property
    def T(self):
        return self.condition_node('temperature')

    # ----------------------------------------------- energies (scaler)
    def energies(self, corrections, rates):
        model = self.model
        scaler = type(model.scaler).__name__
        G_rates = {s['name']: s for s in rates.species}
        coeffs = self._linear_coefficients()
        for sp in corrections.species:
            if sp.G is None or sp.name not in G_rates:
                continue
            name = sp.name
            if sp.kind == 'site' and not self.sites and \
                    float(G_rates[name]['G']) == 0 and float(sp.E) == 0:
                # an empty site of zero energy adds nothing
                self.hidden_sites.append(name)
                continue
            e_node = self.add('E:' + name, 'electronic_energy',
                              'E(%s)' % name, 1, value=sp.E, unit='eV',
                              species=name)
            if name in model.descriptor_names:
                e_node.equation = 'the descriptor %s' % name
                e_node.source = scaler
                self.link('D:' + name, e_node.id, '=')
            elif name in coeffs:
                row = coeffs[name]
                terms = ['%s*%s' % (_num(c), d) for d, c in
                         zip(model.descriptor_names, row) if c]
                if row[-1] or not terms:
                    terms.append(_num(row[-1]))
                e_node.equation = ' + '.join(terms).replace('+ -', '- ')
                e_node.source = '%s coefficient matrix' % scaler
                for d, c in zip(model.descriptor_names, row):
                    if c:
                        self.link('D:' + d, e_node.id, 'x %s' % _num(c))
            else:
                e_node.equation = 'formation energy'
                e_node.source = 'input file'
            self.free_energy(sp, G_rates[name])

    def _linear_coefficients(self):
        """{species: [c_1, ..., c_n, constant]} of a linear scaler."""
        scaler = self.model.scaler
        matrix = getattr(scaler, 'coefficient_matrix', None)
        if type(scaler).__name__ != 'GeneralizedLinearScaler' or \
                matrix is None:
            return {}
        names = self.model.adsorbate_names + \
            self.model.transition_state_names
        out = {}
        for name, row in zip(names, matrix):
            if getattr(scaler, 'avoid_scaling', False):
                continue
            out[name] = [float(c) for c in row]
        return out

    def free_energy(self, sp, rate_entry):
        """G node of one species: E plus its correction stages (and a
        what-if shift), with the inputs each stage reads."""
        name = sp.name
        G = rate_entry['G0'] if rate_entry.get('G0') is not None \
            else rate_entry['G']
        value = {}
        for t in sp.terms:
            if not t.superseded:
                value[t.mode] = value.get(t.mode, 0.0) + t.value
        # the stages that apply to this species, also those that change
        # nothing at this point (e.g. a potential-dependent correction at
        # its reference potential), after the last that replaced the value
        modes = []
        for comp in getattr(self.model, '_correction_components', None) \
                or []:
            change = comp['changes'].get(name)
            if change is None and name not in comp.get('touched', ()):
                continue
            if change is not None and change['replaced']:
                modes = []
            if comp['mode'] not in modes:
                modes.append(comp['mode'])
        modes += [m for m in value if m not in modes]   # 'unattributed'
        g_node = self.add('G:' + name, 'free_energy', 'G(%s)' % name, 2,
                          value=G, unit='eV', species=name,
                          source='explain_corrections')
        self.link('E:' + name, g_node.id)
        parts, labels, others = ['E'], [], {}
        for mode in modes:
            v = value.get(mode, 0.0)
            averaged = self._averaged_from(mode, sp)
            text = '%s (%+.3f)' % (mode, v) if self.values else mode
            if averaged is not None:
                IS, FS = averaged
                text = text.rstrip(')') + '; ' if self.values \
                    else text + ' ('
                text += 'average of the IS (%s) and FS (%s) corrections)' % (
                    ' + '.join(IS) or 'none', ' + '.join(FS) or 'none')
                for dep in dict.fromkeys(IS + FS):
                    self.link('G:' + dep, g_node.id, 'avg. %s' % mode,
                              partial=True)
            parts.append(text)
            reads, species = self._mode_inputs(mode, name)
            for setting in reads:
                src = self.condition_node(setting)
                if src is not None:
                    self.link(src, g_node.id)
                elif setting in _CONDITIONS:
                    setting_value = getattr(self.model, setting, None)
                    if setting_value is not None:
                        others[setting] = setting_value
            for dep in species:
                self.link('G:' + dep, g_node.id)
            if abs(v) > 1e-12 or reads or species:
                labels.append('%s %+.3f' % (mode, v) if self.values
                              else mode)
        shift = float(G) - float(sp.G)
        if abs(shift) > 1e-12:
            parts.append('what-if shift (%+.3f)' % shift)
            labels.append('shift %+.3f' % shift)
        g_node.equation = ' + '.join(parts)
        if others:
            g_node.equation += '   (reads %s)' % ', '.join(
                '%s = %s' % (k, _num(v)) for k, v in others.items())
        for e in self.edges:
            if (e.source, e.target) == ('E:' + name, g_node.id):
                e.label = '; '.join(labels)

    def _averaged_from(self, mode, sp):
        """(IS, FS): the adsorbates whose thermal corrections the
        transition state ``sp`` averages in ``mode``, as
        ThermoCorrections.average_transition_state does (the initial and
        final state of the first step with this transition state, without
        sites and gases); None if the mode does not average for it."""
        from .explain import _THERMAL_TS_AVERAGING
        model = self.model
        name = sp.name
        if sp.kind != 'transition state' or \
                mode not in _THERMAL_TS_AVERAGING or \
                model.frequency_dict.get(name) or \
                name in (getattr(model, 'echem_transition_state_names', None)
                         or []):
            return None
        def adsorbates(state):
            return [s for s in state
                    if s not in model.site_names and not s.endswith('_g')]
        for rxn in model.elementary_rxns:
            if len(rxn) == 3 and name in rxn[1]:
                return adsorbates(rxn[0]), adsorbates(rxn[-1])
        return None

    def _mode_inputs(self, mode, species):
        """(settings, species) the correction mode reads for a species."""
        model = self.model
        params = self.explainer._mode_parameters(mode)
        reads = [p for p in params if p in _CONDITIONS]
        deps = []
        if mode == 'hydrogen_electrode':
            # G(H+ + e-) = 1/2 G(H2_g) [- kB*T*ln(10)*pH on the SHE scale]
            # G(OH- - e-) = G(H2O_g) - G(H+ + e-)
            deps = ['H2_g']
            if species == model.get_hydroxide_species():
                deps.append('H2O_g')
            if getattr(model, 'potential_reference_scale', 'SHE') == 'SHE':
                reads += ['temperature', 'pH']
        elif mode == 'double_layer_henry':
            deps = [species.split('_')[0] + '_g']
            reads += ['temperature']
        elif mode == 'generate_echem_TS_energies':
            try:
                step = int(species.split('_')[0].split('-')[1])
                rxn = model.elementary_rxns[step]
                deps = [s for s in rxn[0] + rxn[-1]
                        if s not in model.site_names]
            except (ValueError, IndexError):
                pass
        deps = [d for d in dict.fromkeys(deps) if d != species]
        return list(dict.fromkeys(reads)), deps

    # ------------------------------------------------------ interactions
    def interactions(self, rates, params):
        """G' nodes of the surface species whose free energy depends on the
        coverages; returns {species: node id used in the rate equations}."""
        model = self.model
        used = {}
        surface = model.index_map()['surface_species']
        n = len(surface)
        matrix = None
        if self.explainer._has_interactions() and len(params) >= n + n * n:
            matrix = [params[n + i * n: n + (i + 1) * n] for i in range(n)]
        for i, name in enumerate(surface):
            used[name] = 'G:' + name
            if matrix is None or not any(float(x) for x in matrix[i]):
                continue
            entry = rates.species[i]
            delta = float(entry['G']) - float(entry['G0'])
            node = self.add(
                'Gi:' + name, 'interaction', "G'(%s)" % name, 3,
                value=entry['G'], unit='eV', species=name,
                equation='G(%s) + interaction energy at the coverages '
                         '(%s, %s)' % (
                             name, model.adsorbate_interaction_model,
                             getattr(model, 'interaction_response_function',
                                     None) or 'linear'),
                source='explain_rates (compiled rate_constants)')
            self.link('G:' + name, node.id, 'interactions %+.3f' % delta
                      if self.values else 'interactions')
            self.link('theta', node.id, 'coverages', feedback=True)
            used[name] = node.id
        return used

    # ---------------------------------------------------- steps and rates
    def steps(self, rates, used):
        model = self.model
        idx = model.index_map()
        prefactors = idx['prefactor']
        for step in rates.steps:
            eq, i = step.equations, step.index
            ids = {}
            for key, expr, value in (('IS', eq.G_IS, step.G_IS),
                                     ('TS', eq.G_TS, step.G_TS),
                                     ('FS', eq.G_FS, step.G_FS)):
                nid = '%s:%d' % (key, i)
                ids[key] = nid
                self.add(nid, 'state', 'G_%s[%d]' % (key, i), 4,
                         value=value, unit='eV', step=i, equation=expr,
                         source='compiled rate_constants')
            for key, expr in (('IS', eq.G_IS), ('FS', eq.G_FS),
                              ('TS', eq.G_TS)):
                for sp, count in Counter(_SPECIES_REF.findall(expr)).items():
                    src = used.get(sp, 'G:' + sp)
                    self.link(src, ids[key],
                              'x %d' % count if count > 1 else '')
                if key == 'TS' and not eq.has_TS:
                    self.link(ids['IS'], ids['TS'], 'max')
                    self.link(ids['FS'], ids['TS'], 'max')
            af = self.add('Gaf:%d' % i, 'barrier', 'G_af[%d]' % i, 5,
                          value=step.G_af, unit='eV', step=i,
                          equation='max(G_IS, G_TS, G_FS) - G_IS',
                          source='compiled rate_constants')
            ar = self.add('Gar:%d' % i, 'barrier', 'G_ar[%d]' % i, 5,
                          value=step.G_ar, unit='eV', step=i,
                          equation='max(G_IS, G_TS, G_FS) - G_FS',
                          source='compiled rate_constants')
            for barrier, own in ((af, 'IS'), (ar, 'FS')):
                for key in ('IS', 'TS', 'FS'):
                    self.link(ids[key], barrier.id,
                              '- G_%s' % own if key == own else 'max')
            prefactor = prefactors[i] if i < len(prefactors) else 'kB*T/h'
            for d, barrier, sym in (('f', af, 'G_af'), ('r', ar, 'G_ar')):
                k = self.add('k%s:%d' % (d, i), 'rate_constant',
                             'k%s[%d]' % (d, i), 6,
                             value=getattr(step, 'k' + d), unit='1/s',
                             step=i, source='compiled rate_constants',
                             equation='%s * exp(-%s/(kB*T))'
                                      % (prefactor, sym))
                self.link(barrier.id, k.id, 'exp(-G/kBT)')
                self.link(self.T, k.id, 'kB*T', implicit=True)
            r = self.add('r:%d' % i, 'rate', 'r[%d]' % i, 7,
                         value=step.rate, unit='1/s', step=i,
                         equation=eq.rate,
                         source='compiled elementary_rates')
            if self.values:
                r.equation += '   (= %s - %s)' % (_num(step.rate_forward),
                                                  _num(step.rate_reverse))
            self.link('kf:%d' % i, r.id, 'forward')
            self.link('kr:%d' % i, r.id, 'reverse')
            if 'theta(' in eq.rate:
                self.link('theta', r.id, 'coverages', feedback=True)
            if 'p(' in eq.rate:
                for d in ('pressure', 'logPressure'):
                    if d in model.descriptor_names:
                        self.link('D:' + d, r.id, 'pressures')
            self.link(r.id, 'theta', 'd theta/dt = 0', feedback=True)

    def solver(self, rates):
        theta = [s for s in rates.species
                 if s.get('coverage') is not None]
        shown = ', '.join('theta(%s) = %s' % (
            s['name'] if s['kind'] != 'site' else '*_' + s['name'],
            _num(s['coverage'])) for s in theta)
        value = shown if len(theta) <= 3 else \
            '%d coverages' % len(theta)
        self.nodes['theta'] = GraphNode(
            'theta', 'solver', 'coverages (steady state)', 4,
            value=value, equation='d theta/dt = 0 for every adsorbate: '
            + shown, source='steady-state solver (coverage map)')

    def tofs(self, tof):
        for g in tof.gases:
            if not g.terms:
                continue
            node = self.add('TOF:' + g.name, 'tof', 'TOF(%s)' % g.name, 8,
                            value=g.tof, unit='1/s', species=g.name,
                            equation=g.equation, source='explain_tof')
            for t in g.terms:
                self.link('r:%d' % t.step, node.id,
                          '%sr' % ('+' if t.sign > 0 else '-'))

    def graph(self):
        # stage order, keeping the order of creation within a stage
        order = sorted(self.nodes.values(), key=lambda n: n.stage)
        nodes = {n.id: n for n in order}
        edges = [e for e in self.edges
                 if e.source in nodes and e.target in nodes]
        return RateGraph(nodes=nodes, edges=edges,
                         descriptor_names=list(self.model.descriptor_names),
                         descriptors=self.descriptors, notes=self.notes)


_UNITS = {'temperature': 'K', 'voltage': 'V', 'pressure': 'bar'}


def build_rate_graph(explainer, descriptors=None, step=None, gas=None,
                     sites=False, **what_if):
    """See ``ModelExplainer.rate_graph``."""
    model = explainer.model
    explainer._ensure_ready()
    values = descriptors is not None
    if descriptors is None and what_if:
        raise ValueError('What-if options need a descriptor point.')
    if descriptors is None:
        solved = getattr(model, 'coverage_map', None) or []
        if not solved:
            raise ValueError('The model has no solved points; pass a '
                             'descriptor point.')
        point = [float(x) for x in solved[0][0]]
    else:
        point = [float(x) for x in descriptors]
        if len(point) != len(model.descriptor_names):
            raise ValueError('The point needs %d values (%s)' % (
                len(model.descriptor_names),
                ', '.join(model.descriptor_names)))
    tof = explainer.explain_tof(point, **what_if)
    rates = tof.rates
    corrections = explainer.explain_corrections(point)
    params = list(model.scaler.get_rxn_parameters(point))
    b = _Builder(explainer, point, values, sites=sites)
    b.inputs()
    b.energies(corrections, rates)
    used = b.interactions(rates, params)
    b.steps(rates, used)
    b.solver(rates)
    b.tofs(tof)
    b.notes += ['what-if: ' + n for n in rates.notes]
    if b.hidden_sites:
        b.notes.append('energies of the empty sites (%s) are 0 and not '
                       'shown' % ', '.join(b.hidden_sites))
    if not values:
        b.descriptors = None
        for n in b.nodes.values():
            n.value = None
            n.equation = re.sub(r'\s+\(=.*\)$', '', n.equation)
        b.notes.append('structure of the model at its first solved point '
                       '(%s)' % ', '.join(_num(x) for x in point))
    graph = b.graph()
    targets = []
    for i in _as_list(step):
        if not 0 <= int(i) < len(model.elementary_rxns):
            raise ValueError('step %r: steps are numbered 0 to %d, as in '
                             'explain_rates' % (i, len(model.elementary_rxns)
                                                - 1))
        targets.append('r:%d' % int(i))
    for name in _as_list(gas):
        if 'TOF:' + name not in graph.nodes:
            raise ValueError('%r is not a gas of any elementary step; gases: '
                             '%s' % (name, ', '.join(
                                 n.species for n in graph.nodes.values()
                                 if n.kind == 'tof')))
        targets.append('TOF:' + name)
    if targets:
        graph = graph.focus(*targets)
    return graph


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return list(x)
    return [x]
