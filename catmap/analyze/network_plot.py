"""Matplotlib drawing of a ``MechanismGraph`` (the reaction network).

``plot_mechanism_graph`` (also ``MechanismGraph.plot`` and
``ModelExplainer.plot_mechanism_graph``) draws the network as a figure in
catmap's plot style, without Graphviz:

* gases are boxes (consumed gases at the top, produced gases at the
  bottom), adsorbates rounded boxes filled by their coverage (log scale),
  and every elementary step a small circle with its number;
* each step and its edges are colored and widened by its net rate (log
  scale), arrows follow the net direction, and negligible steps are grey
  and dashed;
* two colorbars give the coverage and rate scales.

The layout is a layered drawing: the network is split into layers from the
consumed gases to the products, long edges are routed through the layers
between their ends, and the order within each layer is chosen to reduce
crossings (Sugiyama et al., IEEE Trans. Syst. Man Cybern. 11, 109 (1981)).
``layered_layout`` gives the positions alone.
"""
import math
import re

__all__ = ['layered_layout', 'plot_mechanism_graph']

# parts of the colormaps used: light enough at the low end to read black
# text on, without the near-white start
RATE_RANGE = (0.25, 1.0)
COVERAGE_RANGE = (0.05, 0.85)


# ------------------------------------------------------------------ layout
def _acyclic(order, edges):
    """Edges with those that close a cycle reversed (depth-first search in
    the given node order), and the set of reversed edges."""
    out = {n: [] for n in order}
    for u, v in edges:
        out[u].append(v)
    state, reversed_ = {}, set()

    def visit(n):
        state[n] = 1
        for m in out[n]:
            if state.get(m) == 1:
                reversed_.add((n, m))
            elif m not in state:
                visit(m)
        state[n] = 2

    indeg = {n: 0 for n in order}
    for u, v in edges:
        indeg[v] += 1
    for n in [n for n in order if indeg[n] == 0] + list(order):
        if n not in state:
            visit(n)
    return [(v, u) if (u, v) in reversed_ else (u, v) for u, v in edges], \
        reversed_


def _crossings(layers, down):
    """Number of edge crossings between consecutive layers."""
    total = 0
    for k in range(len(layers) - 1):
        pos = {n: i for i, n in enumerate(layers[k + 1])}
        pairs = sorted((i, pos[m]) for i, n in enumerate(layers[k])
                       for m in down.get(n, ()) if m in pos)
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                if pairs[a][0] < pairs[b][0] and pairs[a][1] > pairs[b][1]:
                    total += 1
    return total


def layered_layout(nodes, edges, widths=None, sources=(), sinks=(),
                   layer_gap=1.0, node_gap=0.35, sweeps=12):
    """Positions for a layered drawing of a directed graph.

    :param nodes: node ids, in a preferred order (it breaks ties).
    :param edges: (source, target) pairs.
    :param widths: {node: width} in the units of the positions (default 1).
    :param sources: nodes to put in the first layer, ``sinks`` in the last.
    :param layer_gap: distance between layers; ``node_gap`` the smallest
        gap between neighbours in a layer.
    :returns: (positions, routes): positions {node: (x, layer)} with layer
        0, 1, ... from the sources, and routes {(source, target): [(x,
        layer), ...]}, the points a long edge passes through between its
        ends (empty for an edge between neighbouring layers).
    """
    nodes = list(nodes)
    widths = dict(widths or {})
    edges = [(u, v) for u, v in edges if u != v]
    dag, _ = _acyclic(nodes, edges)
    preds = {n: [] for n in nodes}
    for u, v in dag:
        preds[v].append(u)
    # longest path from the sources
    layer = {}

    def depth(n):
        if n not in layer:
            layer[n] = 0 if n in sources else max(
                [depth(p) + 1 for p in preds[n]] or [0])
        return layer[n]
    for n in nodes:
        depth(n)
    # nodes without predecessors sit just above their first successor
    succs = {n: [] for n in nodes}
    for u, v in dag:
        succs[u].append(v)
    for n in nodes:
        if not preds[n] and n not in sources and succs[n]:
            layer[n] = max(0, min(layer[m] for m in succs[n]) - 1)
    last = max(layer.values() or [0])
    if sinks:
        last = max([last] + [layer[s] for s in sinks])
        for s in sinks:
            layer[s] = last if not succs[s] else layer[s]
    # long edges pass through dummy nodes, one per layer in between
    down, chains = {}, {}
    width = dict(widths)
    for (u, v), (a, b) in zip(edges, dag):
        lo, hi = layer[a], layer[b]
        chain = [a]
        for k in range(lo + 1, hi):
            d = ('dummy', u, v, k)
            layer[d] = k
            width[d] = 0.05
            chain.append(d)
        chain.append(b)
        for x, y in zip(chain, chain[1:]):
            down.setdefault(x, []).append(y)
        chains[(u, v)] = chain if (a, b) == (u, v) else chain[::-1]
    up = {}
    for x, ys in down.items():
        for y in ys:
            up.setdefault(y, []).append(x)
    n_layers = max(layer.values()) + 1
    layers = [[] for _ in range(n_layers)]
    for n in nodes + [d for d in layer if d not in set(nodes)]:
        layers[layer[n]].append(n)

    # order within the layers: barycenter sweeps, keeping the best
    def bary(n, other, pos):
        ps = [pos[m] for m in other.get(n, ()) if m in pos]
        return sum(ps) / len(ps) if ps else None

    best = [list(l) for l in layers]
    best_count = _crossings(best, down)
    current = [list(l) for l in layers]
    for sweep in range(sweeps):
        rng = range(1, n_layers) if sweep % 2 == 0 else \
            range(n_layers - 2, -1, -1)
        for k in rng:
            ref = current[k - 1] if sweep % 2 == 0 else current[k + 1]
            pos = {m: i for i, m in enumerate(ref)}
            other = up if sweep % 2 == 0 else down
            old = {m: i for i, m in enumerate(current[k])}
            keys = {}
            for n in current[k]:
                b = bary(n, other, pos)
                keys[n] = (old[n] if b is None else b, old[n])
            current[k].sort(key=lambda n: keys[n])
        count = _crossings(current, down)
        if count < best_count:
            best, best_count = [list(l) for l in current], count
    layers = best

    # x: neighbours' mean, then packed in order with the minimum gaps
    x = {}
    for l in layers:
        pos = 0.0
        for n in l:
            w = width.get(n, 1.0)
            x[n] = pos + w / 2
            pos += w + node_gap
        shift = (pos - node_gap) / 2
        for n in l:
            x[n] -= shift
    neighbours = {}
    for a, bs in down.items():
        for b in bs:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
    for _ in range(40):
        for l in layers:
            want = [sum(x[m] for m in neighbours[n]) / len(neighbours[n])
                    if neighbours.get(n) else x[n] for n in l]
            placed = list(want)
            # push right, then pull left, keeping the order and the gaps
            for i in range(1, len(l)):
                gap = (width.get(l[i - 1], 1.0) + width.get(l[i], 1.0)) / 2 \
                    + node_gap
                placed[i] = max(placed[i], placed[i - 1] + gap)
            for i in range(len(l) - 2, -1, -1):
                gap = (width.get(l[i], 1.0) + width.get(l[i + 1], 1.0)) / 2 \
                    + node_gap
                placed[i] = min(placed[i], placed[i + 1] - gap)
            # the backward pass can only lower; centre on the wanted mean
            offset = (sum(want) - sum(placed)) / len(l) if l else 0
            for n, p in zip(l, placed):
                x[n] = p + offset
    positions = {n: (x[n], layer[n] * layer_gap) for n in nodes}
    routes = {e: [(x[d], layer[d] * layer_gap) for d in chain[1:-1]]
              for e, chain in chains.items()}
    return positions, routes


# ------------------------------------------------------------------ drawing
def _title(graph):
    if not graph.has_values:
        what = 'structure only'
    else:
        parts = []
        labels = graph.descriptor_labels or graph.descriptor_names
        for label, value in zip(labels, graph.descriptors):
            m = re.match(r'^(.*) \[(.*)\]$', label)
            num = '%.3g' % float(value)
            parts.append('%s = %s %s' % (m.group(1), num, m.group(2))
                         if m else '%s = %s' % (label, num))
        what = ', '.join(parts)
    head = ('mechanism %s' % graph.mechanism) if graph.mechanism \
        else 'reaction network'
    return '%s%s, %s' % (head[0].upper(), head[1:], what)


def _smooth(points):
    """Matplotlib path codes for a smooth curve through the points
    (Catmull-Rom spline as cubic Bezier segments)."""
    from matplotlib.path import Path
    if len(points) == 2:
        return points, [Path.MOVETO, Path.LINETO]
    verts, codes = [points[0]], [Path.MOVETO]
    p = [points[0]] + list(points) + [points[-1]]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        verts += [c1, c2, p2]
        codes += [Path.CURVE4] * 3
    return verts, codes


def _clip(path, box_a, box_b):
    """The part of a path outside two boxes (x0, y0, x1, y1), sampled."""
    import numpy as np
    from matplotlib.path import Path
    pts = [path.vertices[0]]
    for segment, _ in path.iter_bezier():
        pts.extend(segment(np.linspace(0, 1, 25)[1:]))
    pts = np.array(pts)

    def inside(p, box):
        return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
    start = 0
    while start < len(pts) - 1 and inside(pts[start], box_a):
        start += 1
    end = len(pts) - 1
    while end > start and inside(pts[end], box_b):
        end -= 1
    pts = pts[max(start - 1, 0):end + 2]
    # cut the first and last segment exactly at the box edges
    for idx, box, step in ((0, box_a, 1), (len(pts) - 1, box_b, -1)):
        if len(pts) < 2:
            break
        a, b = pts[idx], pts[idx + step]
        if inside(a, box) and not inside(b, box):
            lo, hi = 0.0, 1.0
            for _ in range(30):
                mid = (lo + hi) / 2
                if inside(a + (b - a) * mid, box):
                    lo = mid
                else:
                    hi = mid
            pts[idx] = a + (b - a) * hi
    return Path(pts)


def _log_range(values, floor, top=None):
    vals = [math.log10(v) for v in values if v and v > 0]
    hi = math.log10(top) if top else (max(vals) if vals else 0.0)
    lo = max(min(vals) if vals else hi - 1, hi - floor)
    if hi - lo < 1:
        lo = hi - 1
    return lo, hi


def plot_mechanism_graph(graph, ax=None, direction='TB', annotate=None,
                         rate_cmap='OrRd', coverage_cmap='Blues',
                         colorbars=True, title=True, fontsize=None,
                         layout_from=None):
    """Draw a ``MechanismGraph`` with matplotlib.

    :param graph: ``MechanismGraph`` (e.g. ``explainer.mechanism_graph``).
    :param ax: axes to draw on (default: a new figure sized to the graph).
    :param direction: ``'TB'`` (top to bottom, default) or ``'LR'``.
    :param annotate: text next to each step: ``'rate'`` (net rate),
        ``'barrier'`` (G_af, G_ar) or ``'both'``; default none (the
        colors give the rates).
    :param rate_cmap, coverage_cmap: matplotlib colormaps for the net rates
        of the steps and the coverages of the adsorbates.
    :param colorbars: draw the colorbars (with values).
    :param title: a title with the point (or a string).
    :param fontsize: font size of the labels (default: matplotlib's).
    :param layout_from: another ``MechanismGraph`` to take the positions
        from (default: the graph itself). The layout follows the directions
        of the steps, so it changes where a step reverses; graphs of the
        same model drawn with one ``layout_from`` (and the same
        ``annotate``, ``direction`` and ``fontsize``) have every node in
        the same place. It must contain the nodes and edges of the graph,
        in either direction, and can contain more (e.g. the whole network
        for a graph of one mechanism).
    :returns: the axes.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from .labels import text_length

    if direction not in ('TB', 'LR'):
        raise ValueError("direction is 'TB' or 'LR', got %r" % (direction,))
    if annotate not in (None, 'rate', 'barrier', 'both'):
        raise ValueError("annotate is None, 'rate', 'barrier' or 'both', "
                         "got %r" % (annotate,))
    values = graph.has_values
    layout = graph if layout_from is None else layout_from
    _check_layout_from(graph, layout)
    nodes = list(layout.nodes)
    fs = fontsize or matplotlib.rcParams['font.size']
    # layout units are about an inch at 10 pt: a character of a label is
    # ~0.075 in wide, plus the padding of its box
    em = fs / 10.0
    # extent of each node across its layer (width for 'TB', height for
    # 'LR'), and where it is drawn in its slot: a step's notes sit to its
    # right ('TB') or below it ('LR'), so the step moves to the other side.
    # The room for the notes does not depend on their values, so that the
    # positions are the same at every point
    widths, shift = {}, {}
    text_w = {n.id: (0.08 * text_length(n.tex or n.label) + 0.3) * em
              for n in layout.nodes.values()}
    note_lines = 0
    for n in layout.nodes.values():
        shift[n.id] = 0.0
        if n.kind == 'step':
            room = _note_room(layout, n, annotate if values else None)
            note_lines = max(note_lines, len(room))
            if direction == 'TB':
                note = max([0.0] + [0.058 * text_length(t) + 0.12
                                    for t in room]) * em
            else:
                note = 0.15 * len(room) * em
            widths[n.id] = 0.3 * em + note
            shift[n.id] = -note / 2
        else:
            widths[n.id] = text_w[n.id] if direction == 'TB' else 0.32 * em
    notes = {n.id: _step_notes(graph, n, annotate) for n in graph.steps}
    sources, sinks = layout._ends()
    edges = [(e.source, e.target) for e in layout.edges]
    if direction == 'TB':
        gap = 0.72 * em
    else:
        gap = max(text_w[n.id] for n in layout.species) * 0.5 + 0.65 * em \
            if layout.species else 1.0
    slots, routes = layered_layout(nodes, edges, widths, sources=sources,
                                   sinks=sinks, layer_gap=gap,
                                   node_gap=0.3 * em)
    pos = {k: (p[0] + shift[k], p[1]) for k, p in slots.items()}
    if direction == 'TB':
        def xy(p):
            return (p[0], -p[1])
    else:
        def xy(p):
            return (p[1], -p[0])
    points = list(pos.values()) + [p for r in routes.values() for p in r]
    xs = [xy(p)[0] for p in points]
    ys = [xy(p)[1] for p in points]
    if direction == 'TB':
        margin_x = max(widths.values()) * 0.6
        span_y = max(ys) - min(ys) + 0.6 * em
    else:
        margin_x = max(text_w.values()) * 0.6
        span_y = max(ys) - min(ys) + 0.6 * em + \
            0.15 * note_lines * em
    span_x = max(xs) - min(xs) + 2 * margin_x

    # color scales
    top = graph._max_rate() if values else 0
    rate_lo, rate_hi = _log_range(
        [abs(float(n.value)) for n in graph.steps if n.value is not None],
        8, top or None)
    cov = [float(n.value) for n in graph.species
           if n.kind in ('adsorbate', 'site') and n.value is not None]
    cov_lo, cov_hi = _log_range(cov, 10, max(cov) if cov else None)
    rate_norm = matplotlib.colors.Normalize(rate_lo, rate_hi)
    cov_norm = matplotlib.colors.Normalize(cov_lo, cov_hi)
    rate_map = matplotlib.colormaps[rate_cmap]
    cov_map = matplotlib.colormaps[coverage_cmap]

    def rate_color(step):
        if not values or step.value is None:
            return '0.25'
        if graph._negligible(step):
            return '0.75'
        r = abs(float(step.value))
        return rate_map(RATE_RANGE[0] + (RATE_RANGE[1] - RATE_RANGE[0])
                        * rate_norm(math.log10(r)))

    def cov_color(node):
        if not values or node.value is None:
            return '#e8edfb'
        c = float(node.value)
        if c <= 0:
            return cov_map(COVERAGE_RANGE[0])
        f = min(max(cov_norm(math.log10(c)), 0), 1)
        return cov_map(COVERAGE_RANGE[0]
                       + (COVERAGE_RANGE[1] - COVERAGE_RANGE[0]) * f)

    from .style import style_context
    with style_context('default'):
        bars = colorbars and values
        if ax is None:
            # the axes hold the graph at ~1 unit per inch
            top_in = 0.45 if title else 0.1
            bottom_in = 0.75 if bars else 0.1
            w = min(max(span_x, 4.5 if bars else 2.0), 18)
            h = min(span_y, 16) + top_in + bottom_in
            fig = plt.figure(figsize=(w, h))
            ax = fig.add_axes([0, bottom_in / h, 1,
                               1 - (top_in + bottom_in) / h])
        fig = ax.figure
        ax.set_axis_off()
        ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
        ax.set_ylim(min(ys) - (span_y - (max(ys) - min(ys)) - 0.3 * em),
                    max(ys) + 0.3 * em)

        artists = {}
        for n in graph.nodes.values():
            x, y = xy(pos[n.id])
            if n.kind == 'step':
                color = rate_color(n)
                light = sum(matplotlib.colors.to_rgb(color)) > 1.8
                text = ax.text(
                    x, y, str(n.step), ha='center', va='center',
                    fontsize=fs * 0.8, zorder=4,
                    color='0.2' if light else 'white',
                    bbox=dict(boxstyle='circle,pad=0.25', fc=color,
                              ec='0.4' if light else color, lw=0.8,
                              ls='--' if values and graph._negligible(n)
                              else '-'))
            elif n.kind == 'gas':
                text = ax.text(
                    x, y, n.tex or n.label, ha='center', va='center',
                    fontsize=fs, zorder=4,
                    bbox=dict(boxstyle='square,pad=0.4', fc='white',
                              ec='0.2', lw=1.2))
            else:
                fill = cov_color(n)
                dark = sum(matplotlib.colors.to_rgb(fill)) < 1.6
                text = ax.text(
                    x, y, n.tex or n.label, ha='center', va='center',
                    fontsize=fs, zorder=4,
                    color='white' if dark else 'black',
                    bbox=dict(boxstyle='round,pad=0.4', fc=fill, ec='0.35',
                              lw=0.8, ls='--' if n.kind == 'site' else '-'))
            artists[n.id] = text
            if notes.get(n.id):
                below = direction == 'LR'
                ax.annotate('\n'.join(notes[n.id]), (x, y),
                            xytext=(0, -9) if below else (8, 0),
                            textcoords='offset points',
                            ha='center' if below else 'left',
                            va='top' if below else 'center',
                            fontsize=fs * 0.7, color='0.3', zorder=1.5,
                            linespacing=1.15,
                            bbox=dict(boxstyle='round,pad=0.12', fc='white',
                                      ec='none', alpha=0.85))

        # node boxes in data coordinates, for clipping the edges
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        boxes = {}
        for nid, text in artists.items():
            bb = text.get_bbox_patch().get_window_extent(renderer)
            (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0),
                                                (bb.x1, bb.y1)])
            pad = (x1 - x0) * 0.02
            boxes[nid] = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)

        from matplotlib.path import Path
        for e in graph.edges:
            step = graph.nodes['step:%d' % e.step]
            route = routes.get((e.source, e.target))
            if route is None:   # the step is reversed in the layout
                route = routes[(e.target, e.source)][::-1]
            points = [xy(p) for p in
                      [pos[e.source]] + route + [pos[e.target]]]
            verts, codes = _smooth(points)
            path = _clip(Path(verts, codes), boxes[e.source],
                         boxes[e.target])
            if len(path.vertices) < 2:
                continue
            negligible = values and graph._negligible(step)
            lw = 0.9 if not values or step.value is None or negligible \
                else 0.6 + 0.6 * graph._width(step)
            arrow = FancyArrowPatch(
                path=path, arrowstyle='-|>,head_length=%.2f,head_width=%.2f'
                % (0.45 + lw * 0.06, 0.2 + lw * 0.04),
                color=rate_color(step), lw=lw,
                ls='--' if negligible else '-', zorder=2,
                shrinkA=0, shrinkB=0, mutation_scale=8, joinstyle='miter',
                capstyle='butt')
            ax.add_patch(arrow)
            if e.stoichiometry > 1:
                mid = path.vertices[len(path.vertices) // 2]
                ax.text(mid[0], mid[1], r'$\times$%d' % e.stoichiometry,
                        fontsize=fs * 0.75, ha='center', va='center',
                        zorder=3, color='0.25',
                        bbox=dict(boxstyle='round,pad=0.1', fc='white',
                                  ec='none', alpha=0.85))

        if title:
            ax.set_title(title if isinstance(title, str) else _title(graph),
                         fontsize=fs * 1.1)
        if colorbars and values:
            bars = [(rate_lo, rate_hi, rate_map, RATE_RANGE,
                     r'log$_{10}$ |net rate of step| (s$^{-1}$)')]
            if cov:
                bars.append((cov_lo, cov_hi, cov_map, COVERAGE_RANGE,
                             r'log$_{10}$ coverage'))
            width = 0.4 if len(bars) == 2 else 0.5
            for k, (lo, hi, cmap, (a, b), label) in enumerate(bars):
                left = 0.5 - width / 2 if len(bars) == 1 else \
                    0.06 + k * 0.5
                h_in = ax.get_position().height * fig.get_figheight()
                cax = ax.inset_axes([left, -0.2 / h_in, width,
                                     0.11 / h_in])
                sm = matplotlib.cm.ScalarMappable(
                    norm=matplotlib.colors.Normalize(lo, hi),
                    cmap=matplotlib.colors.ListedColormap(
                        cmap([a + (b - a) * i / 255 for i in range(256)])))
                cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
                cb.set_label(label, fontsize=fs * 0.85)
                cb.ax.tick_params(labelsize=fs * 0.75)
                cb.outline.set_linewidth(0.5)
    return ax


def _sci(x):
    """'2.8 x 10^1'-style mathtext for a rate."""
    if x == 0:
        return '0'
    exp = int(math.floor(math.log10(abs(x))))
    if -2 <= exp <= 2:
        return '%.3g' % x
    return r'%.2g$\times$10$^{%d}$' % (x / 10 ** exp, exp)


def _step_notes(graph, n, annotate):
    """Lines of text written next to a step."""
    lines = []
    if annotate in ('rate', 'both') and n.value is not None:
        lines.append(r'%s s$^{-1}$' % _sci(float(n.value)))
    if annotate in ('barrier', 'both') and n.data:
        lines.append(r'G$_{a}$ %.2f / %.2f eV'
                     % (n.data['G_af'], n.data['G_ar']))
    return lines + _hidden_text(graph, n)


def _note_room(graph, n, annotate):
    """Lines as long as any that ``_step_notes`` can write next to a step,
    whatever its rate, barriers and direction."""
    lines = []
    if annotate in ('rate', 'both'):
        lines.append(r'8.8$\times$10$^{-88}$ s$^{-1}$')
    if annotate in ('barrier', 'both'):
        lines.append(r'G$_{a}$ 8.88 / 8.88 eV')
    # '+ ' and the arrow swap when the step reverses; the arrow is longer
    return lines + [t.replace('+ ', r'$\rightarrow$ ', 1)
                    if t.startswith('+ ') else t
                    for t in _hidden_text(graph, n)]


def _check_layout_from(graph, layout):
    """ValueError unless ``layout`` has every node and edge of ``graph``."""
    missing = [n.label for k, n in graph.nodes.items()
               if k not in layout.nodes]
    if not missing:
        linked = {frozenset((e.source, e.target)) for e in layout.edges}
        missing = ['%s - %s' % (e.source, e.target) for e in graph.edges
                   if frozenset((e.source, e.target)) not in linked]
    if missing:
        raise ValueError('layout_from does not contain %s; build it from the '
                         'same model with the same sites and hide options'
                         % ', '.join(missing))


def _hidden_text(graph, node):
    """'+ H$^+$ + e$^-$' / '-> H$_2$O(g)' lines for the hidden species a
    step consumes or releases (in its drawn direction)."""
    lines = []
    for sign, mark in ((-1, '+ '), (1, r'$\rightarrow$ ')):
        names = []
        for sp, c in node.hidden.items():
            c = -c if node.reverse else c
            if c * sign > 0:
                label = graph.hidden_labels.get(sp, sp)
                names.append('%s%s' % ('%d' % abs(c) if abs(c) > 1 else '',
                                       label))
        if names:
            lines.append(mark + ', '.join(names))
    return lines
