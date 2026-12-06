"""Labels for marked points (surfaces in descriptor space) that stay off
their markers, inside the axes and off each other.

Each label is an ordinary annotation offset a few points from its marker,
with a white outline so that it reads on dark map colors. Where it goes
is decided when the figure is drawn, from the final layout: a list of
candidate positions around the marker is tried in order and the first
that stays inside the axes and overlaps neither another label nor a
marker is used (or the least bad one if none is free). Positions near the
right or top edge of the axes try the left or lower side first.

    label_points(ax, xs, ys, names, colors=None, marker_size=6)
"""
from matplotlib.artist import Artist
import matplotlib.patheffects as patheffects

# (direction x, direction y, ha, va); offsets are scaled by the marker size
_CANDIDATES = {
    'NE': (1, 1, 'left', 'bottom'),
    'NW': (-1, 1, 'right', 'bottom'),
    'SE': (1, -1, 'left', 'top'),
    'SW': (-1, -1, 'right', 'top'),
    'E': (1.4, 0, 'left', 'center'),
    'W': (-1.4, 0, 'right', 'center'),
    'N': (0, 1.4, 'center', 'bottom'),
    'S': (0, -1.4, 'center', 'top'),
}
_ORDER = ['NE', 'NW', 'SE', 'SW', 'E', 'W', 'N', 'S']
EDGE_FRACTION = 0.15  # "near the edge" of the axes
LABEL_PADDING = 1.5  # points of space kept around each label


def halo(width=2.5, color='white'):
    return [patheffects.withStroke(linewidth=width, foreground=color)]


def candidate_order(fx, fy):
    """Candidate positions for a point at axes fraction (fx, fy)."""
    order = list(_ORDER)
    flip_x = fx > 1 - EDGE_FRACTION
    flip_y = fy > 1 - EDGE_FRACTION

    def key(name):
        dx, dy = _CANDIDATES[name][:2]
        penalty = 0
        if flip_x and dx > 0:
            penalty += 1
        if flip_y and dy > 0:
            penalty += 1
        return penalty
    return sorted(order, key=key)  # stable: keeps the default order otherwise


class PointLabels(Artist):
    """Places the annotations of one axes' marked points when drawn. It
    draws nothing itself; its zorder is just below that of text, so it runs
    before the annotations are drawn."""

    zorder = 2.95

    def __init__(self, ax):
        Artist.__init__(self)
        self._ax = ax
        self.entries = []  # dicts: annotation, x, y, marker_size, auto
        self.set_animated(False)

    def add(self, annotation, x, y, marker_size, auto=True):
        self.entries.append(dict(annotation=annotation, x=x, y=y,
                                 marker_size=marker_size, auto=auto))

    def get_window_extent(self, renderer=None):
        from matplotlib.transforms import Bbox
        return Bbox.null()  # take no part in tight_layout / tight bbox

    def draw(self, renderer):
        if not self.get_visible():
            return
        self.place(renderer)
        self.stale = False

    def place(self, renderer):
        ax = self._ax
        to_px = renderer.points_to_pixels
        ax_box = ax.get_window_extent(renderer)
        markers = []
        for e in self.entries:
            px, py = ax.transData.transform((e['x'], e['y']))
            r = to_px(e['marker_size'])/2.
            markers.append((px - r, py - r, px + r, py + r))
        placed = []
        pad = to_px(LABEL_PADDING)

        for i, e in enumerate(self.entries):
            ann = e['annotation']
            if not ann.get_visible():
                continue
            if not e['auto']:
                placed.append(_grow(_box(ann, renderer), pad))
                continue
            px, py = ax.transData.transform((e['x'], e['y']))
            fx = (px - ax_box.x0)/max(ax_box.width, 1)
            fy = (py - ax_box.y0)/max(ax_box.height, 1)
            gap = e['marker_size']/2. + 2  # points
            best = None
            for name in candidate_order(fx, fy):
                dx, dy, ha, va = _CANDIDATES[name]
                ann.xyann = (dx*gap, dy*gap)
                ann.set_horizontalalignment(ha)
                ann.set_verticalalignment(va)
                box = _grow(_box(ann, renderer), pad)
                others = placed + [m for j, m in enumerate(markers) if j != i]
                score = (_outside(box, ax_box)*10 +
                         sum(_overlap(box, o) for o in others))
                if best is None or score < best[0]:
                    best = (score, name, box)
                if score == 0:
                    break
            dx, dy, ha, va = _CANDIDATES[best[1]]
            ann.xyann = (dx*gap, dy*gap)
            ann.set_horizontalalignment(ha)
            ann.set_verticalalignment(va)
            placed.append(best[2])


def _box(ann, renderer):
    b = ann.get_window_extent(renderer)
    return (b.x0, b.y0, b.x1, b.y1)


def _grow(box, d):
    return (box[0] - d, box[1] - d, box[2] + d, box[3] + d)


def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w*h if w > 0 and h > 0 else 0.


def _outside(box, ax_box):
    """Area of box outside the axes."""
    area = (box[2] - box[0])*(box[3] - box[1])
    inside = _overlap(box, (ax_box.x0, ax_box.y0, ax_box.x1, ax_box.y1))
    return area - inside


def _get_point_labels(ax):
    pl = getattr(ax, '_catmap_point_labels', None)
    if pl is None:
        pl = PointLabels(ax)
        ax.add_artist(pl)
        ax._catmap_point_labels = pl
    return pl


def label_point(ax, x, y, text, marker_size=6, **kwargs):
    """Annotate one marked point; returns the annotation. Give `xytext`
    (with `textcoords`) to fix its position yourself."""
    auto = 'xytext' not in kwargs
    kwargs.setdefault('path_effects', halo())
    if auto:
        kwargs['xytext'] = (marker_size/2. + 2,)*2
        kwargs['textcoords'] = 'offset points'
        kwargs.setdefault('ha', 'left')
        kwargs.setdefault('va', 'bottom')
    ann = ax.annotate(text, (x, y), **kwargs)
    _get_point_labels(ax).add(ann, x, y, marker_size, auto=auto)
    return ann


def label_points(ax, xs, ys, texts, colors=None, marker_size=6, **kwargs):
    """Annotate several marked points; returns the annotations."""
    out = []
    for k, (x, y, t) in enumerate(zip(xs, ys, texts)):
        kw = dict(kwargs)
        if colors is not None:
            kw.setdefault('color', colors[k])
        out.append(label_point(ax, x, y, t, marker_size=marker_size, **kw))
    return out
