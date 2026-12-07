"""Plot style for catmap figures.

The settings apply only while catmap draws (and saves) a figure: the
plot() methods of VectorMap, MatrixMap, MechanismAnalysis and
ScalingAnalysis run inside ``style_context(self.plot_style)``, so global
matplotlib settings are left alone. Settings given explicitly to a plot
(label_args, title_size, ...) still take precedence.

plot_style is one of

- 'default': consistent font sizes, upright math text, editable fonts in
  PDF/PS files, 300 dpi and a tight bounding box when saving;
- 'paper': as 'default' with small fonts and thin lines for a journal
  column;
- 'talk': as 'default' with large fonts and thick lines;
- a dict of matplotlib rc settings applied on top of 'default';
- None: matplotlib's own settings.

The colors catmap chooses itself (surfaces, diagram lines, single-map
regions) come from PALETTE whatever the style; the style only also sets
it as the default color cycle.
"""
import colorsys
import contextlib
import functools

import matplotlib
from cycler import cycler
import matplotlib.pyplot as plt
from matplotlib.collections import Collection
from matplotlib.font_manager import FontProperties

# Okabe & Ito (2008), readable with color vision deficiencies, with the
# yellow moved to the end (hard to see on white), then colors from Paul
# Tol's colorblind-friendly "muted" scheme so that up to 12 surfaces or
# lines get different colors before the list repeats.
OKABE_ITO = ['#E69F00', '#56B4E9', '#009E73', '#0072B2', '#D55E00',
             '#CC79A7', '#000000', '#F0E442']
PALETTE = OKABE_ITO + ['#332288', '#882255', '#999933', '#44AA99']


def get_colors(n_colors, palette=None):
    """n_colors colors of the catmap palette (repeating if needed)."""
    palette = list(palette or PALETTE)
    return [palette[i % len(palette)] for i in range(max(int(n_colors), 0))]


def text_color(color, max_lightness=0.4):
    """A color for text drawn in the color of a marker or line: the same
    hue, darkened if needed so that it reads on white (yellow -> olive)."""
    r, g, b = matplotlib.colors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, min(l, max_lightness), s)


_BASE = {
    # text
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'mathtext.default': 'regular',  # upright, like the chemical labels
    # lines and markers
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
    'axes.linewidth': 0.8,
    # files
    'pdf.fonttype': 42,  # TrueType: text stays editable
    'ps.fonttype': 42,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',  # nothing outside the axes is cut off
    # colors of anything drawn without an explicit color
    'axes.prop_cycle': cycler(color=PALETTE),
}

STYLES = {
    'default': {},
    'paper': {
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'lines.linewidth': 1.0, 'lines.markersize': 4, 'axes.linewidth': 0.6,
    },
    'talk': {
        'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
        'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
        'lines.linewidth': 2.5, 'lines.markersize': 8, 'axes.linewidth': 1.2,
    },
}


def rc_settings(style):
    """matplotlib rc settings for a plot_style (None: no settings)."""
    if style is None or style is False:
        return None
    rc = dict(_BASE)
    if isinstance(style, dict):
        rc.update(style)
    elif style in STYLES:
        rc.update(STYLES[style])
    else:
        raise ValueError('Unknown plot_style %r; use one of %s, a dict of rc '
                         'settings or None' % (style, sorted(STYLES)))
    return rc


def style_context(style):
    rc = rc_settings(style)
    if rc is None:
        return contextlib.nullcontext()
    return matplotlib.rc_context(rc)


def styled(method):
    """Run a plot() method inside the context of self.plot_style."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with style_context(self.plot_style):
            return method(self, *args, **kwargs)
    return wrapper


def font_points(size):
    """A font size in points; also for 'large' etc. or rc names."""
    if isinstance(size, str) and size in matplotlib.rcParams:
        size = matplotlib.rcParams[size]
    return FontProperties(size=size).get_size_in_points()


def light_grid(ax):
    ax.grid(True, which='major', color='0.85', linewidth=0.6)
    ax.set_axisbelow(True)


def open_frame(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def fill_contour_gaps(contour_set):
    """Draw the edges of filled contours in their face color: PDF viewers
    otherwise show thin white lines between the color bands."""
    collections = ([contour_set] if isinstance(contour_set, Collection)
                   else getattr(contour_set, 'collections', []))
    for c in collections:
        c.set_edgecolor('face')
        c.set_linewidth(0.1)
