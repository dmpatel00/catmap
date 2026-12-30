import catmap
from catmap import ReactionModelWrapper
from catmap.model import ReactionModel as RM
from catmap import griddata
from copy import copy
try:
    from scipy.stats import norm
except:
    norm = None
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

plt = catmap.plt
pickle = catmap.pickle
np = catmap.np
spline = catmap.spline
mtransforms = catmap.mtransforms

basic_colors = [[0,0,0],[0,0,1],[0.1,1,0.1],[1,0,0],[0,1,1],[1,0.5,0],[1,0.9,0],
                [1,0,1],[0,0.5,0.5],[0.5,0.25,0.15],[0.5,0.5,0.5]]
               #black,blue,green,red,cyan,orange,yellow,magenta,turquoise,brown,gray

new_colors=['C'+str(i) for i in range(10)]

def get_colors(n_colors,version='new'):
    """
    Get n colors: from the catmap palette (Okabe-Ito based, readable
    with color vision deficiencies; see catmap.analyze.style), from
    matplotlib's color cycle ('mpl') or the original basic_colors ('old').

    :param n_colors: Number of colors
    :type n_colors: int
    """
    if version=='old':
        if n_colors <len(basic_colors):
            return basic_colors[0:n_colors]
        else:
            longlist= basic_colors*n_colors
            return longlist[0:n_colors]
    elif version=='mpl':
        if n_colors <len(new_colors):
            return new_colors[0:n_colors]
        else:
            longlist= new_colors*n_colors
            return longlist[0:n_colors]
    else:
        return palette_colors(n_colors)

from .labels import text_length, species_label
from .point_labels import label_point
from .style import (styled, font_points, light_grid, open_frame,
                    fill_contour_gaps, text_color,
                    get_colors as palette_colors)


COLORMAPS = ('viridis', 'cividis', 'YlGnBu_r', 'turbo')  # suggested choices


def get_colormap(colormap):
    """A matplotlib colormap from a name or a colormap (None: viridis)."""
    if colormap is None:
        colormap = 'viridis'
    if isinstance(colormap, str):
        import matplotlib
        try:
            return matplotlib.colormaps[colormap]
        except KeyError:
            raise ValueError('Unknown colormap %r; e.g. one of %s'
                             % (colormap, ', '.join(COLORMAPS)))
    return colormap


def grid_shape(n_panels, n_columns=None):
    """(rows, columns) for n_panels subplots. With n_columns given, that
    many columns; otherwise the grid with the fewest empty slots among
    ceil(sqrt(n)) and ceil(sqrt(n)) + 1 columns (the squarer one on a tie),
    e.g. 3 -> 1x3, 5 -> 2x3, 7 -> 2x4, 14 -> 3x5."""
    n_panels = max(int(n_panels), 1)
    if n_columns:
        cols = max(1, min(int(n_columns), n_panels))
        return int(np.ceil(n_panels/float(cols))), cols
    base = int(np.ceil(np.sqrt(n_panels)))
    best = None
    for cols in (base, base + 1):
        cols = min(cols, n_panels)
        rows = int(np.ceil(n_panels/float(cols)))
        empty = rows*cols - n_panels
        if best is None or empty < best[0]:
            best = (empty, rows, cols)
    return best[1], best[2]


def log_colorbar_ticks(min_val, max_val, n_ticks):
    """Integer exponents between min_val and max_val, at multiples of a
    round step (1, 2, 5, 10, 20, ...) chosen so that there are at most
    about n_ticks of them, e.g. -25, -20, ..., 0 rather than -25, -21, ..."""
    lo, hi = int(np.ceil(min_val)), int(np.floor(max_val))
    if hi <= lo:  # less than about a decade: no round exponents to show
        return np.linspace(min_val, max_val, 3)
    n_ticks = max(int(n_ticks), 2)
    step = 1
    for magnitude in (1, 10, 100, 1000):
        for base in (1, 2, 5):
            step = base*magnitude
            if (hi//step - (lo + step - 1)//step) + 1 <= n_ticks:
                break
        else:
            continue
        break
    first = -(-lo//step)*step
    return np.arange(first, hi + 1, step)


def boltzmann_vector(energy_list,vector_list,temperature):
    """
    Create a vector which is a Boltzmann average of the vector_list weighted
    with energies in the energy_list.

    :param energy_list: List of energies
    :type energy_list: list

    :param vector_list: List of vectors
    :type energy_list: list

    :param temperature: Temperature
    :type energy_list: float
    """
    def boltzmann_avg(es,ns,T):
        """
        Calculate the Boltzmann average
        
        :param es: energies
        :type es: iterable

        :param ns:
        :type ns: iterable

        :param T: temperature
        :type T: float

        ..todo: description for ns
        """
        kB = 8.613e-5 #assuming energies are in eV and T is in K
        es = [e-min(es) for e in es] #normalize to minimum energy
        exp_sum = sum([np.exp(-e/(kB*T)) for e in es])
        exp_weighted = [n*np.exp(-e/(kB*T))/exp_sum for n,e in zip(ns,es)]
        Z = sum(exp_weighted)
        return Z
    vars = list(zip(*vector_list))
    boltz_vec = [boltzmann_avg(energy_list,v,temperature) for v in vars]
    return boltz_vec

class MapPlot:
    """
    Class for generating plots using a dictionary of default plotting attributes.

    The following attributes can be modified:

    :param resolution_enhancement: Resolution enhancement for interpolated maps
    :type resolution_enhancement: int

    :param min: Minimum
    :type min:

    :param max: Maximum
    :type max:

    :param n_ticks: Number of ticks
    :type n_ticks: int

    :param colormap: Colormap of 2-d maps: a name or a matplotlib colormap.
        Defaults to 'viridis'; other good choices are 'cividis' (also for
        color vision deficiencies), 'YlGnBu_r' (the default before) and
        'turbo' (high contrast, but a rainbow map: it shows boundaries that
        are not in the data and is hard to read for color-blind readers).
        Any matplotlib colormap name works.
    :type colormap: str or matplotlib.colors.Colormap

    :param descriptor_labels: Label of descriptors
    :type descriptor_labels: list

    :param default_descriptor_pt_args: Dictionary of descriptor point arguments
    :type default_descriptor_pt_args: dict

    :param default_descriptor_label_args: Dictionary of descriptor labels
    :type default_descriptor_label_args: dict

    :param descriptor_pt_args:
    :type descriptor_pt_args: dict

    :param include_descriptors: Include the descriptors
    :type include_descriptors: bool

    :param plot_size: Size of the plot
    :type plot_size: int

    :param aspect: 
    :type aspect:

    :param subplots_adjust_kwargs: Dictionary of keyword arguments for
        adjusting matplotlib subplots
    :type subplots_adjust_kwargs: dict

    .. todo:: Some missing descriptions
    """
    def __init__(self):
        defaults = dict(resolution_enhancement=1,
                        min=None,
                        max=None,
                        n_ticks=6,
                        plot_function=None,
                        colorbar=True,
                        colormap='viridis',
                        axis_label_decimals=2,
                        log_scale=False,
                        colorbar_label=None,
                        colorbar_label_kwargs=None,
                        n_columns=None,
                        descriptor_labels=['X_descriptor', 'Y_descriptor'],
                        # white edge: visible on any map color
                        default_descriptor_pt_args={'marker': 'o',
                                                    'markeredgecolor': 'white',
                                                    'markeredgewidth': 0.8},
                        default_descriptor_label_args={},
                        descriptor_pt_args={},
                        descriptor_label_args={},
                        include_descriptors=False,
                        plot_size=4,
                        aspect=None,
                        subplots_adjust_kwargs={'hspace': 0.35,
                                                'wspace': 0.35,
                                                'bottom': 0.15})

        for key in defaults:
            val = defaults[key]
            if not hasattr(self, key):
                setattr(self, key, val)
            elif getattr(self,key) is None:
                setattr(self,key,val)

    def update_descriptor_args(self):
        """
        Update descriptor arguments

        .. todo:: __doc__
        """
        if getattr(self,'descriptor_dict',None):
            if self.descriptor_pt_args == {}:
                for pt in self.descriptor_dict:
                    self.descriptor_pt_args[pt] = copy(
                            self.default_descriptor_pt_args)
            if self.descriptor_label_args == {}:
                for pt in self.descriptor_dict:
                    self.descriptor_label_args[pt] = copy(
                            self.default_descriptor_label_args)

    def plot_descriptor_pts(self, mapp, idx, ax, plot_in=None):
        """
        Plot descriptor points

        :param mapp:
        :type mapp:

        :param idx:
        :type idx:

        :param ax: axes object

        :param plot_in:
        :type plot_in:


        .. todo:: __doc__
        """
        if getattr(self,'descriptor_dict',None):
            self.update_descriptor_args()
            xy,rates = list(zip(*list(mapp)))
            dim = len(xy[0])
            order = [s for s in (self.surface_names or [])
                     if s in self.descriptor_dict]
            order += [s for s in self.descriptor_dict if s not in order]
            colors = dict(zip(order, get_colors(len(order))))
            for key in self.descriptor_dict:
                pt_kwargs = self.descriptor_pt_args.get(key,
                        self.default_descriptor_pt_args)
                if pt_kwargs is not None and 'color' not in pt_kwargs \
                        and 'c' not in pt_kwargs:
                    pt_kwargs = dict(pt_kwargs, color=colors[key])
                lab_kwargs = self.descriptor_label_args.get(key,
                        self.default_descriptor_label_args)
                if dim == 1:  # x will be descriptor values. y will be rate/coverage/etc.
                    x,y = self.descriptor_dict[key]
                    y_sp = catmap.spline(plot_in[0], plot_in[1], k=1)
                    y = y_sp(x)
                elif dim == 2:
                    x,y = self.descriptor_dict[key]
                if None not in [x,y]:
                    marker_size = plt.rcParams['lines.markersize']
                    if pt_kwargs is not None:
                        ax.errorbar(x,y,**pt_kwargs)
                        marker_size = pt_kwargs.get(
                            'markersize', pt_kwargs.get('ms', marker_size))
                    if lab_kwargs is not None:
                        label_point(ax, x, y, key, marker_size=marker_size,
                                    **lab_kwargs)
            if dim == 1:
                ax.set_xlim(self.descriptor_ranges[0])
            elif dim == 2:
                ax.set_xlim(self.descriptor_ranges[0])
                ax.set_ylim(self.descriptor_ranges[1])

    def plot_single(self, mapp, rxn_index, ax=None,
            overlay_map = None, alpha_range=None,
            **plot_args):
        """
        :param mapp:

        :param rxn_index: Index for the reaction
        :type rxn_index: int

        :param ax: axes object

        :param overlay_map:
        :type overlay_map: 

        :type alpha_range:
        :type alpha_range:

        .. todo:: __doc__
        """
        # title/title_size are for ax.set_title below; current matplotlib
        # rejects unknown keyword arguments to the plot function.
        title = plot_args.pop('title', None)
        title_size = plot_args.pop('title_size', None)
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot(111)

        xy,rates = list(zip(*list(mapp)))
        dim = len(xy[0])
        if dim == 1:
            x = list(zip(*xy))[0]
            descriptor_ranges = [[min(x),max(x)]]
            if not self.plot_function:
                if self.log_scale == True:
                    self.plot_function = 'semilogy'
                else:
                    self.plot_function = 'plot'
        elif dim == 2:
            x,y = list(zip(*xy))
            descriptor_ranges = [[min(x),max(x)],[min(y),max(y)]]
            if not self.plot_function:
                self.plot_function = 'contourf'
            if 'cmap' not in plot_args:
                plot_args['cmap'] = get_colormap(self.colormap)

        eff_res =self.resolution*self.resolution_enhancement
        if self.min:
            minval = self.min
        else:
            minval = None
        maparray = RM.map_to_array(mapp,descriptor_ranges,eff_res,
                log_interpolate=self.log_scale,minval=minval)
        if self.max is None:
            self.max = np.nanmax(maparray.T[rxn_index])
        if self.min is None:
            self.min = np.nanmin(maparray.T[rxn_index])

        if dim == 2:
            if np.nanmin(maparray) <= self.min:
                plot_args['extend'] = 'min'
            if np.nanmax(maparray) >= self.max:
                plot_args['extend'] = 'max'
            if np.nanmax(maparray) >= self.max and np.nanmin(maparray) <= self.min:
                plot_args['extend'] = 'both'
            if 'extend' not in plot_args:
                plot_args['extend'] = 'neither'

        if self.log_scale and dim == 2:
            # values <= 0 cannot be shown on a log scale; they are drawn at
            # the lower end of the color scale
            with np.errstate(divide='ignore', invalid='ignore'):
                maparray = np.log10(maparray)
            maparray[~(maparray > -np.inf)] = -np.inf  # NaN from x < 0
            finite = maparray[np.isfinite(maparray)]
            with np.errstate(divide='ignore', invalid='ignore'):
                min_val = np.log10(float(self.min))
                max_val = np.log10(float(self.max))
            if not min_val >= -200:  # also catches NaN/-inf from min <= 0
                min_val = max(finite.min(), -200) if finite.size else -200
            if not max_val <= 200:
                max_val = min(finite.max(), 200) if finite.size else 200
            if not max_val > min_val:
                max_val = min_val + 1
        else:
            min_val = self.min
            max_val = self.max

        maparray = np.clip(maparray,min_val,max_val)

        log_scale = self.log_scale
        if overlay_map:
            overlay_array = RM.map_to_array(overlay_map,
                    descriptor_ranges,eff_res)
            if alpha_range:
                alpha_min,alpha_max = alpha_range
            else:
                alpha_min = overlay_array.min()
                alpha_max = overlay_array.max()
            overlay_array = (overlay_array - overlay_array.min())
            overlay_array = overlay_array/(alpha_max - alpha_min)
            overlay_array = np.clip(overlay_array,0,1)
            maparray = np.clip(maparray,min_val,max_val)
            norm_array = (maparray - maparray.min())
            norm_array = norm_array/(maparray.max()-maparray.min())
            maparray = norm_array*overlay_array
            maparray = (maparray - maparray.min())
            maparray = maparray/(maparray.max()-maparray.min())
            maparray = maparray*(max_val-min_val) + min_val
            maparray=norm_array*overlay_array
            norm_array = (maparray - maparray.min())
            norm_array = norm_array/(maparray.max()-maparray.min())
            maparray = norm_array*(max_val-min_val)+min_val

        if dim == 1:
            x_range = descriptor_ranges[0]
            plot_in = [np.linspace(*x_range+eff_res),maparray[:,rxn_index]]
            plot = getattr(ax,self.plot_function)(*plot_in, color='0.25')
        elif dim == 2:
            x_range,y_range = descriptor_ranges
            z = maparray[:,:,rxn_index]
            if self.log_scale:
                levels = list(range(int(min_val),int(max_val)+1))
                if len(levels) < 3*self.n_ticks:
                    levels = np.linspace(
                            int(min_val),int(max_val),3*self.n_ticks)
            else:
                # python 3 cannot do int < list, thus
                # we look at the first element if it is
                # a list.
                levels = np.linspace(min_val,max_val,min(eff_res if type(eff_res) is int else eff_res[0],25))
            # The data are clipped to [min_val, max_val]; values exactly on
            # the outer levels would otherwise flicker between the end band
            # and the over/under color with rounding noise.
            levels = np.array(levels, dtype=float)
            eps = 1e-9*max(abs(max_val - min_val), 1.)
            if levels[0] >= min_val:
                levels[0] = min_val - eps
            if levels[-1] <= max_val:
                levels[-1] = max_val + eps

            plot_in = [np.linspace(*x_range+[eff_res[0]]),
                    np.linspace(*y_range+[eff_res[1]]),z,levels]
            plot = getattr(ax,self.plot_function)(*plot_in,**plot_args)
            fill_contour_gaps(plot)

        pos = ax.get_position()
        if self.aspect:
            ax.set_aspect(self.aspect)
            ax.apply_aspect()

        if dim == 1:
            ax.set_xlim(descriptor_ranges[0])
            ax.set_xlabel(self.descriptor_labels[0])
            ax.set_ylim([float(self.min), float(self.max)])
            y_label = self._value_label(log=False)  # a log axis, not log units
            if y_label:
                ax.set_ylabel(y_label)
            if self.plot_style is not None:
                light_grid(ax)
            if self.open_frame:
                open_frame(ax)
        elif dim == 2:
            if self.colorbar:
                if log_scale:
                    cbar_nums = log_colorbar_ticks(min_val, max_val, self.n_ticks)
                else:
                    cbar_nums = np.linspace(min_val,max_val,self.n_ticks)
                formatstring = '%.'+str(self.axis_label_decimals)+'g'
                cbar_labels = [formatstring % (s,) for s in cbar_nums]
                cbar_labels = [lab.replace('e-0','e-').replace('e+0','e')
                        for lab in cbar_labels]
                plot.set_clim(min_val,max_val)
                fig = ax.get_figure()
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                cbar = fig.colorbar(mappable=plot,ticks=cbar_nums,
                        cax=cax,extend=plot_args['extend'])
                cbar.ax.set_yticklabels(cbar_labels)
                if getattr(cbar, 'solids', None) is not None:
                    cbar.solids.set_edgecolor('face')
                cbar_label = self._value_label(log_scale)
                if cbar_label:
                    cbar_kwargs = (self.colorbar_label_kwargs or
                                   {'rotation': -90, 'va': 'bottom'})
                    cbar.ax.set_ylabel(cbar_label,**cbar_kwargs)
            if self.descriptor_labels:
                ax.set_xlabel(self.descriptor_labels[0])
                ax.set_ylabel(self.descriptor_labels[1])
            ax.set_xlim(descriptor_ranges[0])
            ax.set_ylim(descriptor_ranges[1])

        if title:
            if title_size is None:
                # shrink long titles to fit the axes width (~0.55 em per
                # character, axes ~80% of the figure cell)
                n_pts = 0.8*self.plot_size*72
                font_size = min(n_pts/(0.55*max(text_length(title), 1)),
                                font_points('axes.titlesize'))
                font_size = max(font_size, 7)
            else:
                font_size = title_size
            ax.set_title(title,size=font_size)

        if getattr(self,'n_xticks',None):
            ax.xaxis.set_major_locator(MaxNLocator(self.n_xticks))
        if getattr(self,'n_yticks',None):
            ax.yaxis.set_major_locator(MaxNLocator(self.n_yticks))

        self.plot_descriptor_pts(mapp,rxn_index,ax=ax,plot_in=plot_in)
        return ax

    def default_value_label(self, log=False):
        """Label for the plotted quantity when colorbar_label is not set
        (None: no label)."""
        return None

    def _value_label(self, log=False):
        # colorbar_label = '' turns the label off
        if self.colorbar_label is not None:
            return self.colorbar_label
        return self.default_value_label(log=log)

    def plot_separate(self,mapp,ax_list=None,indices=None,
            overlay_map = None,**plot_single_kwargs):
        """
        Generate separate plots

        .. todo:: __doc__
        """

        list_mapp = list(mapp)
        pts,rates = list(zip(*list(mapp)))
        if indices is None:
            indices = list(range(0,len(rates[0])))
        n_plots = len(indices)

        if not ax_list:
            x, y = grid_shape(n_plots, self.n_columns)  # rows, columns
            if self.colorbar:
                fig = plt.figure(
                        figsize=(y*self.plot_size*1.25,x*self.plot_size))
            else:
                fig = plt.figure(figsize=(y*self.plot_size,x*self.plot_size))

            ax_list = []
            for i in range(0,n_plots):
                ax_list.append(fig.add_subplot(x,y,i+1))
        else:
            fig = ax_list[0].get_figure()

        if fig:
            fig.subplots_adjust(**self.subplots_adjust_kwargs)
        else:
            fig = plt.gcf()
            fig.subplots_adjust(**self.subplots_adjust_kwargs)

        plotnum = 0

        old_dict = copy(self.__dict__)

        if not self.min or not self.max:
            for id,i in enumerate(indices):
                pts, datas = list(zip(*list(mapp)))
                dat_min = 1e99
                dat_max = -1e99
                for col in zip(*datas):
                    col = [c for c in col if c == c]  # leave out NaN
                    dat_min = min([dat_min] + col)
                    dat_max = max([dat_max] + col)
                if self.min is None:
                    self.min = dat_min
                if self.max is None:
                    self.max = dat_max


        for id,i in enumerate(indices):
            kwargs = plot_single_kwargs
            if self.map_plot_labels:
                try:
                    kwargs['title'] = self.map_plot_labels[i]
                except IndexError:
                    kwargs['title'] = ''

            kwargs['overlay_map'] = overlay_map
            self.__dict__.update(old_dict)
            
            self.plot_single(mapp,i,ax=ax_list[plotnum],**kwargs)

            plotnum+=1

        return fig

    def plot_weighted(self,mapp,ax=None,weighting='linear',
            second_map=None,indices=None,**plot_args):
        """
        Generate weighted plot

        :param mapp:
        :type mapp:

        :param ax: axes object

        :param weighting: weighting function, 'linear' or 'dual'.
        :type weighting: str

        :param second_map:

        :param indices:

        .. todo:: __doc__
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        else:
            fig = ax.get_figure()

        n_all = len(mapp[0][-1])
        if self.color_list is None:
            color_list = get_colors(n_all)
        else:
            color_list = self.color_list
        from matplotlib.colors import to_rgb
        color_list = [to_rgb(c) for c in color_list]  # also 'C0' style names

        pts,datas = list(zip(*list(mapp)))
        if indices is None:
            indices = list(range(0,len(datas[0])))
        shown = sorted(set(indices))
        if len(color_list) == n_all:
            # one color per output column: a species keeps its color
            # whichever others are shown
            color_list = [color_list[i] for i in shown]
        rgbs = []
        datas = list(zip(*datas))
        datas = [d for id,d in enumerate(datas) if id in indices]
        datas = list(zip(*datas))
        if second_map:
            pts2,datas2 = list(zip(*second_map))
            datas2 = list(zip(*datas2))
            datas2 = [d for id,d in enumerate(datas2) if id in indices]
            datas2 = list(zip(*datas2))
        else:
            datas2 = datas
        for data,data2 in zip(datas,datas2):
            if weighting=='linear':
                rs,gs,bs = list(zip(*color_list))
                r = 1 - sum(float((1-ri)*di) for ri,di in zip(rs,data))
                g = 1 - sum(float((1-gi)*di) for gi,di in zip(gs,data))
                b = 1 - sum(float((1-bi)*di) for bi,di in zip(bs,data))
                rgbs.append([r,g,b])
            elif weighting =='dual':
                rs,gs,bs = list(zip(*color_list))
                r = 1 - sum(float((1-ri)*di*d2i)
                        for ri,di,d2i in zip(rs,data,data2))
                g = 1 - sum(float((1-gi)*di*d2i)
                        for gi,di,d2i in zip(gs,data,data2))
                b = 1 - sum(float((1-bi)*di*d2i)
                        for bi,di,d2i in zip(bs,data,data2))
                rgbs.append([r,g,b])
        if weighting == 'dual':
            nx = ny = 300
        else:
            res = self.resolution
            nx, ny = res if hasattr(res, '__iter__') else (res, res)
            nx = int(nx*self.resolution_enhancement)
            ny = int(ny*self.resolution_enhancement)
        r,g,b = list(zip(*rgbs))
        x,y = list(zip(*pts))
        xi = np.linspace(min(x),max(x),nx)
        yi = np.linspace(min(y),max(y),ny)
        rgb_array = np.stack(
            [griddata((x,y),c,(xi[None,:],yi[:,None]),method='cubic')
             for c in (r,g,b)], axis=-1)
        rgb_array = np.clip(rgb_array, 0, 1)
        xminmax,yminmax = self.descriptor_ranges
        xmin,xmax = xminmax
        ymin,ymax = yminmax
        ax.imshow(rgb_array,extent=[xmin,xmax,ymin,ymax],origin='lower')
        self.plot_descriptor_pts(mapp, 0, ax)
        if self.legend is not False:
            self._weighted_legend(ax, shown, color_list)
        if getattr(self,'n_xticks',None):
            ax.xaxis.set_major_locator(MaxNLocator(self.n_xticks))
        if getattr(self,'n_yticks',None):
            ax.yaxis.set_major_locator(MaxNLocator(self.n_yticks))
        ax.set_xlabel(self.descriptor_labels[0])
        ax.set_ylabel(self.descriptor_labels[1])
        if self.aspect:
            ax.set_aspect(self.aspect)
            ax.apply_aspect()
        return fig

    def _weighted_legend(self, ax, shown, color_list):
        """Legend for plot_weighted: the color of each species at full
        weight (white means none of them)."""
        from matplotlib.patches import Patch
        names = self.map_plot_labels or []
        handles = []
        for idx, color in zip(shown, color_list):
            name = names[idx] if idx < len(names) else str(idx)
            handles.append(Patch(facecolor=color, edgecolor='0.5', label=name))
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1),
                  borderaxespad=0, frameon=False)

    def save(self, fig, save=True, default_name='map_plot.pdf'):
        """
        :param fig: figure object

        :param save: save the figure
        :type save: bool

        :param default_name: default name for the saved figure.
        :type default: str
        """
        if save == True:
            if not hasattr(self,'output_file'):
                save = default_name
            else:
                save = self.output_file
        if save:
            fig.savefig(save)

DIAGRAM_LINE_SCALE = 4/3.


def _with_diagram_width(line_args):
    """Copy of line_args with a line width: the given one, or 4/3 of the
    current style's lines.linewidth (diagram levels are drawn bolder than
    data curves)."""
    args = dict(line_args)
    if 'lw' not in args and 'linewidth' not in args:
        args['linewidth'] = DIAGRAM_LINE_SCALE*plt.rcParams['lines.linewidth']
    return args


class MechanismPlot:
    """
    Class for generating potential energy diagrams

    :param energies: list of energies
    :type energies: list

    :param barriers: list of barriers
    :type barriers: list

    :param labels: list of labels
    :type labels: list
    """
    def __init__(self,energies,barriers=[],labels=[]):
        self.energies = energies
        self.barriers = barriers
        self.labels = labels
        # line widths default to 4/3 of the style's lines.linewidth (2 with
        # the default style); give 'lw' here to fix them
        self.energy_line_args = {'color':'k'}
        self.barrier_line_args = {'color':'k'}
        # labels are centered above each state, in the color of its line
        self.label_args = {'rotation':0}
        self.label_positions= None
        self.initial_energy = 0
        self.initial_stepnumber = 0
        self.energy_mode ='relative' #absolute
        self.energy_line_widths = 0.5
        self.line_label = None  # legend entry for the next draw()

    def draw(self, ax=None,color=None):
        """
        Draw the potential energy diagram

        .. todo:: __doc__
        """
        def attr_to_list(attrname,required_length=len(self.energies)):
            """
            Return list of attributes
            :param attrname: Name of attributes
            :type attrname: list

            :param required_length: Required length for the list of attributes
            :type required_length: int

            .. todo:: __doc__
            """
            try:
                getattr(self,attrname)[0] #Ensure that it is a list
                iter(getattr(self,attrname)) #Ensure that it is a list...
                if len(getattr(self,attrname)) == required_length:
                    pass
                else:
                    raise ValueError(attrname + ' list is of length '+ \
                            str(len(getattr(self,attrname)))+ \
                            ', but needs to be of length ' + \
                            str(required_length))
                return getattr(self,attrname)
            except:
                return [getattr(self,attrname)]*required_length

        barrier_line_args = attr_to_list('barrier_line_args',
                len(self.energies)-1)
        energy_line_widths = attr_to_list('energy_line_widths')
        energy_line_args = attr_to_list('energy_line_args')
        label_args =attr_to_list('label_args')
        label_positions=attr_to_list('label_positions')

        #plot energy lines
        energy_list = np.array(self.energies)
        energy_list = (energy_list - energy_list[0])
        energy_list = list(energy_list)
        if self.energy_mode == 'relative':
            cum_energy = [energy_list[0]]
            for i,e in enumerate(energy_list[1:]):
                last = cum_energy[i]+e
                cum_energy.append(last)
            energy_list = cum_energy
        energy_list = np.array(energy_list) + self.initial_energy
        energy_list = list(energy_list)
        energy_lines = [
                [[i+self.initial_stepnumber,i+width+self.initial_stepnumber],
                    [energy_list[i]]*2]
                for i,width in enumerate(energy_line_widths)]
        self.energy_lines = energy_lines
        for i,line in enumerate(energy_lines):
            line_args = _with_diagram_width(energy_line_args[i])
            if i == 0 and self.line_label is not None:
                line_args['label'] = self.line_label
            ax.plot(*line,**line_args)

        #create barrier lines
        barrier_lines = []
        if not self.barriers: self.barriers = [0]*(len(self.energies)-1)
        for i,barrier in enumerate(self.barriers):
            xi = energy_lines[i][0][1]
            xf = energy_lines[i+1][0][0]
            yi = energy_lines[i][1][0]
            yf = energy_lines[i+1][1][0]
            if self.energy_mode == 'relative' and (barrier == 0 or barrier <= yf-yi):
                line = [[xi,xf],[yi,yf]]
                xts = (xi+xf)/2.
                yts = max([yi,yf])
            elif self.energy_mode == 'absolute' and (barrier <= yf or barrier <= yi):
                line = [[xi,xf],[yi,yf]]
                xts = (xi+xf)/2.
                yts = max([yi,yf])
            else:
                if self.energy_mode == 'relative':
                    yts = yi+barrier
                elif self.energy_mode == 'absolute':
                    yts = barrier
                    barrier = yts - yi
                barrier_rev = barrier + (yi-yf)
                if barrier > 0 and barrier_rev > 0:
                    ratio = np.sqrt(barrier)/(np.sqrt(barrier)+np.sqrt(barrier_rev))
                else:
                    print('Warning: Encountered barrier less than 0')
                    ratio = 0.0001
                    yts = max(yi,yf)
                xts = xi + ratio*(xf-xi)
                xs = [xi,xts,xf]
                ys = [yi,yts,yf]
                f = spline(xs,ys,k=2)
                newxs = np.linspace(xi,xf,20)
                newys = f(newxs)
                line = [newxs,newys]
            barrier_lines.append(line)
        self.barrier_lines = barrier_lines
        #plot barrier lines
        for i,line in enumerate(barrier_lines):
            ax.plot(*line,**_with_diagram_width(barrier_line_args[i]))

        #add labels
        trans = ax.get_xaxis_transform()
        line_color = energy_line_args[0].get('color', 'k') if energy_line_args else 'k'
        if not hasattr(ax, '_catmap_state_labels'):
            ax._catmap_state_labels = []  # (text, x, y) already on these axes
        y_span = max(energy_list) - min(energy_list) or 1.
        for i,label in enumerate(self.labels):
            xpos = sum(energy_lines[i][0])/len(energy_lines[i][0])
            label_position = label_positions[i]
            args = dict(label_args[i])
            args.setdefault('color', text_color(line_color))
            save=None
            if label_position in ['top','ymax']:
                if 'ha' not in args:
                    args['ha'] = 'left'
                if 'va' not in args:
                    args['va'] = 'bottom'
                ypos = 1
                args['transform'] = trans
                ax.text(xpos,ypos,label,**args)
            elif label_position in ['bot','bottom','ymin']:
                ypos = -0.1
                ax.xaxis.set_ticks([float(sum(line[0])/len(line[0]))
                    for line in energy_lines])
                ax.set_xticklabels(self.labels)
                for attr in list(args.keys()):
                    try:
                        [getattr(t,'set_'+attr)(args[attr])
                                for t in ax.xaxis.get_ticklabels()]
                    except:
                        pass
            elif label_position in ['omit']:
                pass
            else:
                ypos = energy_lines[i][1][0]
                if not str(label).strip():
                    continue
                # the same state drawn by another line at nearly the same
                # energy: label it once
                if any(t == label and abs(x - xpos) < 1e-6 and
                       abs(y - ypos) < 0.03*y_span
                       for t, x, y in ax._catmap_state_labels):
                    continue
                ax._catmap_state_labels.append((label, xpos, ypos))
                args.setdefault('ha', 'center')
                args.setdefault('va', 'bottom')
                if type(args['va'])==float:
                    ypos += args['va']
                    del args['va']
                    args['va'] = 'bottom'
                if 'xytext' not in args:
                    args['xytext'] = (0, 3)
                    args['textcoords'] = 'offset points'
                an1=ax.annotate(str(label).strip(),[xpos,ypos],**args)
                an1.draggable()


def _padded_range(values, fraction=0.08, minimum=0.05):
    """[min, max] of values widened by a margin, so that markers at the
    ends are not cut off by the axes."""
    lo, hi = float(min(values)), float(max(values))
    pad = max(fraction*(hi - lo), minimum)
    return [lo - pad, hi + pad]


class ScalingPlot:
    """
    :param descriptor_names: list of descriptor names
    :type descriptor_names: list

    :param descriptor_dict: dictionary of descriptors
    :type descriptor_dict: dict
    
    :param surface_names: list of the surface names
    :type surface_names: list 
    
    :param parameter_dict: dictionary of parameters
    :type parameter_dict: dict

    :param scaling_function: function to project descriptors into energies.
                             Should take descriptors as an argument and return a 
                             dictionary of {adsorbate:energy} pairs.
    :type scaling_function: function
    
    :param x_axis_function: function to project descriptors onto the x-axis.
                            Should take descriptors as an argument and return a
                            dictionary of {adsorbate:x_value} pairs.
    :type x_axis_function: function

    :param scaling_function_kwargs: keyword arguments for scaling_function.
    :type scaling_function_kwargs: dict

    :param x_axis_function_kwargs: keyword arguments for x_axis_function.
    :type x_axis_function_kwargs: dict
    """
    def __init__(self,descriptor_names,descriptor_dict,surface_names,
            parameter_dict,scaling_function,x_axis_function,
            scaling_function_kwargs={},x_axis_function_kwargs={},
            ):
        self.descriptor_names = descriptor_names
        self.surface_names = surface_names
        self.descriptor_dict = descriptor_dict
        self.parameter_dict = parameter_dict
        self.scaling_function = scaling_function

        self.scaling_function_kwargs = scaling_function_kwargs
        self.x_axis_function = x_axis_function

        self.x_axis_function_kwargs = x_axis_function_kwargs
        # font sizes; None follows plot_style
        self.axis_label_size = None
        self.surface_label_size = None
        self.title_size = None
        self.plot_style = 'default'  # see catmap.analyze.style
        self.open_frame = False  # hide the top and right axes lines
        self.same_scale = True
        self.show_titles = True
        self.show_surface_labels = True
        self.subplots_adjust_kwargs = {'wspace':0.4,'hspace':0.4}
        self.x_label_dict = {}
        self.y_label_dict = {}
        self.surface_colors = []
        self.scaling_line_args = {}
        self.label_args = {}
        self.line_args = {}
        self.include_empty = True
        self.include_error_histogram = True
        # leave out species whose scaled energy does not depend on the
        # descriptors (all surfaces would sit at the same x)
        self.skip_constant = False
        self.n_columns = None  # panels per row (None: chosen automatically)

    @styled
    def plot(self, ax_list=None, plot_size=4.0, save=None):
        """
        :param ax_list: list of axes objects
        :type ax_list: [ax]

        :param plot_size: size of the plot
        :type plot_size: float

        :param save: whether or not to save the plot
        :type save: bool

        .. todo:: __doc__
        """
        all_ads = self.adsorbate_names + self.transition_state_names
        all_ads = [a for a in all_ads if a in list(self.parameter_dict.keys()) and
            a not in self.echem_transition_state_names]
        if self.include_empty:
            ads_names = all_ads
        else:
            ads_names = [n for n in all_ads if
                            (None in self.parameter_dict[n] or
                                sum(self.parameter_dict[n])>0.0)]
        if self.skip_constant:
            desc_vals = [self.descriptor_dict[s] for s in self.surface_names]
            x_of = [self.x_axis_function(d, **self.x_axis_function_kwargs)[0]
                    for d in desc_vals]
            ads_names = [n for n in ads_names
                         if max(x[n] for x in x_of) - min(x[n] for x in x_of) > 1e-9]

        if not self.surface_colors:
            self.surface_colors = get_colors(len(self.surface_names))
        if not self.scaling_line_args:
            self.scaling_line_args = [{'color':'k'}]*len(ads_names)
        elif hasattr(self.scaling_line_args,'update'): #its a dictionary if so.
            self.scaling_line_args = [self.scaling_line_args]*len(
                    self.adsorbate_names)
        for d in self.descriptor_names:
            if not self.include_descriptors:
                if d in ads_names:
                    ads_names.remove(d)
        if self.include_error_histogram:
            extra = 1
        else:
            extra = 0
        if not ax_list:
            spx, spy = grid_shape(len(ads_names) + extra,
                                  getattr(self, 'n_columns', None))
            fig = plt.figure(figsize=(spy*plot_size,spx*plot_size))
            ax_list = [fig.add_subplot(spx,spy,i+1)
                    for i in range(len(ads_names))]
        else:
            fig = None
        all_xs, all_ys = list(zip(*[self.descriptor_dict[s]
            for s in self.surface_names]))

        fig.subplots_adjust(**self.subplots_adjust_kwargs)
        all_ys = []
        maxyrange = 0
        ymins = []
        all_err = []
        for i,ads in enumerate(ads_names):
            actual_y_vals = self.parameter_dict[ads]
            desc_vals = [self.descriptor_dict[s] for s in self.surface_names]
            scaled_x_vals = [self.x_axis_function(
                d,**self.x_axis_function_kwargs)[0][ads] for d in desc_vals]
            label = self.x_axis_function(
                desc_vals[0],**self.x_axis_function_kwargs)[-1][ads]
            scaled_y_vals = [self.scaling_function(
                d,**self.scaling_function_kwargs)[ads] for d in desc_vals]
            diffs = [scaled-actual for scaled,actual
                    in zip(scaled_y_vals,actual_y_vals) if actual != None]
            ax = ax_list[i]
            if max(scaled_x_vals) - min(scaled_x_vals) > 1e-9:
                m,b = np.polyfit(scaled_x_vals,scaled_y_vals,1)
            else:  # no dependence on the descriptors: a flat line
                m,b = 0., float(np.mean(scaled_y_vals))
            x_vals = np.array(_padded_range(scaled_x_vals))
            ax.plot(x_vals,m*x_vals+b,**self.scaling_line_args[i])
            err = [yi - (m*xi+b) for xi,yi in zip(scaled_x_vals,actual_y_vals) if yi != None]
            all_err += err
            ads_label = species_label(ads, self)
            ax.set_xlabel(label, fontsize=self.axis_label_size)
            ax.set_ylabel('E(%s) [eV]' % ads_label, fontsize=self.axis_label_size)
            if self.plot_style is not None:
                light_grid(ax)
            if self.open_frame:
                open_frame(ax)
            num_y_vals = []
#            for s,c in zip(self.surface_names,self.surface_colors):
#                print s, c
            for sf,col,x,y in zip(self.surface_names,
                    self.surface_colors,scaled_x_vals,actual_y_vals):
                if y and y != None:
                    marker_size = plt.rcParams['lines.markersize']
                    ax.plot(x,y,'o',color=col,markersize=marker_size,
                            mec='white',mew=0.8)
                    if self.show_surface_labels:
                        label_args = dict(self.label_args)
                        label_args.setdefault('color', text_color(col))
                        if self.surface_label_size:
                            label_args.setdefault('size', self.surface_label_size)
                        label_point(ax, x, y, sf, marker_size=marker_size,
                                    **label_args)
                    num_y_vals.append(y)
            if self.show_titles:
                ax.set_title(ads_label,size=self.title_size)
            all_ys += num_y_vals
            if not num_y_vals: num_y_vals = scaled_y_vals
            dy =  max(num_y_vals) - min(num_y_vals)
            ymins.append([min(num_y_vals),max(num_y_vals)])
            if dy > maxyrange:
                maxyrange = dy
            ax.set_xlim(x_vals)
            ax.set_ylim(_padded_range(num_y_vals))

        self.scaling_error = all_err

        if self.same_scale == True:
            # the same y span in every panel, so slopes can be compared
            for i,ax in enumerate(ax_list[:len(ads_names)]):
                center = (ymins[i][0] + ymins[i][1])/2.
                ax.set_ylim(_padded_range([center - maxyrange/2.,
                                           center + maxyrange/2.]))
        if self.include_error_histogram:
            err_ax = fig.add_subplot(spx,spy,len(ads_names)+1)
            err_ax.hist(all_err,bins=15)
            err_ax.set_xlabel('$E_{DFT} - E_{scaled}$ [eV]',
                              fontsize=self.axis_label_size)
            err_ax.set_ylabel('Count', fontsize=self.axis_label_size)
            if self.open_frame:
                open_frame(err_ax)
            if self.show_titles:
                err_ax.set_title('Scaling error',
                                 size=self.title_size)
            if all_err:
                abs_err = np.abs(np.array(all_err, dtype=float))
                err_ax.text(0.97, 0.97,
                            'MAE %.2g eV\nmax %.2g eV' % (abs_err.mean(), abs_err.max()),
                            transform=err_ax.transAxes, ha='right', va='top',
                            fontsize='small',
                            bbox=dict(facecolor='white', edgecolor='0.7',
                                      alpha=0.9, boxstyle='round,pad=0.3'))
            ax_list.append(err_ax)

        for ax in ax_list:
            if getattr(self,'n_xticks',None):
                ax.xaxis.set_major_locator(MaxNLocator(self.n_xticks))
            if getattr(self,'n_yticks',None):
                ax.yaxis.set_major_locator(MaxNLocator(self.n_yticks))

        if save is None:
            save = self.model_name+'_scaling.pdf'
        if save:
            fig.savefig(save)
        return fig
