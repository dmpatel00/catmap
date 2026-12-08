"""Explain how CatMAP calculates rates.

``ModelExplainer`` turns the compiled model functions into readable
equations (with species names instead of indices) and evaluates every
intermediate quantity of the rate calculation at a descriptor point:
initial, transition and final state free energies, barriers, prefactors,
rate constants, and forward and reverse rates.

The numbers come from the same compiled ``rate_constants`` and
``elementary_rates`` functions the solver uses, so they are what the model
actually computed, not an independent re-implementation.

Example::

    from catmap.analyze import ModelExplainer
    explainer = ModelExplainer(model)
    for eq in explainer.rate_equations():
        print(eq)
    analysis = explainer.explain_rates([1.0, 1.75])
    print(analysis)
"""
import re
import warnings
from dataclasses import dataclass, field

import catmap.model as _model_module

__all__ = ['ModelExplainer', 'StepEquations', 'StepRate', 'RateAnalysis']

_STATE_LINE = re.compile(r'^\s*(G_IS|G_TS|G_FS)\[(\d+)\]\s*=\s*(.+?)\s*$')
_RATE_LINE = re.compile(r'^\s*r\[(\d+)\]\s*=\s*(.+?)\s*$')
_FINAL_RETURN = '    return kfs, krs, dEfs, dErs'


def _fmt(x, digits=4):
    """Format a float or mpmath number compactly."""
    try:
        import mpmath
        if isinstance(x, mpmath.mpf):
            return mpmath.nstr(x, digits)
    except ImportError:  # pragma: no cover
        pass
    return '%.*g' % (digits, float(x))


def _rxn_text(rxn):
    parts = [' + '.join(state) for state in rxn]
    if len(parts) == 3:
        return '%s <-> %s -> %s' % tuple(parts)
    return '%s <-> %s' % (parts[0], parts[-1])


@dataclass
class StepEquations:
    """Named equations of one elementary step, taken from the compiled code."""
    index: int
    reaction: str
    G_IS: str
    G_TS: str
    G_FS: str
    rate: str
    prefactor: str
    has_TS: bool

    def __str__(self):
        lines = ['Step %d: %s' % (self.index, self.reaction),
                 '  G_IS = ' + self.G_IS,
                 '  G_TS = ' + self.G_TS,
                 '  G_FS = ' + self.G_FS,
                 '  G_af = max(G_IS, G_TS, G_FS) - G_IS',
                 '  G_ar = max(G_IS, G_TS, G_FS) - G_FS',
                 '  kf = %s * exp(-G_af/(kB*T))' % self.prefactor,
                 '  kr = %s * exp(-G_ar/(kB*T))' % self.prefactor,
                 '  r  = ' + self.rate]
        return '\n'.join(lines)


@dataclass
class StepRate:
    """Every intermediate quantity of one step's rate at one point.

    Energies are in eV, rate constants and rates in 1/s per site.
    """
    equations: StepEquations
    G_IS: float
    G_TS: float
    G_FS: float
    G_af: float
    G_ar: float
    prefactor: object
    kf: object
    kr: object
    rate_forward: object
    rate_reverse: object
    flags: list = field(default_factory=list)

    @property
    def index(self):
        return self.equations.index

    @property
    def reaction(self):
        return self.equations.reaction

    @property
    def dG(self):
        return self.G_FS - self.G_IS

    @property
    def rate(self):
        return self.rate_forward - self.rate_reverse

    @property
    def reversibility(self):
        """r_reverse / r_forward (1 at equilibrium, 0 if irreversible)."""
        if self.rate_forward == 0:
            return float('inf') if self.rate_reverse else float('nan')
        return self.rate_reverse / self.rate_forward

    def as_dict(self):
        return {
            'step': self.index, 'reaction': self.reaction,
            'G_IS': self.G_IS, 'G_TS': self.G_TS, 'G_FS': self.G_FS,
            'dG': self.dG, 'G_af': self.G_af, 'G_ar': self.G_ar,
            'prefactor': float(self.prefactor),
            'kf': float(self.kf), 'kr': float(self.kr),
            'rate_forward': float(self.rate_forward),
            'rate_reverse': float(self.rate_reverse),
            'rate': float(self.rate),
            'reversibility': float(self.reversibility),
            'flags': '; '.join(self.flags),
        }

    def __str__(self):
        e = self.equations
        w = max(len(e.G_IS), len(e.G_TS), len(e.G_FS), 24)
        lines = [
            'Step %d: %s' % (self.index, self.reaction),
            '  G_IS = %-*s = %8.3f eV' % (w, e.G_IS, self.G_IS),
            '  G_TS = %-*s = %8.3f eV' % (w, e.G_TS, self.G_TS),
            '  G_FS = %-*s = %8.3f eV' % (w, e.G_FS, self.G_FS),
            '  dG = %.3f eV   G_af = %.3f eV   G_ar = %.3f eV'
            % (self.dG, self.G_af, self.G_ar),
            '  prefactor = %s = %s 1/s' % (e.prefactor, _fmt(self.prefactor)),
            '  kf = %s 1/s   kr = %s 1/s' % (_fmt(self.kf), _fmt(self.kr)),
            '  r  = %s' % e.rate,
            '     = %s - %s = %s 1/s'
            % (_fmt(self.rate_forward), _fmt(self.rate_reverse),
               _fmt(self.rate)),
            '  r_reverse/r_forward = %s' % _fmt(self.reversibility),
        ]
        lines += ['  ! ' + f for f in self.flags]
        return '\n'.join(lines)


@dataclass
class RateAnalysis:
    """Result of ``ModelExplainer.explain_rates`` at one descriptor point."""
    descriptors: list
    descriptor_names: list
    temperature: float
    kBT: float
    species: list    # dicts: name, kind, G0, G, coverage/pressure
    steps: list      # StepRate

    def as_rows(self):
        """One dict per elementary step (e.g. for pandas.DataFrame)."""
        return [s.as_dict() for s in self.steps]

    def species_rows(self):
        return [dict(s) for s in self.species]

    def __str__(self):
        point = ', '.join('%s = %s' % (n, _fmt(v))
                          for n, v in zip(self.descriptor_names,
                                          self.descriptors))
        lines = ['Rates at %s   (T = %s K, kB*T = %.4f eV)'
                 % (point, _fmt(self.temperature), self.kBT), '',
                 'Free energies entering the rate expressions (eV):']
        interacting = any(abs(s['G'] - s['G0']) > 1e-12
                          for s in self.species if s['G0'] is not None)
        for s in self.species:
            extra = ''
            if s['kind'] == 'gas':
                extra = 'p = %s bar' % _fmt(s['pressure'])
            elif s.get('coverage') is not None:
                extra = 'theta = %s' % _fmt(s['coverage'])
            if interacting and s['G0'] is not None:
                g = '%8.3f  (%+.3f from interactions)' % (
                    s['G'], s['G'] - s['G0'])
            else:
                g = '%8.3f' % s['G']
            lines.append(('  %-16s %-18s %s   %s'
                          % (s['name'], s['kind'], g, extra)).rstrip())
        for step in self.steps:
            lines += ['', str(step)]
        return '\n'.join(lines)


class ModelExplainer:
    """Readable equations and step-by-step numbers for a CatMAP model.

    :param model: A ``ReactionModel`` that has been set up (normally after
        ``model.run()``). Only the mean-field steady-state solver is
        supported.
    """

    def __init__(self, model):
        self.model = model
        self._instrumented = None

    # ----------------------------------------------------------- helpers
    def _compiled_source(self, name):
        model = self.model
        if name not in model._function_strings:
            model.solver.compile()
        if name not in model._function_strings:
            raise ValueError(
                'The solver did not compile a %r function; ModelExplainer '
                'supports the mean-field steady-state solver.' % name)
        return model._function_strings[name]

    def _names(self):
        idx = self.model.index_map()
        sites = idx['site']
        theta = ['*_' + n if n in sites else n for n in idx['theta']]
        return idx, theta

    def _substitute(self, expr):
        """Replace positional indices in a compiled expression by names."""
        idx, theta = self._names()
        table = {
            'Gf': ('G', idx['surface_species']),
            'gas_energies': ('G', idx['gas']),
            'site_energies': ('G', idx['site']),
            'theta': ('theta', theta),
            'p': ('p', idx['gas']),
            's': ('theta', ['*_' + s for s in idx['site']]),
        }

        def repl(m):
            var, i = m.group(1), int(m.group(2))
            if var in ('kf', 'kr'):
                return var
            label, names = table[var]
            return '%s(%s)' % (label, names[i])

        expr = re.sub(r'\b(Gf|gas_energies|site_energies|theta|p|s|kf|kr)'
                      r'\[(\d+)\]', repl, expr)
        expr = re.sub(r'max\(\[G_IS\[\d+\],\s*G_FS\[\d+\]\]\)',
                      'max(G_IS, G_FS)', expr)
        expr = re.sub(r"mpf\('([^']*)'\)", r'\1', expr)
        return expr

    def _instrumented_rate_constants(self):
        """The compiled rate_constants, returning its intermediate energies."""
        src = self._compiled_source('rate_constants')
        if self._instrumented is not None and self._instrumented[0] == src:
            return self._instrumented[1]
        head, sep, tail = src.rpartition(_FINAL_RETURN)
        if not sep:
            raise ValueError('Unexpected layout of the compiled '
                             'rate_constants function.')
        new_src = (head + '    return kfs, krs, G_IS, G_TS, G_FS, '
                   'G_af, G_ar, list(Gf)' + tail)
        new_src = new_src.replace('def rate_constants(',
                                  'def _explain_rate_constants(', 1)
        namespace = {}
        exec(new_src, dict(vars(_model_module)), namespace)
        func = namespace['_explain_rate_constants']
        self._instrumented = (src, func)
        return func

    # ----------------------------------------------------------- public
    def rate_equations(self):
        """Named equations of every elementary step.

        Read from the compiled ``rate_constants`` and ``elementary_rates``
        functions, with indices replaced by species names: ``G(X)`` is the
        free energy of species or site X (after adsorbate interactions),
        ``theta(X)`` its coverage (``theta(*_s)`` the empty-site coverage of
        site ``s``), ``p(X)`` the pressure of gas X.

        :returns: list of ``StepEquations``.
        """
        model = self.model
        idx, _ = self._names()
        states = {}
        for line in self._compiled_source('rate_constants').splitlines():
            m = _STATE_LINE.match(line)
            if m:
                states[(m.group(1), int(m.group(2)))] = \
                    self._substitute(m.group(3))
        rates = {}
        for line in self._compiled_source('elementary_rates').splitlines():
            m = _RATE_LINE.match(line)
            if m:
                rates[int(m.group(1))] = self._substitute(m.group(2))
        out = []
        prefactors = idx['prefactor']
        for i, rxn in enumerate(model.elementary_rxns):
            out.append(StepEquations(
                index=i, reaction=_rxn_text(rxn),
                G_IS=states[('G_IS', i)], G_TS=states[('G_TS', i)],
                G_FS=states[('G_FS', i)], rate=rates[i],
                prefactor=prefactors[i] if i < len(prefactors) else 'kB*T/h',
                has_TS=len(rxn) == 3 and bool(rxn[1])))
        return out

    def explain_rates(self, descriptors, coverages=None, rxn_parameters=None):
        """Evaluate every step of the rate calculation at a point.

        By default the steady-state coverages at ``descriptors`` are taken
        from the model's maps when the point has been solved, and solved
        otherwise (as ``model.mapper.get_point_output`` does).

        :param descriptors: Point in descriptor space, e.g. ``[1.0, 1.75]``.
        :param coverages: Optional coverages to use instead of the steady
            state, in the order of ``model.index_map()['theta']``.
        :param rxn_parameters: Optional free energies of the surface species
            (``model.index_map()['surface_species']`` order, followed by the
            interaction matrix for interacting models) to use instead of the
            scaler's. Coverages are not re-solved for them, so pass
            ``coverages`` too unless you want the coverages of the original
            energies.
        :returns: ``RateAnalysis``; ``print()`` it for a text report, or use
            ``as_rows()`` for a table.
        """
        model = self.model
        descriptors = list(descriptors)
        if coverages is None:
            model.mapper.get_point_output(descriptors)
            coverages = model._coverage
        coverages = list(coverages)
        params = list(model.scaler.get_rxn_parameters(descriptors))
        if rxn_parameters is not None:
            params = list(rxn_parameters)
        gas_energies = list(model._gas_energies)
        site_energies = list(model._site_energies)
        T = model.temperature
        F = getattr(model, 'interaction_response_function', None)
        mpf, matrix, math = model._mpfloat, model._matrix, model._math

        kfs, krs, G_IS, G_TS, G_FS, G_af, G_ar, Gf = \
            self._instrumented_rate_constants()(
                params, coverages, gas_energies, site_energies, T, F,
                mpf, matrix, math.exp, math.sqrt, include_derivatives=True)
        self._check_against_solver(params, coverages, kfs, krs)

        n = len(kfs)
        pressures = model.gas_pressures
        forward = model.elementary_rates(list(kfs) + [0] * n, coverages,
                                         pressures, mpf, matrix)
        reverse = model.elementary_rates([0] * n + list(krs), coverages,
                                         pressures, mpf, matrix)

        kBT = float(model._kB * T)
        steps = []
        for eq in self.rate_equations():
            i = eq.index
            g_is, g_ts, g_fs = float(G_IS[i]), float(G_TS[i]), float(G_FS[i])
            flags = []
            if not eq.has_TS:
                flags.append('no transition state: G_TS = max(G_IS, G_FS), '
                             'so the step has no barrier beyond dG')
            elif g_ts < max(g_is, g_fs):
                which = 'initial' if g_is >= g_fs else 'final'
                flags.append(
                    'transition state is %.3f eV below the %s state; the '
                    'barrier is taken from max(G_IS, G_FS) instead'
                    % (max(g_is, g_fs) - g_ts, which))
            prefactor = kfs[i] * math.exp(G_af[i] / (model._kB * T))
            steps.append(StepRate(
                equations=eq, G_IS=g_is, G_TS=g_ts, G_FS=g_fs,
                G_af=float(G_af[i]), G_ar=float(G_ar[i]),
                prefactor=prefactor, kf=kfs[i], kr=krs[i],
                rate_forward=forward[i], rate_reverse=-reverse[i],
                flags=flags))

        idx, theta_names = self._names()
        surface = idx['surface_species']
        n_ads = len(model.adsorbate_names)
        species = []
        for i, name in enumerate(surface):
            species.append(dict(
                name=name,
                kind='adsorbate' if i < n_ads else 'transition state',
                G0=float(params[i]), G=float(Gf[i]),
                coverage=float(coverages[i]) if i < n_ads else None))
        for name, g, p in zip(idx['gas'], gas_energies, pressures):
            species.append(dict(name=name, kind='gas', G0=None,
                                G=float(g), pressure=float(p)))
        for name, g in zip(idx['site'], site_energies):
            if name == 'g':
                continue
            label = '*_' + name
            if label in theta_names:
                cvg = float(coverages[theta_names.index(label)])
            else:
                # as the compiled s[i]: site total minus its adsorbates
                defs = model.species_definitions
                cvg = float(defs[name]['total']) - sum(
                    float(coverages[i]) for i, ads in
                    enumerate(model.adsorbate_names)
                    if defs[ads]['site'] == name)
            species.append(dict(name=name, kind='site', G0=None,
                                G=float(g), coverage=cvg))

        return RateAnalysis(
            descriptors=descriptors,
            descriptor_names=list(model.descriptor_names),
            temperature=T, kBT=kBT, species=species, steps=steps)

    def _check_against_solver(self, params, coverages, kfs, krs):
        solver = self.model.solver
        solver.get_rate_constants(list(params), coverages)
        for a, b in zip(list(kfs) + list(krs),
                        list(solver._kf) + list(solver._kr)):
            if abs(a - b) > 1e-8 * max(abs(a), abs(b)):
                warnings.warn('ModelExplainer: rate constants differ from '
                              'the solver (%s vs %s)' % (a, b))
                return
