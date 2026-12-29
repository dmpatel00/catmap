"""Explain how CatMAP calculates free energies and rates.

``ModelExplainer`` turns the compiled model functions into readable
equations (with species names instead of indices) and evaluates every
intermediate quantity of the rate calculation at a descriptor point:
initial, transition and final state free energies, barriers, prefactors,
rate constants, and forward and reverse rates. ``explain_corrections``
breaks each free energy down into the electronic energy and the
contribution of every thermodynamic correction; ``summarize`` describes
the model as a whole, and ``plot_corrections`` / ``plot_energy_path``
draw the corrections and their effect along a mechanism.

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
    print(explainer.explain_corrections([1.0, 1.75]))
    print(explainer.explain_tof([1.0, 1.75]))
    print(explainer.summarize())
    explainer.plot_energy_path([1.0, 1.75])
"""
import numbers
import re
import warnings
from dataclasses import dataclass, field

import catmap.model as _model_module

__all__ = ['ModelExplainer', 'StepEquations', 'StepRate', 'RateAnalysis',
           'CorrectionTerm', 'SpeciesCorrections', 'CorrectionAnalysis',
           'TOFTerm', 'GasTOF', 'TOFAnalysis', 'CorrectionStage',
           'ModelSummary', 'PathLevel', 'EnergyPath']

_STATE_LINE = re.compile(r'^\s*(G_IS|G_TS|G_FS)\[(\d+)\]\s*=\s*(.+?)\s*$')
_RATE_LINE = re.compile(r'^\s*r\[(\d+)\]\s*=\s*(.+?)\s*$')
_FINAL_RETURN = '    return kfs, krs, dEfs, dErs'


def _fmt(x, digits=4):
    """Format a number compactly. Integers print as integers; floats and
    mpmath numbers always keep a decimal point (1.0, not 1)."""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, numbers.Integral):
        return str(int(x))
    try:
        import mpmath
        # beyond the float range only mpmath can print it; otherwise go
        # through float so that all numbers look alike (2.8e+06)
        if isinstance(x, mpmath.mpf) and x != 0 and \
                not 1e-300 < abs(x) < 1e300:
            return mpmath.nstr(x, digits)
    except ImportError:  # pragma: no cover
        pass
    text = '%.*g' % (digits, float(x))
    if text.lstrip('-').isdigit():
        text += '.0'
    return text


def _thermal_parts(value, terms, T, tol=1e-6):
    """Split a thermal correction into ZPE, thermal enthalpy and -T*S.

    Modes store the enthalpy either without the ZPE (harmonic_adsorbate,
    shomate_*) or including it (ideal_gas); the convention that reproduces
    the mode's total is used. Returns None if neither does."""
    try:
        zpe, H, S = float(terms['ZPE']), float(terms['H']), float(terms['S'])
    except (TypeError, ValueError, KeyError):
        return None
    if abs(zpe + H - T * S - value) < tol:
        thermal = H
    elif abs(H - T * S - value) < tol:
        thermal = H - zpe
    else:
        return None
    return [('ZPE', zpe), ('thermal enthalpy', thermal), ('-T*S', -T * S)]


def _fmt_param(v):
    if isinstance(v, dict):
        return ', '.join('%s = %s' % (k, _fmt_param(x)) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return '[%s]' % ', '.join(_fmt_param(x) for x in v)
    if isinstance(v, (bool, str)) or v is None:
        return str(v)
    try:
        return _fmt(v)
    except (TypeError, ValueError):
        return str(v)


def _simple_value(v, depth=0):
    """v if it is a small, printable parameter value, else None."""
    if v is None or callable(v):
        return None
    if isinstance(v, (bool, str, int, float)):
        return v
    if isinstance(v, (list, tuple)):
        if len(v) > 12 or depth:
            return None
        items = [_simple_value(x, 1) for x in v]
        return None if any(x is None for x in items) else list(items)
    if isinstance(v, dict):
        if not v or len(v) > 12 or depth:
            return None
        items = {k: _simple_value(x, 1) for k, x in v.items()}
        return None if any(x is None for x in items.values()) else items
    try:
        return float(v)    # numpy and mpmath numbers
    except (TypeError, ValueError):
        return None


def _z(x, digits=3):
    """x, with values that print as zero made +0.0 (no '-0.000')."""
    return 0.0 if abs(x) < 0.5 * 10 ** -digits else x


def _as_float(v):
    """Integers (also inside lists and dicts) as floats; other values as
    they are."""
    if isinstance(v, bool):
        return v
    if isinstance(v, numbers.Integral):
        return float(v)
    if isinstance(v, list):
        return [_as_float(x) for x in v]
    if isinstance(v, dict):
        return {k: _as_float(x) for k, x in v.items()}
    return v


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
    species: list    # dicts: name, kind, G0, G, coverage/pressure, dtheta_dt
    steps: list      # StepRate
    notes: list = field(default_factory=list)   # what-if modifications

    @property
    def steady_state_residual(self):
        """Largest ``|dtheta/dt|`` of any adsorbate (1/s); ~0 at steady state."""
        return max([abs(s['dtheta_dt']) for s in self.species
                    if 'dtheta_dt' in s] or [0.0])

    @property
    def gross_rate(self):
        """Largest forward or reverse rate of any step (1/s)."""
        return max([max(abs(float(s.rate_forward)), abs(float(s.rate_reverse)))
                    for s in self.steps] or [0.0])

    @property
    def is_steady_state(self):
        """True if the residual is negligible next to the gross rates.

        Net rates are often small differences of large forward and reverse
        rates, so the residual is compared with ``gross_rate``.
        """
        residual = self.steady_state_residual
        return residual == 0 or residual <= 1e-10 * self.gross_rate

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
                 % (point, _fmt(self.temperature), self.kBT)]
        if self.notes:
            lines += ['What-if:'] + ['  * ' + n for n in self.notes]
        lines += ['Steady state: max |dtheta/dt| = %s 1/s, largest forward/'
                  'reverse rate %s 1/s%s'
                  % (_fmt(self.steady_state_residual), _fmt(self.gross_rate),
                     '' if self.is_steady_state
                     else ' -> NOT at steady state'),
                  '', 'Free energies entering the rate expressions (eV):']
        interacting = any(abs(s['G'] - s['G0']) > 1e-12
                          for s in self.species if s['G0'] is not None)
        for s in self.species:
            extra = ''
            if s['kind'] == 'gas':
                extra = 'p = %s bar' % _fmt(_as_float(s['pressure']))
            elif s.get('coverage') is not None:
                extra = 'theta = %s' % _fmt(s['coverage'])
                if 'dtheta_dt' in s and not self.is_steady_state:
                    extra += '   dtheta/dt = %s 1/s' % _fmt(s['dtheta_dt'])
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


# Short descriptions of the correction modes for reports. Modes not listed
# are described by the first line of their docstring.
MODE_DESCRIPTIONS = {
    'ideal_gas': 'ideal gas (ASE IdealGasThermo) at 1 bar: ZPE + thermal '
                 'enthalpy - T*S',
    'shomate_gas': 'Shomate equation: ZPE + dH(T) - T*S(T)',
    'shomate_adsorbate': 'Shomate equation: ZPE + dH(T) - T*S(T)',
    'fixed_entropy_gas': 'ZPE - T*S with a fixed entropy',
    'frozen_fixed_entropy_gas': '-T*S with a fixed entropy (no ZPE)',
    'zero_point_gas': 'zero-point energy only',
    'zero_point_adsorbate': 'zero-point energy only',
    'frozen_gas': 'no thermal correction',
    'frozen_adsorbate': 'no thermal correction',
    'fixed_enthalpy_entropy_gas': 'ZPE, enthalpy and entropy from the input',
    'fixed_enthalpy_entropy_adsorbate': 'ZPE, enthalpy and entropy from the '
                                        'input',
    'harmonic_adsorbate': 'harmonic oscillator (ASE HarmonicThermo): ZPE + '
                          'thermal energy - T*S',
    'hindered_adsorbate': 'hindered translator / rotor (ASE HinderedThermo)',
    'simple_electrochemical': '-U per proton-electron pair or electron; '
                              'electrochemical TS: -U + beta*(U - U_ref)',
    'hydrogen_electrode': 'computational hydrogen electrode: G(H+ + e-) = '
                          '1/2 G(H2_g) (- kB*T*ln(10)*pH vs SHE); '
                          'G(OH- - e-) = G(H2O_g) - G(H+ + e-)',
    'double_layer_henry': 'double-layer species: G(gas) + kB*T*ln(55/kH)',
    'generate_echem_TS_energies': 'electrochemical TS: G_TS = G_FS + barrier '
                                  '+ (1 - beta)*(G_IS - G_FS)',
    'grand_canonical': 'grand-canonical DFT: p(U_SHE - U_ref) - p(0) from '
                       'gc_params',
    'static_pressure': 'sets gas pressures from the input (no energy '
                       'change)',
    'concentration_pressure': 'sets gas pressures from concentrations (no '
                              'energy change)',
    'approach_to_equilibrium_pressure': 'sets product pressures from the '
                                        'approach to equilibrium',
}

_THERMAL_TS_AVERAGING = ('harmonic_adsorbate', 'hindered_adsorbate',
                         'zero_point_adsorbate', 'shomate_adsorbate')


@dataclass
class CorrectionTerm:
    """One stage's contribution to a species' free energy (eV).

    ``replaced``: the stage set the correction to ``value`` outright, so
    earlier terms of this species are ``superseded`` and do not count.
    ``parts``: (label, eV) split into ZPE, thermal enthalpy and -T*S when
    the mode records them consistently, otherwise None.
    """
    category: str
    mode: str
    value: float
    replaced: bool = False
    superseded: bool = False
    parts: list = None

    @property
    def description(self):
        return MODE_DESCRIPTIONS.get(self.mode, '')


@dataclass
class SpeciesCorrections:
    """Free energy of one species: G = E + sum of the counted terms."""
    name: str
    kind: str
    E: float           # electronic (formation) energy from the scaler
    terms: list        # CorrectionTerm, in the order they were applied
    G: float           # free energy used by the model (None if not used)
    flags: list = field(default_factory=list)

    @property
    def correction(self):
        return sum(t.value for t in self.terms if not t.superseded)


@dataclass
class CorrectionAnalysis:
    """Result of ``ModelExplainer.explain_corrections`` at one point."""
    descriptors: list
    descriptor_names: list
    temperature: float
    modes: list        # (category, mode) active in the model
    conditions: dict   # voltage, pH, ... when relevant
    species: list      # SpeciesCorrections
    notes: list = field(default_factory=list)
    descriptions: dict = field(default_factory=dict)   # mode -> text

    def get(self, name):
        for s in self.species:
            if s.name == name:
                return s
        raise KeyError(name)

    def as_rows(self):
        """Long format: one dict per species and term."""
        rows = []
        for s in self.species:
            rows.append(dict(species=s.name, kind=s.kind,
                             category='electronic', mode=self._scaler,
                             part='', value=s.E, counted=True))
            for t in s.terms:
                if t.parts:
                    for label, v in t.parts:
                        rows.append(dict(species=s.name, kind=s.kind,
                                         category=t.category, mode=t.mode,
                                         part=label, value=v,
                                         counted=not t.superseded))
                else:
                    rows.append(dict(species=s.name, kind=s.kind,
                                     category=t.category, mode=t.mode,
                                     part='', value=t.value,
                                     counted=not t.superseded))
        return rows

    def species_rows(self):
        """Wide format: one dict per species with E, each correction
        category and G."""
        rows = []
        cats = []
        for c, _ in self.modes:
            if c not in cats:
                cats.append(c)
        for s in self.species:
            row = dict(species=s.name, kind=s.kind, E=s.E)
            for c in cats:
                row[c] = 0.0
            for t in s.terms:
                if not t.superseded:
                    row[t.category] = row.get(t.category, 0.0) + t.value
            row['correction'] = s.correction
            row['G'] = s.G
            row['flags'] = '; '.join(s.flags)
            rows.append(row)
        return rows

    _scaler = 'scaler'

    def __str__(self):
        point = ', '.join('%s = %s' % (n, _fmt(v))
                          for n, v in zip(self.descriptor_names,
                                          self.descriptors))
        lines = ['Free energies at %s   (T = %s K%s)'
                 % (point, _fmt(self.temperature),
                    ''.join(', %s = %s' % (k, v if isinstance(v, str)
                                           else _fmt(v))
                            for k, v in self.conditions.items())),
                 '', 'Corrections applied, in order:']
        for category, mode in self.modes:
            desc = self.descriptions.get(mode, '')
            lines.append('  %-16s %-28s %s' % (category, mode, desc))
        lines += ['  (E: electronic/formation energy from the %s)'
                  % self._scaler]
        for n in self.notes:
            lines.append('  * ' + n)
        for s in self.species:
            lines += ['', '%s (%s)' % (s.name, s.kind)]
            lines.append('  %-44s %9.3f' % ('E', s.E))
            for t in s.terms:
                label = '%s: %s' % (t.category, t.mode)
                if t.superseded:
                    lines.append('  %-44s %9.3f   (superseded)'
                                 % (label, t.value))
                    continue
                note = '   (replaces earlier terms)' if t.replaced else ''
                lines.append('  %-44s %+9.3f%s' % (label, t.value, note))
                shown = [(pl, v) for pl, v in (t.parts or [])
                         if abs(v) >= 5e-4]
                if len(shown) > 1:
                    for plabel, v in shown:
                        lines.append('      %-40s %+9.3f' % (plabel, v))
            if s.G is None:
                lines.append('  %-44s %9s   (species not used)' % ('G', '-'))
            else:
                lines.append('  %-44s %9.3f' % ('G = E + corrections', s.G))
            lines += ['  ! ' + f for f in s.flags]
        return '\n'.join(lines)



@dataclass
class TOFTerm:
    """One elementary step's contribution to a gas's turnover frequency.

    ``sign`` is +1 if the gas is a product of the step as written, -1 if it
    is a reactant. ``count`` is how many times it appears on that side;
    CatMAP's turnover_frequency uses sign * rate regardless of ``count``.
    """
    step: int
    reaction: str
    sign: int
    count: int
    rate: object
    both_sides: bool = False

    @property
    def contribution(self):
        return self.sign * self.rate


@dataclass
class GasTOF:
    """Turnover frequency of one gas (1/s per site; > 0 produced)."""
    name: str
    terms: list            # TOFTerm
    flags: list = field(default_factory=list)
    rate_control: list = None   # (species, degree of rate control)

    @property
    def tof(self):
        return sum(t.contribution for t in self.terms) if self.terms else 0.0

    @property
    def role(self):
        tof = float(self.tof)
        return 'produced' if tof > 0 else 'consumed' if tof < 0 else '-'

    @property
    def equation(self):
        if not self.terms:
            return 'TOF(%s) = 0 (in no elementary step)' % self.name
        return 'TOF(%s) = %s' % (self.name, ' '.join(
            '%s r[%d]' % ('+' if t.sign > 0 else '-', t.step)
            for t in self.terms))

    def shares(self):
        """Fraction of the summed absolute contributions from each term."""
        total = sum(abs(float(t.contribution)) for t in self.terms)
        return [abs(float(t.contribution)) / total if total else 0.0
                for t in self.terms]


@dataclass
class TOFAnalysis:
    """Result of ``ModelExplainer.explain_tof`` at one point."""
    rates: object       # RateAnalysis the TOFs were built from
    gases: list         # GasTOF

    def get(self, name):
        for g in self.gases:
            if g.name == name:
                return g
        raise KeyError(name)

    def as_rows(self):
        """One dict per gas and contributing step."""
        rows = []
        for g in self.gases:
            for t, share in zip(g.terms, g.shares()):
                rows.append(dict(gas=g.name, tof=float(g.tof), step=t.step,
                                 reaction=t.reaction, sign=t.sign,
                                 count=t.count, rate=float(t.rate),
                                 contribution=float(t.contribution),
                                 share=share))
        return rows

    def __str__(self):
        r = self.rates
        point = ', '.join('%s = %s' % (n, _fmt(v))
                          for n, v in zip(r.descriptor_names, r.descriptors))
        lines = ['Turnover frequencies at %s   (T = %s K, 1/s per site)'
                 % (point, _fmt(r.temperature))]
        if r.notes:
            lines += ['What-if:'] + ['  * ' + n for n in r.notes]
        lines += ['Steady state: max |dtheta/dt| = %s 1/s, largest forward/'
                  'reverse rate %s 1/s%s'
                  % (_fmt(r.steady_state_residual), _fmt(r.gross_rate),
                     '' if r.is_steady_state else ' -> NOT at steady state'),
                  '']
        for g in self.gases:
            lines.append('  %-16s %12s   %s' % (g.name, _fmt(g.tof), g.role))
        for g in self.gases:
            lines += ['', '%s: %s = %s 1/s' % (g.name, g.equation,
                                               _fmt(g.tof))]
            for t, share in zip(g.terms, g.shares()):
                lines.append('  step %-3d %-48s %s r = %12s   (%3.0f%%)'
                             % (t.step, t.reaction,
                                '+' if t.sign > 0 else '-', _fmt(t.rate),
                                100 * share))
            if g.rate_control:
                lines.append('  degree of rate control (rate_control map): '
                             + ', '.join('%s %+.2f' % (sp, x)
                                         for sp, x in g.rate_control))
            lines += ['  ! ' + f for f in g.flags]
        return '\n'.join(lines)


@dataclass
class CorrectionStage:
    """One thermodynamic correction stage of the model and its inputs."""
    category: str
    mode: str
    description: str
    parameters: dict          # model attribute -> value the mode reads
    automatic: bool = False   # applied by CatMAP itself, not a *_mode


@dataclass
class ModelSummary:
    """Result of ``ModelExplainer.summarize``: the model as a whole."""
    setup_file: str
    descriptor_names: list
    descriptor_ranges: list
    resolution: object
    scaler: str
    solver: str
    temperature: float
    interaction_model: str
    stages: list               # CorrectionStage, in the order applied
    transition_states: list    # (name, how its energy is obtained)
    prefactors: list           # (expression, [0-based step indices])
    beta: dict                 # 'default' and per-step overrides
    missing_frequencies: list  # (species, consequence)
    notes: list = field(default_factory=list)

    def __str__(self):
        lines = ['Model summary%s' % (': ' + self.setup_file
                                      if self.setup_file else '')]
        ranges = self.descriptor_ranges or [None] * len(self.descriptor_names)
        lines.append('  descriptors      ' + ', '.join(
            '%s %s' % (n, _fmt_param(r) if r is not None else '')
            for n, r in zip(self.descriptor_names, ranges)).strip()
            + ('   (resolution %s)' % (self.resolution,)
               if self.resolution is not None else ''))
        lines.append('  energies         %s' % self.scaler)
        lines.append('  solver           %s' % self.solver)
        if 'temperature' in self.descriptor_names:
            lines.append('  temperature      descriptor')
        else:
            lines.append('  temperature      %s K' % _fmt(self.temperature))
        lines.append('  interactions     %s' % self.interaction_model)
        lines += ['', 'Thermodynamic corrections, in the order applied:']
        for st in self.stages:
            tag = '  (automatic)' if st.automatic else ''
            lines.append('  %-16s %-28s %s%s' % (st.category, st.mode,
                                                st.description, tag))
            for k, v in st.parameters.items():
                lines.append('      %-26s %s' % (k, _fmt_param(v)))
        if self.missing_frequencies:
            lines += ['', 'Species without vibrational frequencies:']
            for name, why in self.missing_frequencies:
                lines.append('  %-16s %s' % (name, why))
        if self.transition_states:
            lines += ['', 'Transition-state energies:']
            for name, how in self.transition_states:
                lines.append('  %-16s %s' % (name, how))
        lines += ['', 'Rate constants: k = prefactor * exp(-G_a/(kB*T))']
        for expr, steps in self.prefactors:
            lines.append('  %-40s steps %s'
                         % (expr, ', '.join(str(i) for i in steps)))
        if self.beta:
            lines.append('  beta (electrochemical symmetry factor): '
                         + ', '.join('%s %s' % (k if k == 'default'
                                                else 'step %s' % k,
                                                _fmt_param(v))
                                     for k, v in self.beta.items()))
        if self.notes:
            lines.append('')
            lines += ['  * ' + n for n in self.notes]
        return '\n'.join(lines)


@dataclass
class PathLevel:
    """One level of an energy path: a state or a transition state."""
    label: str
    kind: str         # 'state' or 'TS'
    step: int         # 0-based step leading to this level (None at start)
    reverse: bool
    E: float          # electronic energy relative to the start (eV)
    G: float          # free energy relative to the start (eV), with
                      # adsorbate interactions when the path includes them
    capped: bool = False   # G_TS raised to max(G_IS, G_FS) by the model
    G0: float = None  # free energy without interactions (only when G
                      # includes them)


@dataclass
class EnergyPath:
    """Result of ``ModelExplainer.energy_path``."""
    descriptors: list
    descriptor_names: list
    temperature: float
    name: str
    steps: list       # as given, 1-based and negative for reverse steps
    levels: list      # PathLevel
    notes: list = field(default_factory=list)
    interactions: bool = False   # G includes adsorbate interactions
    coverages: dict = field(default_factory=dict)   # used for them

    def as_rows(self):
        rows = []
        for i, l in enumerate(self.levels):
            row = dict(level=i, label=l.label, kind=l.kind, step=l.step,
                       reverse=l.reverse, E=l.E, G=l.G,
                       correction=l.G - l.E, capped=l.capped)
            if self.interactions:
                row['G0'] = l.G0
                row['interactions'] = l.G - l.G0
            rows.append(row)
        return rows

    def __str__(self):
        point = ', '.join('%s = %s' % (n, _fmt(v))
                          for n, v in zip(self.descriptor_names,
                                          self.descriptors))
        lines = ['Energy path %s at %s   (T = %s K, eV relative to the '
                 'start)' % (self.name, point, _fmt(self.temperature)), '']
        if self.interactions:
            lines.append('  %-5s %-34s %9s %9s %9s %9s'
                         % ('step', 'state', 'E', 'G0', 'G', 'G - G0'))
        else:
            lines.append('  %-5s %-34s %9s %9s %9s'
                         % ('step', 'state', 'E', 'G', 'G - E'))
        for l in self.levels:
            step = '' if l.step is None else '%d%s' % (
                l.step, 'r' if l.reverse else '')
            label = ('[TS] ' if l.kind == 'TS' else '') + l.label
            flag = '   ! G_TS capped' if l.capped else ''
            if self.interactions:
                lines.append('  %-5s %-34s %9.3f %9.3f %9.3f %+9.3f%s'
                             % (step, label, _z(l.E), _z(l.G0), _z(l.G),
                                _z(l.G - l.G0), flag))
            else:
                lines.append('  %-5s %-34s %9.3f %9.3f %+9.3f%s'
                             % (step, label, _z(l.E), _z(l.G),
                                _z(l.G - l.E), flag))
        lines += ['  * ' + n for n in self.notes]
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

    def _ensure_ready(self):
        """Check the model has been run; prepare a re-loaded one."""
        model = self.model
        if not hasattr(model, '_mpfloat'):
            raise ValueError(
                'Call model.run() before explaining it. For a model loaded '
                'from a .log file of a finished run, run() does not solve '
                'it again.')
        # the mapper looks up solved points in its working maps, which a
        # model re-loaded from a .log file does not have yet
        if not hasattr(model, '_coverage_map'):
            model._coverage_map = list(getattr(model, 'coverage_map', None)
                                       or [])
        if getattr(model, 'use_numbers_solver', False) and \
                not hasattr(model, '_numbers_map'):
            model._numbers_map = list(getattr(model, 'numbers_map', None)
                                      or [])

    # ----------------------------------------------------------- helpers
    def _solve_point(self, descriptors):
        """The mapper's output at a point. A point that was not solved
        before starts from the ``max_initial_guesses`` best solved points;
        if none of them converges, all solved points are tried."""
        model = self.model
        try:
            return model.mapper.get_point_output(descriptors)
        except (ValueError, ZeroDivisionError, ArithmeticError):
            limit = getattr(model, 'max_initial_guesses', None)
            if not limit or limit >= len(model.coverage_map or []):
                raise
        model.max_initial_guesses = None
        try:
            return model.mapper.get_point_output(descriptors)
        finally:
            model.max_initial_guesses = limit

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

    def explain_rates(self, descriptors, coverages=None, rxn_parameters=None,
                      energy_shifts=None, resolve=False):
        """Evaluate every step of the rate calculation at a point.

        By default the steady-state coverages at ``descriptors`` are taken
        from the model's maps when the point has been solved, and solved
        otherwise (as ``model.mapper.get_point_output`` does).

        The optional arguments evaluate "what-if" variations of the model at
        the same point. Gas and site energies, pressures and temperature
        always come from the model.

        :param descriptors: Point in descriptor space, e.g. ``[1.0, 1.75]``.
        :param coverages: Coverages to use instead of the steady state, in
            the order of ``model.index_map()['theta']``. Cannot be combined
            with ``resolve``.
        :param rxn_parameters: Free energies (eV) of the surface species, in
            the order of ``model.index_map()['surface_species']``, to use
            instead of the scaler's. For interacting models, either append
            the flattened n x n interaction matrix or pass only the n
            energies, in which case the model's interaction matrix is used.
        :param energy_shifts: ``{species: shift_eV}`` added to the free
            energies of adsorbates or transition states, e.g.
            ``{'O-CO_s': -0.2}``. Applied on top of ``rxn_parameters`` if
            both are given.
        :param resolve: If True, solve the steady-state coverages for the
            modified energies, starting from the steady state of the
            unmodified model at this point (in up to 16 smaller steps if
            the full change does not converge). If False (default), the
            modified energies are evaluated at the unmodified coverages, so
            the rates are not at steady state (see
            ``RateAnalysis.steady_state_residual``).
        :returns: ``RateAnalysis``; ``print()`` it for a text report, or use
            ``as_rows()`` for a table.
        """
        self._ensure_ready()
        model = self.model
        descriptors = [float(x) for x in descriptors]
        if resolve and coverages is not None:
            raise ValueError('resolve=True solves for the coverages; do not '
                             'pass coverages as well.')
        notes = []
        base_cov = base_numbers = None
        if coverages is None:
            try:
                # the solved point itself when the given one only differs by
                # rounding (0.6 for 0.6000000000000001 of a linspace grid),
                # so that the mapper reuses its coverages
                self._solve_point(self._solved_point(descriptors))
            except (ValueError, ZeroDivisionError, ArithmeticError) as e:
                raise ValueError(
                    'CatMAP could not solve the steady state at %s (%s). '
                    'Points the model solved are in model.coverage_map; '
                    'or pass coverages=...' % (descriptors, e)) from e
            base_cov = list(model._coverage)
            base_numbers = list(getattr(model, '_numbers', None) or [])
        base_params = list(model.scaler.get_rxn_parameters(descriptors))
        params = base_params
        if rxn_parameters is not None:
            params = self._complete_params(rxn_parameters, base_params, notes)
        if energy_shifts:
            params = self._apply_shifts(params, energy_shifts, notes)
        modified = rxn_parameters is not None or bool(energy_shifts)

        if coverages is not None:
            coverages = self._check_coverages(coverages)
            notes.append('coverages supplied (not solved)')
        elif resolve and modified:
            coverages = self._resolve(params, base_params, base_cov,
                                      base_numbers)
            notes.append('coverages re-solved for the modified energies')
        else:
            coverages = base_cov
            if modified:
                notes.append('coverages are the steady state of the '
                             'unmodified energies (not re-solved), so the '
                             'rates are not at steady state')
        gas_energies = list(model._gas_energies)
        site_energies = list(model._site_energies)
        T = float(model.temperature)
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
            entry = dict(
                name=name,
                kind='adsorbate' if i < n_ads else 'transition state',
                G0=float(params[i]), G=float(Gf[i]),
                coverage=float(coverages[i]) if i < n_ads else None)
            if i < n_ads:
                # net production of this adsorbate: zero at steady state
                entry['dtheta_dt'] = float(sum(
                    (rxn[-1].count(name) - rxn[0].count(name)) * step.rate
                    for rxn, step in zip(model.elementary_rxns, steps)))
            species.append(entry)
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
            temperature=T, kBT=kBT, species=species, steps=steps,
            notes=notes)

    # ------------------------------------------------- what-if helpers
    def _complete_params(self, rxn_parameters, base_params, notes):
        """Check the length of user rxn_parameters; add the interaction
        matrix of the model when only the energies are given."""
        names = self.model.index_map()['surface_species']
        n = len(names)
        interacting = self.model.adsorbate_interaction_model not in (
            None, 'ideal')
        params = list(rxn_parameters)
        if len(params) == n:
            if interacting:
                params += list(base_params[n:])
                notes.append('surface free energies supplied '
                             '(rxn_parameters); interaction matrix from the '
                             'model')
            else:
                notes.append('surface free energies supplied '
                             '(rxn_parameters)')
        elif interacting and len(params) == n + n * n:
            notes.append('surface free energies and interaction matrix '
                         'supplied (rxn_parameters)')
        else:
            expected = ('%d (energies only) or %d (energies + %dx%d '
                        'interaction matrix)' % (n, n + n * n, n, n)
                        if interacting else '%d' % n)
            raise ValueError(
                'rxn_parameters has %d values; expected %s, in the order of '
                'model.index_map()["surface_species"]: %s'
                % (len(params), expected, names))
        return params

    def _apply_shifts(self, params, energy_shifts, notes):
        names = self.model.index_map()['surface_species']
        params = list(params)
        for name, shift in energy_shifts.items():
            if name not in names:
                raise ValueError(
                    'energy_shifts: %r is not an adsorbate or transition '
                    'state of this model (gas and site energies cannot be '
                    'shifted). Valid names: %s' % (name, names))
            params[names.index(name)] += shift
            notes.append('%s shifted by %+.3f eV' % (name, shift))
        return params

    def _check_coverages(self, coverages):
        coverages = list(coverages)
        theta = self.model.index_map()['theta']
        if len(coverages) != len(theta):
            raise ValueError(
                'coverages has %d values; expected %d, in the order of '
                'model.index_map()["theta"]: %s'
                % (len(coverages), len(theta), theta))
        return coverages

    def _resolve(self, params, base_params, base_cov, base_numbers):
        """Steady-state coverages for params, continued from the solution
        for base_params; the model's solver state is restored afterwards."""
        import contextlib
        import io
        model = self.model
        numbers = getattr(model, 'use_numbers_solver', False)
        saved = dict((a, getattr(model, a, None))
                     for a in ('_coverage', '_numbers', '_rxn_parameters'))
        guess0 = base_numbers if numbers else base_cov
        last_error = None
        try:
            for n_steps in (1, 2, 4, 8, 16):
                guess = list(guess0)
                cvgs = None
                try:
                    for k in range(1, n_steps + 1):
                        lam = float(k) / n_steps
                        p = [b + lam * (q - b)
                             for b, q in zip(base_params, params)]
                        with contextlib.redirect_stdout(io.StringIO()):
                            cvgs = model.solver.get_coverage(p, c0=guess)
                        if cvgs is None:
                            raise ValueError('solver returned no solution')
                        guess = list(model._numbers) if numbers \
                            else list(cvgs)
                    return list(cvgs)
                except (ValueError, ZeroDivisionError, ArithmeticError) as e:
                    last_error = e
            raise ValueError(
                'Could not solve the steady state for the modified energies '
                '(even in 16 steps from the unmodified solution): %s'
                % last_error)
        finally:
            for a, v in saved.items():
                setattr(model, a, v)

    # ------------------------------------------------------- corrections
    def explain_corrections(self, descriptors):
        """Break every free energy at a point down into its parts.

        For each gas, adsorbate, transition state and site, the free energy
        G used by the model is the electronic (formation) energy E from the
        scaler plus the thermodynamic corrections. This lists the
        contribution of every correction stage in the order
        ``ThermoCorrections`` applied them (gas, adsorbate, electrochemical
        and pressure modes, hydrogen electrode references, ...), and splits
        thermal corrections into ZPE, thermal enthalpy and -T*S where the
        mode records them. Adsorbate-adsorbate interactions are not part of
        these free energies; see ``explain_rates``.

        :param descriptors: Point in descriptor space.
        :returns: ``CorrectionAnalysis``; ``print()`` it for a report, or
            use ``species_rows()`` / ``as_rows()`` for tables.
        """
        self._ensure_ready()
        model = self.model
        descriptors = [float(x) for x in descriptors]
        free = model.scaler.get_free_energies(descriptors)
        electronic = model._electronic_energy_dict
        corrections = model._correction_dict
        components = getattr(model, '_correction_components', None) or []
        T = float(model.temperature)

        # stages that changed an energy, plus the pressure mode (which
        # sets the pressures used in the rate expressions)
        modes = [(c['category'], c['mode']) for c in components
                 if c['changes'] or c['category'] == 'pressure']
        seen = set()
        modes = [m for m in modes if not (m in seen or seen.add(m))]

        idx = model.index_map()
        n_ads = len(model.adsorbate_names)
        order = ([(g, 'gas') for g in idx['gas']] +
                 [(a, 'adsorbate' if i < n_ads else 'transition state')
                  for i, a in enumerate(idx['surface_species'])] +
                 [(st, 'site') for st in idx['site'] if st != 'g'])
        species = []
        for name, kind in order:
            if name not in electronic:
                continue
            terms = []
            for comp in components:
                change = comp['changes'].get(name)
                if change is None:
                    continue
                if change['replaced']:
                    for t in terms:
                        t.superseded = True
                    value = float(change['value'])
                else:
                    value = float(change['delta'])
                term = CorrectionTerm(category=comp['category'],
                                      mode=comp['mode'], value=value,
                                      replaced=change['replaced'])
                if name in comp['terms'] and not change['replaced']:
                    term.parts = _thermal_parts(value, comp['terms'][name], T)
                terms.append(term)
            if name in free:
                G = float(free[name])
            elif kind == 'site':
                G = 0.0   # site_energies default to 0 in the rate expressions
            else:
                G = None
            entry = SpeciesCorrections(
                name=name, kind=kind, E=float(electronic[name]),
                terms=terms, G=G)
            total = corrections.get(name)
            if total is not None:
                missing = float(total) - entry.correction
                if abs(missing) > 1e-9:
                    entry.terms.append(CorrectionTerm(
                        category='other', mode='unattributed',
                        value=missing))
                    entry.flags.append(
                        '%.3f eV of the correction was changed outside the '
                        'recorded stages' % missing)
            elif G is None:
                entry.flags.append('no thermodynamic correction, so the '
                                   'model does not use this species')
            entry.flags += self._species_flags(name, kind, terms)
            species.append(entry)

        conditions = {}
        if 'electrochemical' in getattr(model, 'thermodynamic_corrections',
                                        []):
            for key, attr in (('U', 'voltage'), ('pH', 'pH'),
                              ('scale', 'potential_reference_scale'),
                              ('beta', 'beta')):
                value = getattr(model, attr, None)
                if value is not None:
                    conditions[key] = _as_float(value)
        notes = []
        if getattr(model, 'gas_thermo_mode', None) == 'ideal_gas':
            notes.append('gas free energies are at the 1 bar standard state; '
                         'pressures enter the rate expressions')
        if model.adsorbate_interaction_model not in (None, 'ideal'):
            notes.append('adsorbate-adsorbate interactions are added on top '
                         'of these free energies in the rate expressions '
                         '(see explain_rates)')
        analysis = CorrectionAnalysis(
            descriptors=descriptors,
            descriptor_names=list(model.descriptor_names),
            temperature=T, modes=modes, conditions=conditions,
            species=species, notes=notes)
        analysis._scaler = type(model.scaler).__name__
        for _, mode in modes:
            analysis.descriptions[mode] = self._describe_mode(mode)
        return analysis

    def _describe_mode(self, mode):
        if mode in MODE_DESCRIPTIONS:
            return MODE_DESCRIPTIONS[mode]
        doc = getattr(getattr(self.model.thermodynamics, mode, None),
                      '__doc__', None) or ''
        text = ' '.join(doc.split())
        return text.split('. ')[0].rstrip('.')[:90]

    def _species_flags(self, name, kind, terms):
        model = self.model
        flags = []
        modes = [t.mode for t in terms]
        if kind == 'transition state' and \
                not model.frequency_dict.get(name) and \
                any(m in _THERMAL_TS_AVERAGING for m in modes):
            flags.append('no vibrational frequencies: the thermal correction '
                         'is the average of its initial and final states')
        if 'generate_echem_TS_energies' in modes:
            try:
                step, barrier = name.split('_')[0].split('-')[1:3]
                step = int(step)
                beta = model.rxn_options_dict['beta'].get(step, model.beta)
                flags.append(
                    'generated transition state of step %d (%s): barrier '
                    '%s eV, beta = %s, from the pH-independent free '
                    'energies of its initial and final states'
                    % (step, _rxn_text(model.elementary_rxns[step]),
                       barrier, float(beta)))
            except (ValueError, IndexError, KeyError, AttributeError):
                pass
        if 'harmonic_adsorbate' in modes and \
                getattr(model, 'max_entropy_per_mode', None):
            cutoffs = getattr(model, '_freq_cutoffs', {}) or {}
            nu_min = cutoffs.get(float(model.temperature))
            if nu_min is not None:
                try:
                    nu_min = float(nu_min[0])
                except (TypeError, IndexError):
                    nu_min = float(nu_min)
                n = sum(1 for nu in (model.frequency_dict.get(name) or [])
                        if abs(float(nu) - nu_min) < 1e-12)
                if n:
                    flags.append('%d frequencies at the max_entropy_per_mode '
                                 'cutoff of %.1f meV' % (n, nu_min * 1000))
        return flags

    # -------------------------------------------------------------- TOF
    def explain_tof(self, descriptors, gases=None, **what_if):
        """Break the turnover frequency of each gas down into its steps.

        Follows CatMAP's ``turnover_frequency``: for every elementary step
        with the gas in its initial state the net rate is subtracted, and
        for every step with the gas in its final state it is added (once,
        whatever the stoichiometric coefficient). Positive values are
        production, negative consumption.

        :param descriptors: Point in descriptor space.
        :param gases: Names of the gases to explain (default: all).
        :param what_if: ``coverages``, ``rxn_parameters``, ``energy_shifts``
            or ``resolve``, passed on to ``explain_rates``.
        :returns: ``TOFAnalysis``; ``print()`` it for a report.
        """
        model = self.model
        rates = self.explain_rates(descriptors, **what_if)
        names = list(model.gas_names)
        if gases is None:
            gases = names
        elif isinstance(gases, str):
            gases = [gases]
        unknown = [g for g in gases if g not in names]
        if unknown:
            raise ValueError('Not gases of this model: %s. Gases: %s'
                             % (unknown, names))
        rate_control = None if rates.notes else self._lookup_map(
            'rate_control', rates.descriptors)
        species_names = model.index_map()['surface_species']

        result = []
        for gas in gases:
            terms, flags = [], []
            for step, rxn in zip(rates.steps, model.elementary_rxns):
                if gas in rxn[0]:
                    sign, count = -1, rxn[0].count(gas)
                elif gas in rxn[-1]:
                    sign, count = 1, rxn[-1].count(gas)
                else:
                    continue
                term = TOFTerm(step=step.index, reaction=step.reaction,
                               sign=sign, count=count, rate=step.rate,
                               both_sides=gas in rxn[0] and gas in rxn[-1])
                terms.append(term)
                if count > 1:
                    flags.append(
                        'step %d has %d %s on its %s side, but '
                        'turnover_frequency counts its rate once (the '
                        'actual amount is %d x r)'
                        % (term.step, count, gas,
                           'initial' if sign < 0 else 'final', count))
                if term.both_sides:
                    flags.append('step %d has %s on both sides; '
                                 'turnover_frequency counts it as a '
                                 'reactant only' % (term.step, gas))
            entry = GasTOF(name=gas, terms=terms, flags=flags)
            residual = rates.steady_state_residual
            if terms and residual > 0 and \
                    abs(float(entry.tof)) < 10 * residual:
                flags.append(
                    '|TOF| is below 10 x the steady-state residual (%s 1/s), '
                    'so the solver does not resolve it' % _fmt(residual))
            if rate_control is not None:
                drc = list(rate_control[names.index(gas)])
                pairs = sorted(zip(species_names, [float(x) for x in drc]),
                               key=lambda p: -abs(p[1]))
                entry.rate_control = [p for p in pairs if abs(p[1]) >= 0.01][:5]
            result.append(entry)
        self._check_tof(rates, result)
        return TOFAnalysis(rates=rates, gases=result)

    def _solved_point(self, descriptors):
        """The point of the coverage map within 1e-9 of ``descriptors``
        (as ``_lookup_map``), or ``descriptors``."""
        for pt, _ in getattr(self.model, 'coverage_map', None) or []:
            if len(pt) == len(descriptors) and all(
                    abs(float(a) - float(b)) < 1e-9
                    for a, b in zip(pt, descriptors)):
                return list(pt)
        return descriptors

    def _lookup_map(self, variable, descriptors):
        """Value of an output map at exactly this point, or None."""
        mapp = getattr(self.model, variable + '_map', None)
        for pt, value in mapp or []:
            if len(pt) == len(descriptors) and all(
                    abs(float(a) - float(b)) < 1e-9
                    for a, b in zip(pt, descriptors)):
                return value
        return None

    def _check_tof(self, rates, gases):
        """Compare with the solver's own turnover_frequency."""
        model = self.model
        saved = getattr(model, '_turnover_frequency', None)
        try:
            ref = model.solver.get_turnover_frequency(
                [], rates=[s.rate for s in rates.steps])
        finally:
            model._turnover_frequency = saved
        for g in gases:
            a = float(g.tof)
            b = float(ref[list(model.gas_names).index(g.name)])
            if abs(a - b) > 1e-8 * max(abs(a), abs(b)):
                warnings.warn('ModelExplainer: turnover frequency of %s '
                              'differs from the solver (%s vs %s)'
                              % (g.name, a, b))

    def _check_against_solver(self, params, coverages, kfs, krs):
        solver = self.model.solver
        solver.get_rate_constants(list(params), coverages)
        for a, b in zip(list(kfs) + list(krs),
                        list(solver._kf) + list(solver._kr)):
            if abs(a - b) > 1e-8 * max(abs(a), abs(b)):
                warnings.warn('ModelExplainer: rate constants differ from '
                              'the solver (%s vs %s)' % (a, b))
                return

    # ---------------------------------------------------------- summary
    def summarize(self):
        """Model-wide summary of how energies and rates are obtained.

        Lists the thermodynamic correction modes in the order they are
        applied with the model settings each one reads (temperature,
        pressures, voltage, pH, beta, ...), species without vibrational
        frequencies, how every transition-state energy is obtained, and the
        prefactor of every step. Unlike the other reports it does not need a
        descriptor point.

        :returns: ``ModelSummary``; ``print()`` it for a report.
        """
        self._ensure_ready()
        model = self.model
        stages = []
        configured = list(getattr(model, 'thermodynamic_corrections', [])
                          or [])
        for category in configured:
            mode = getattr(model, category + '_thermo_mode', None)
            if mode:
                stages.append(CorrectionStage(
                    category, mode, self._describe_mode(mode),
                    self._mode_parameters(mode)))
        pressure = getattr(model, 'pressure_mode', None)
        if pressure:
            mode = pressure + '_pressure'
            stages.append(CorrectionStage(
                'pressure', mode, self._describe_mode(mode),
                self._mode_parameters(mode)))
        # stages CatMAP adds itself (hydrogen electrode references, ...),
        # as recorded during the last evaluation of the corrections
        known = {s.mode for s in stages}
        for comp in getattr(model, '_correction_components', None) or []:
            if comp['mode'] not in known and comp['changes']:
                known.add(comp['mode'])
                stages.append(CorrectionStage(
                    comp['category'], comp['mode'],
                    self._describe_mode(comp['mode']),
                    self._mode_parameters(comp['mode']), automatic=True))

        idx = model.index_map()
        prefactors = []
        for i in range(len(model.elementary_rxns)):
            expr = idx['prefactor'][i] if i < len(idx['prefactor']) \
                else 'kB*T/h'
            for entry in prefactors:
                if entry[0] == expr:
                    entry[1].append(i)
                    break
            else:
                prefactors.append((expr, [i]))

        beta = {}
        if 'electrochemical' in configured:
            beta['default'] = getattr(model, 'beta', None)
            per_step = (getattr(model, 'rxn_options_dict', None)
                        or {}).get('beta', {}) or {}
            if beta['default'] is not None:
                beta['default'] = float(beta['default'])
            for i, b in sorted(per_step.items()):
                if b is not None and b != beta['default']:
                    beta[i] = float(b)

        notes = []
        if getattr(model, 'gas_thermo_mode', None) == 'ideal_gas':
            notes.append('gas free energies are at the 1 bar standard '
                         'state; pressures enter the rate expressions')
        notes.append('transition states are capped in the rate constants: '
                     'G_TS = max(G_IS, G_TS, G_FS)')
        solver = type(model.solver).__name__
        if getattr(model, 'use_numbers_solver', False):
            solver += ' (numbers solver)'
        interactions = model.adsorbate_interaction_model or 'ideal'
        if interactions != 'ideal':
            interactions += ' (interaction_strength = %s)' % _fmt_param(
                _as_float(getattr(model, 'interaction_strength', None)))
        return ModelSummary(
            setup_file=getattr(model, 'setup_file', None) or '',
            descriptor_names=list(model.descriptor_names),
            descriptor_ranges=[[float(x) for x in r] for r in
                               (getattr(model, 'descriptor_ranges', None)
                                or [])],
            resolution=getattr(model, 'resolution', None),
            scaler=type(model.scaler).__name__, solver=solver,
            temperature=float(model.temperature),
            interaction_model=interactions, stages=stages,
            transition_states=self._transition_state_sources(),
            prefactors=prefactors, beta=beta,
            missing_frequencies=self._missing_frequencies(configured),
            notes=notes)

    # model attributes that describe the network, not settings of a mode
    _STRUCTURAL = {
        'adsorbate_names', 'gas_names', 'transition_state_names',
        'site_names', 'species_definitions', 'frequency_dict',
        'thermodynamic_variables', 'rxn_options_dict', 'force_recompilation',
        'force_recalculation', 'scaler', 'global_reactions',
        'elementary_rxns', 'echem_transition_state_names', 'pressure_mode',
        'thermodynamic_corrections', 'pressure', 'descriptor_names'}

    def _mode_parameters(self, mode, _seen=None):
        """Model settings the correction method ``mode`` reads."""
        import inspect
        model = self.model
        cls = type(model.thermodynamics)
        func = getattr(cls, mode, None)
        if func is None:
            return {}
        try:
            src = inspect.getsource(func)
        except (OSError, TypeError):
            return {}
        seen = _seen if _seen is not None else {mode}
        params = {}
        for name in re.findall(r'self\.([A-Za-z]\w*)', src):
            if name in params or name in self._STRUCTURAL:
                continue
            attr = getattr(cls, name, None)
            if callable(attr):
                # another correction method this one builds on
                if name not in seen and (name in MODE_DESCRIPTIONS or
                                         name.endswith(('_electrochemical',
                                                        '_gas', '_adsorbate',
                                                        '_pressure'))):
                    seen.add(name)
                    for k, v in self._mode_parameters(name, seen).items():
                        params.setdefault(k, v)
                continue
            if name in model.descriptor_names:
                # its value is whatever point was evaluated last
                params[name] = 'descriptor (varies over the map)'
                continue
            if name == 'gas_pressures':
                pressures = getattr(model, 'gas_pressures', None)
                if pressures is not None:
                    params[name] = dict(zip(model.gas_names,
                                            [float(p) for p in pressures]))
                continue
            value = _simple_value(getattr(model, name, None))
            if value is not None:
                # settings of the correction modes are physical quantities
                # (temperature, voltage, ...) even when written as 500 or 0
                params[name] = _as_float(value)
        return params

    def _transition_state_sources(self):
        model = self.model
        constraints = getattr(model, 'scaling_constraint_dict', None) or {}
        echem = set(getattr(model, 'echem_transition_state_names', None)
                    or [])
        scaler = type(model.scaler).__name__
        out = []
        for ts in model.transition_state_names:
            if ts in echem:
                how = ('generated electrochemical TS: G_FS + barrier + '
                       '(1 - beta)*(G_IS - G_FS)')
            elif scaler != 'GeneralizedLinearScaler':
                how = 'from the %s' % scaler
            elif isinstance(constraints.get(ts), list):
                how = 'linear in the descriptors (scaling_constraint_dict)'
            elif ts in constraints:
                how = 'scaling: %s' % constraints[ts]
            else:
                how = 'scaling: %s (transition_state_scaling_mode)' % \
                    getattr(model, 'transition_state_scaling_mode', None)
            out.append((ts, how))
        return out

    def _missing_frequencies(self, configured):
        model = self.model
        need = {'ideal_gas', 'harmonic_adsorbate', 'hindered_adsorbate',
                'zero_point_gas', 'zero_point_adsorbate'}
        out = []
        groups = [('gas', model.gas_names), ('adsorbate',
                                             model.adsorbate_names),
                  ('adsorbate', model.transition_state_names)]
        echem = set(getattr(model, 'echem_transition_state_names', None)
                    or [])
        for category, names in groups:
            mode = getattr(model, category + '_thermo_mode', None)
            if category not in configured or mode not in need:
                continue
            for name in names:
                if model.frequency_dict.get(name) or name in echem:
                    continue
                if name in model.transition_state_names and \
                        mode in _THERMAL_TS_AVERAGING:
                    why = ('thermal correction is the average of its '
                           'initial and final states')
                elif name in getattr(model, 'electrochemical_species', []) \
                        or name in ('pe_g', 'ele_g', 'H_g', 'OH_g'):
                    continue
                else:
                    why = 'no %s correction (%s)' % (
                        'thermal', mode)
                out.append((name, why))
        return out

    # -------------------------------------------------------- rate graph
    def rate_graph(self, descriptors=None, step=None, gas=None,
                   sites=False, **what_if):
        """Dependency graph from the model inputs to the rates and TOFs.

        Nodes are the quantities of the rate calculation, in stages:
        inputs (descriptors, temperature), electronic energies E, free
        energies G, G' with adsorbate interactions, the initial,
        transition and final state energies of each step, barriers, rate
        constants, rates and turnover frequencies. An edge means "is used
        to compute" and names the operation (correction mode, sum, max,
        ...). The steady-state coverages are one node with ``feedback``
        edges.

        Inputs to free energies come from the scaler and the recorded
        thermodynamic corrections; free energies to rates are read from
        the compiled ``rate_constants`` and ``elementary_rates`` functions,
        and rates to TOFs follow ``explain_tof``.

        :param descriptors: Point for the node values. Without it the graph
            has no values; its structure is taken at the model's first
            solved point.
        :param step: Only this step's rate (0-based, as in
            ``explain_rates``) and what it is computed from. A list for
            several steps.
        :param gas: Only this gas's TOF and what it is computed from. A list
            for several gases. Combined with ``step``, the union.
        :param sites: Include the energies of empty sites even when they
            are 0 (the usual case); by default those are left out.
        :param what_if: ``energy_shifts``, ``coverages``, ``rxn_parameters``
            or ``resolve``, as for ``explain_rates``.
        :returns: ``RateGraph``; ``print()`` it for a text listing, or use
            ``to_dot()``, ``to_mermaid()``, ``to_networkx()`` or
            ``render(filename)``.
        """
        from .rate_graph import build_rate_graph
        return build_rate_graph(self, descriptors, step=step, gas=gas,
                                sites=sites, **what_if)

    def mechanism_graph(self, descriptors=None, mechanism=None,
                        sites=False, hide=(), **what_if):
        """Reaction network: species and elementary steps as nodes.

        Edges go from the reactants of each step to the step and from the
        step to its products (``x 2`` for two of a species); species on
        both sides of a step are left out. At a point the nodes carry the
        steady state (coverages, gas pressures and net production, net
        rates and barriers of the steps), arrows follow the net direction
        of each step and the line width its net rate.

        :param descriptors: Point for the values. Without it the graph is
            the structure only, and does not need a solved model.
        :param mechanism: Only the steps of this entry of
            ``model.rxn_mechanisms``, or a list of steps in the same form
            (1-based, negative for a step run in reverse).
        :param sites: Include the free sites as species.
        :param hide: Species to leave out of the drawing, e.g. ``'pe_g'``
            or ``['ele_g', 'H2O_g']`` for species that take part in most
            steps; each step lists the ones it consumes or releases.
        :param what_if: ``energy_shifts``, ``coverages``,
            ``rxn_parameters`` or ``resolve``, as for ``explain_rates``.
        :returns: ``MechanismGraph``; ``print()`` it for a text listing,
            or use ``to_dot()``, ``to_mermaid()``, ``to_networkx()`` or
            ``render(filename)``.
        """
        from .mechanism_graph import build_mechanism_graph
        return build_mechanism_graph(self.model, self, descriptors,
                                     mechanism=mechanism, sites=sites,
                                     hide=hide, **what_if)

    def plot_mechanism_graph(self, descriptors=None, mechanism=None,
                             ax=None, sites=False, hide=(), direction='TB',
                             annotate=None, layout_from=None, **what_if):
        """Plot the reaction network of ``mechanism_graph`` with matplotlib.

        Gases are boxes (consumed at the top, produced at the bottom),
        adsorbates are filled by their coverage and steps are numbered
        circles; each step and its arrows are colored and widened by its
        net rate, in its net direction. Colorbars give the scales. No
        Graphviz is needed.

        :param descriptors: Point for the values (default: the structure
            only).
        :param mechanism, sites, hide, what_if: as for ``mechanism_graph``.
        :param ax: Axes to draw on (default: a new figure).
        :param direction: ``'TB'`` (top to bottom) or ``'LR'``.
        :param annotate: ``'rate'``, ``'barrier'`` or ``'both'`` to write
            the net rate or barriers next to each step.
        :param layout_from: Where to take the positions from, so that plots
            at different points line up (by default the layout follows the
            directions of the steps at the point): ``'structure'`` for the
            steps as written, the descriptors of another point, or a
            ``MechanismGraph``.
        :returns: the axes.
        """
        from .mechanism_graph import MechanismGraph
        if isinstance(layout_from, str) and layout_from != 'structure':
            raise ValueError("layout_from is 'structure', a point or a "
                             "MechanismGraph, got %r" % (layout_from,))
        if layout_from is not None and \
                not isinstance(layout_from, MechanismGraph):
            layout_from = self.mechanism_graph(
                None if isinstance(layout_from, str) else layout_from,
                mechanism=mechanism, sites=sites, hide=hide)
        graph = self.mechanism_graph(descriptors, mechanism=mechanism,
                                     sites=sites, hide=hide, **what_if)
        return graph.plot(ax=ax, direction=direction, annotate=annotate,
                          layout_from=layout_from)

    # ------------------------------------------------------ energy path
    def _has_interactions(self):
        return self.model.adsorbate_interaction_model not in (None, 'ideal')

    def _rate_free_energies(self, descriptors, interactions, what_if):
        """Free energies at a point for the path and correction plots.

        Returns (G, G0, rates): G the free energies to use, G0 the same
        without adsorbate interactions when G includes them (else None),
        and the RateAnalysis they came from (None when not needed, i.e.
        without interactions and what-if options, where the scaler's free
        energies are used and no steady state is needed).
        """
        if interactions is None:
            interactions = self._has_interactions()
        elif interactions and not self._has_interactions():
            interactions = False   # nothing to add
        if not interactions and not what_if:
            G = dict(self.model.scaler.get_free_energies(descriptors))
            return G, None, None
        rates = self.explain_rates(descriptors, **what_if)
        # electronic energies of this point for the caller (re-solving can
        # evaluate the model elsewhere)
        self.model.scaler.get_free_energies(descriptors)
        G0 = {s['name']: (s['G'] if s['G0'] is None else s['G0'])
              for s in rates.species}
        if not interactions:
            return G0, None, rates
        G = {s['name']: s['G'] for s in rates.species}
        return G, G0, rates

    def energy_path(self, descriptors, mechanism=None, interactions=None,
                    **what_if):
        """Electronic and free energies along a sequence of steps.

        :param descriptors: Point in descriptor space.
        :param mechanism: Name of an entry of ``model.rxn_mechanisms``, or
            a list of steps in the same form (1-based, negative for a step
            run in reverse). Default: the first mechanism of the model, or
            all steps in order.
        :param interactions: Include adsorbate-adsorbate interactions at
            the steady-state coverages in G, as in the rate expressions, so
            that every barrier on the path is the G_af of ``explain_rates``.
            Default: True for models with interactions. The free energies
            without interactions are then given as ``G0``. Needs the point
            to be solved (or ``coverages=...``).
        :param what_if: ``energy_shifts``, ``coverages``,
            ``rxn_parameters`` or ``resolve``, as for ``explain_rates``.
        :returns: ``EnergyPath``. ``G`` follows the model, including the
            transition-state cap; ``E`` is the electronic energy without
            any correction. Gas pressures are not included.
        """
        self._ensure_ready()
        model = self.model
        descriptors = [float(x) for x in descriptors]
        mechanisms = getattr(model, 'rxn_mechanisms', None) or {}
        if mechanism is None:
            if mechanisms:
                name = list(mechanisms)[0]
                steps = list(mechanisms[name])
            else:
                name = 'all steps'
                steps = list(range(1, len(model.elementary_rxns) + 1))
        elif isinstance(mechanism, str):
            if mechanism not in mechanisms:
                raise ValueError('No mechanism %r; the model defines %s'
                                 % (mechanism, list(mechanisms) or 'none'))
            name, steps = mechanism, list(mechanisms[mechanism])
        else:
            steps = list(mechanism)
            name = {tuple(v): k for k, v in mechanisms.items()}.get(
                tuple(steps), 'steps %s' % steps)
        n = len(model.elementary_rxns)
        for st in steps:
            if not isinstance(st, (int,)) or st == 0 or abs(st) > n:
                raise ValueError('Steps are 1-based (negative for reverse) '
                                 'and between 1 and %d, got %r' % (n, st))
        G, G0, rates = self._rate_free_energies(descriptors, interactions,
                                                what_if)
        E = dict(model._electronic_energy_dict)

        def energy(state, d):
            return float(model.get_state_energy(state, d)) if state else None

        def top(g_is, g_ts, g_fs):
            # the model's transition-state cap
            return max(g_is, g_fs, g_ts) if g_ts is not None else None

        tracks = {'E': E, 'G': G}
        if G0 is not None:
            tracks['G0'] = G0
        levels = []
        level = {k: 0.0 for k in tracks}
        for k, st in enumerate(steps):
            i, reverse = abs(st) - 1, st < 0
            rxn = model.elementary_rxns[i]
            IS, FS = rxn[0], rxn[-1]
            TS = rxn[1] if len(rxn) == 3 and rxn[1] else None
            if reverse:
                IS, FS = FS, IS
            if k == 0:
                levels.append(PathLevel(' + '.join(IS), 'state', None,
                                        False, 0.0, 0.0,
                                        G0=0.0 if G0 is not None else None))
            ts_level, fs_level = {}, {}
            capped = False
            for key, d in tracks.items():
                g_is, g_fs, g_ts = energy(IS, d), energy(FS, d), \
                    energy(TS, d)
                if TS:
                    # the electronic energy is shown as it is, uncapped
                    g_top = g_ts if key == 'E' else top(g_is, g_ts, g_fs)
                    ts_level[key] = level[key] + g_top - g_is
                    if key == 'G':
                        capped = g_ts < g_top - 1e-12
                level[key] += g_fs - g_is
                fs_level[key] = level[key]
            if TS:
                levels.append(PathLevel(
                    ' + '.join(TS), 'TS', i, reverse, ts_level['E'],
                    ts_level['G'], capped=capped, G0=ts_level.get('G0')))
            levels.append(PathLevel(' + '.join(FS), 'state', i, reverse,
                                    fs_level['E'], fs_level['G'],
                                    G0=fs_level.get('G0')))
        coverages = {}
        if G0 is not None:
            coverages = {s['name']: s['coverage'] for s in rates.species
                         if s['kind'] == 'adsorbate'}
            notes = ['E: electronic (formation) energies; G: free energies '
                     'in the rate expressions, with adsorbate interactions '
                     'at the steady-state coverages (%s); G0: the same '
                     'without interactions. Gases at 1 bar.'
                     % ', '.join('theta(%s) = %s' % (sp, _fmt(c))
                                 for sp, c in coverages.items())]
        else:
            notes = ['E: electronic (formation) energies; G: free energies '
                     'with all corrections (gases at 1 bar%s)'
                     % (', no adsorbate interactions'
                        if self._has_interactions() else '')]
        if rates is not None and rates.notes:
            notes += ['what-if: ' + n for n in rates.notes]
        if any(l.capped for l in levels):
            notes.append('capped: the transition state lies below its '
                         'initial or final state, so the model raises it '
                         'to max(G_IS, G_FS)')
        return EnergyPath(descriptors=descriptors,
                          descriptor_names=list(model.descriptor_names),
                          temperature=float(model.temperature), name=name,
                          steps=steps, levels=levels, notes=notes,
                          interactions=G0 is not None, coverages=coverages)

    def plot_energy_path(self, descriptors, mechanism=None, ax=None,
                         labels=True, interactions=None, **what_if):
        """Plot electronic (E) and free (G) energies along a mechanism.

        For models with interactions G includes them at the steady-state
        coverages, and the free energy without them is drawn as a thin
        line, so the gap between the two is what the interactions add.
        The gap between E and G is the sum of all corrections. See
        ``energy_path`` for the arguments. Returns the matplotlib axes.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from .style import get_colors, style_context
        path = self.energy_path(descriptors, mechanism,
                                interactions=interactions, **what_if)
        with style_context('default'):
            if ax is None:
                fig, ax = plt.subplots(figsize=(7, 4))
            color_G, color_E = get_colors(4)[3], '#777777'
            states = [l for l in path.levels if l.kind == 'state']
            # key, color, line style of the bars, line width, label
            tracks = [('G', color_G, '-', 2.5,
                       'G (with interactions)' if path.interactions
                       else 'G (free energy)')]
            if path.interactions:
                tracks.append(('G0', color_G, ':', 1.5,
                               'G without interactions'))
            tracks.append(('E', color_E, '--', 2.5, 'E (electronic energy)'))
            for key, color, ls, lw, label in tracks:
                curve_ls = '-' if ls == '-' else ls
                x0 = 0
                first = True
                prev = None
                pending_ts = None
                for l in path.levels:
                    y = getattr(l, key)
                    if l.kind == 'TS':
                        pending_ts = l
                        continue
                    if prev is not None:
                        xs = np.linspace(x0 - 1 + 0.35, x0 - 0.35, 30)
                        y0 = getattr(prev, key)
                        if pending_ts is not None:
                            yt = getattr(pending_ts, key)
                            t = np.linspace(0, 1, 30)
                            # rise to the TS and fall to the next state
                            ys = np.where(
                                t < 0.5,
                                y0 + (yt - y0) * (1 - (1 - 2 * t) ** 2),
                                y + (yt - y) * (1 - (2 * t - 1) ** 2))
                            ax.plot(xs, ys, color=color, ls=curve_ls,
                                    lw=1.2 if key != 'G0' else 1.0)
                            if pending_ts.capped and key == 'G':
                                ax.plot(xs[15], yt, 'x', color=color)
                        else:
                            ax.plot([xs[0], xs[-1]], [y0, y], color=color,
                                    ls=':', lw=1)
                    ax.plot([x0 - 0.35, x0 + 0.35], [y, y], color=color,
                            ls=ls, lw=lw, label=label if first else None)
                    first = False
                    prev, pending_ts = l, None
                    x0 += 1
            if labels:
                ax.set_xticks(range(len(states)))
                ax.set_xticklabels([l.label for l in states], rotation=30,
                                   ha='right', fontsize='small')
            else:
                ax.set_xticks([])
            ax.set_ylabel('energy relative to the start (eV)')
            point = ', '.join('%s = %s' % (n, _fmt(v)) for n, v in
                              zip(path.descriptor_names, path.descriptors))
            ax.set_title('%s at %s' % (path.name, point), fontsize='medium')
            ax.legend(fontsize='small', frameon=False)
            ax.figure.tight_layout()
        return ax

    def plot_corrections(self, descriptors, species=None, ax=None,
                         interactions=None, **what_if):
        """Plot what each correction adds to every free energy.

        One row per species (its electronic energy E is given next to the
        name): every correction term is a bar colored by its category,
        positive terms stacked to the right of 0 and negative terms to the
        left, and the diamond marks the total, G - E. Superseded terms are
        left out, as in ``explain_corrections``.

        For models with interactions, the interaction energy of each
        adsorbate and transition state at the steady-state coverages is
        added as an ``interactions`` bar (its coverage is given next to the
        name), so G is the free energy in the rate expressions. An
        ``energy_shifts`` what-if adds a ``what-if shift`` bar.

        :param descriptors: Point in descriptor space.
        :param species: Names to show (default: every species the model
            uses, without sites).
        :param interactions: Include the interactions (default: True for
            models with interactions). Needs the point to be solved (or
            ``coverages=...``).
        :param what_if: ``energy_shifts``, ``coverages``,
            ``rxn_parameters`` or ``resolve``, as for ``explain_rates``.
        :returns: the matplotlib axes.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        from .style import get_colors, style_context
        analysis = self.explain_corrections(descriptors)
        G, G0, rates = self._rate_free_energies(
            [float(x) for x in descriptors], interactions, what_if)
        if species is None:
            rows = [s for s in analysis.species
                    if s.G is not None and s.kind != 'site']
        else:
            rows = [analysis.get(name) for name in species]
        coverage = {}
        if rates is not None:
            coverage = {s['name']: s['coverage'] for s in rates.species
                        if s['kind'] == 'adsorbate'}
        # bars of each row: (category, eV), in the order applied
        bars = {}
        for s in rows:
            terms = [(t.category, t.value) for t in s.terms
                     if not t.superseded and t.value]
            if rates is not None and s.name in G:
                base = (G0 if G0 is not None else G)[s.name]
                if abs(base - s.G) > 1e-9:
                    terms.append(('what-if shift', base - s.G))
                if G0 is not None and abs(G[s.name] - base) > 1e-9:
                    terms.append(('interactions', G[s.name] - base))
            bars[s.name] = terms
        categories = []    # only those that draw a bar
        for s in rows:
            for c, _ in bars[s.name]:
                if c not in categories:
                    categories.append(c)
        # the same color for a category in every plot
        fixed = ['gas', 'adsorbate', 'electrochemical', 'pressure', 'other',
                 'interactions', 'what-if shift']
        palette = get_colors(len(fixed) + len(categories))
        extra = [c for c in categories if c not in fixed]
        colors = {c: palette[fixed.index(c)] if c in fixed
                  else palette[len(fixed) + extra.index(c)]
                  for c in categories}
        with style_context('default'):
            if ax is None:
                fig, ax = plt.subplots(figsize=(7, 0.35 * len(rows) + 1.4))
            for y, s in enumerate(rows):
                # positive terms stack to the right of 0, negative ones to
                # the left, so that none hides another
                right = left = 0.0
                for c, v in bars[s.name]:
                    start = right if v > 0 else left
                    ax.barh(y, v, left=start, height=0.6, color=colors[c],
                            edgecolor='white', linewidth=0.5)
                    if v > 0:
                        right += v
                    else:
                        left += v
                total = sum(v for _, v in bars[s.name])
                ax.plot([total], [y], 'D', color='k', ms=4, mfc='white')
            ax.axvline(0, color='k', lw=0.8)
            ax.use_sticky_edges = False
            ax.margins(x=0.05)
            ax.set_yticks(range(len(rows)))
            labels = []
            for s in rows:
                text = '%s  (E = %.2f' % (s.name, s.E)
                if G0 is not None and s.name in coverage:
                    text += ', theta = %.2f' % coverage[s.name]
                labels.append(text + ')')
            ax.set_yticklabels(labels, fontsize='small')
            ax.invert_yaxis()
            ax.set_xlabel('correction to E (eV)')
            point = ', '.join('%s = %s' % (n, _fmt(v)) for n, v in
                              zip(analysis.descriptor_names,
                                  analysis.descriptors))
            ax.set_title('G = E + corrections%s at %s'
                         % (' + interactions' if G0 is not None else '',
                            point), fontsize='medium')
            handles = [Patch(color=colors[c], label=c) for c in categories]
            handles.append(Line2D([], [], marker='D', ls='', color='k',
                                  ms=4, mfc='white', label='G - E'))
            ax.legend(handles=handles, fontsize='small', frameon=False,
                      loc='center left', bbox_to_anchor=(1.0, 0.5))
            ax.figure.tight_layout()
        return ax
