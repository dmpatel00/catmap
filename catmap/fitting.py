"""Fit the energies of a model to measured rates, currents and coverages.

    from catmap import ReactionModel
    from catmap.fitting import Fit

    model = ReactionModel(setup_file='CO_oxidation.mkm')
    fit = Fit(model, 'rates.csv', parameters=0.1, site_density_factor=2)
    result = fit.run()
    print(result.summary())
    result.apply(model)

Every row of the data is a steady state at its own conditions. The energies
of the model are the starting point, and each may move away from its value by
about its expected error: the fit minimizes

    sum(((model - measured)/error)**2) + sum((shift/expected error)**2).

The steady states and their derivatives come from Float64Solver, whatever
solver the model itself uses. The model is not changed by a fit, only by
:meth:`FitResult.apply`. See the documentation page "Fitting to experimental
data" for the format of the data.
"""
import contextlib
import copy
import csv
import inspect
import io
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import pearsonr

from catmap.dual import Dual, value
from catmap.solvers.float64_solver import Float64Solver, Point, Solution

SITE_DENSITY = 'log10(site density)'
_CONDITIONS = ('temperature', 'voltage', 'pH', 'pressure', 'logPressure')
_ELECTRON = 1.602176634e-19  # C
_LN10 = math.log(10)


class NumpyBackend:
    """Steady states and derivatives for many rows with Float64Solver.

    A backend has one method, evaluate(), which gets all rows together, so
    that another one can solve them as a batch.
    """

    def __init__(self, model):
        self.model = model
        self.solver = model.solver

    def evaluate(self, inputs, directions=None, start=None):
        """Solve n rows.

        :param inputs: dictionary of arrays with one line per row:
            'parameters' (energies and interaction parameters, as passed to
            the solver), 'gas_energies', 'site_energies', 'temperature' and
            'ln_p' (-inf for a pressure of 0)
        :param directions: how 'parameters' change with each of the m fitted
            quantities, an array (n, number of parameters, m)
        :param start: ln(coverages) to start from (n, number of species), with
            nan in rows without a guess

        :returns: dictionary with 'ln_theta' (n, species) for the adsorbates
            and then the free sites, 'production' (n, gases) per site and
            second, 'solved' (n,) and, with directions, 'd_ln_theta' and
            'd_production', which have m as last axis.
        """
        s = self.solver
        net = s._float64_network
        n = len(inputs['temperature'])
        n_species = len(net.adsorbates) + len(net.sites)
        out = {'ln_theta': np.full((n, n_species), np.nan),
               'production': np.full((n, len(net.gases)), np.nan),
               'solved': np.zeros(n, bool)}
        if directions is not None:
            m = directions.shape[-1]
            out['d_ln_theta'] = np.full((n, n_species, m), np.nan)
            out['d_production'] = np.full((n, len(net.gases), m), np.nan)
        ideal = self.model.adsorbate_interaction_model in (None, 'ideal')
        for i in range(n):
            point = Point(
                net, s._float64_rate_constants, s.rate_constants,
                s.interaction_response_function, ideal,
                inputs['parameters'][i].tolist(),
                inputs['gas_energies'][i].tolist(),
                inputs['site_energies'][i].tolist(),
                float(inputs['temperature'][i]), float(self.model._kB),
                np.exp(inputs['ln_p'][i]).tolist())
            guess = None
            if start is not None and np.isfinite(start[i]).all():
                guess = start[i]
            try:
                with np.errstate(all='ignore'):
                    solution = Solution(point, *point.solve(guess))
                    if directions is not None:
                        _, du, d_production = solution.derivatives(
                            parameters=directions[i])
                        out['d_ln_theta'][i] = du
                        out['d_production'][i] = d_production
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                continue
            out['ln_theta'][i] = solution.u
            out['production'][i] = solution.production
            out['solved'][i] = True
        return out


def _private_copy(model):
    """A copy of the model that uses Float64Solver and shares nothing that a
    fit changes. Results of earlier runs are left out."""
    new = copy.copy(model)
    generated = set(model._function_templates)
    state = {}
    for name, val in model.__dict__.items():
        if (name in model._classes or name in generated or name == 'stdout'
                or name.endswith(('_map', '_temp'))):
            continue
        if not (callable(val) or inspect.ismodule(val)):
            try:
                val = copy.deepcopy(val)
            except TypeError:
                pass
        state[name] = val
    state.update(_function_templates={}, _function_strings={},
                 _function_substitutions={}, _log_lines=[], _log_dict={},
                 _compiled=False)
    new.__dict__ = state
    for name in model._classes:
        part = getattr(model, name)
        if part is not None and name != 'solver':
            twin = object.__new__(type(part))
            twin.__dict__.update(part.__dict__, _rxm=new)
            part = twin
        new.__dict__[name] = part
    new.solver = Float64Solver(new)
    # Every steady state that the older coverage solver looks for is one here.
    new.use_numbers_solver = True
    new._kB, new._h = float(model._kB), float(model._h)
    # Otherwise a change of a pressure alone would not be noticed.
    new.force_recalculation = True
    return new


def _entropy(name):
    """Name of the entropy of a species in the results."""
    return 'S({})'.format(name)


def _number(x):
    """x as a float, or None if it is empty."""
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    x = float(x)
    return None if math.isnan(x) else x


def _read(data):
    """List of dictionaries from a csv file, a table or such a list."""
    if hasattr(data, 'to_dict'):  # pandas
        rows = data.to_dict('records')
    elif isinstance(data, dict):
        lengths = {len(v) for v in data.values()}
        if len(lengths) > 1:
            raise ValueError('The columns of the data differ in length.')
        rows = [dict(zip(data, v)) for v in zip(*data.values())]
    elif isinstance(data, (list, tuple)):
        rows = [dict(r) for r in data]
    else:
        with open(data, newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(
                (line for line in f if line.strip()
                 and not line.lstrip().startswith('#')),
                skipinitialspace=True))
        if any(None in r for r in rows):
            raise ValueError('A row of {} has more values than columns.'
                             .format(data))
    rows = [{k.strip(): _number(v) for k, v in r.items()} for r in rows]
    if not rows:
        raise ValueError('The data has no rows.')
    return rows


class Measurement:
    """One measured number."""

    def __init__(self, row, name, measured, error):
        self.row = row  # counted from 0
        self.name = name  # column, for example 'rate:CO2_g'
        self.kind, _, self.species = name.partition(':')
        self.measured = measured
        self.error = error


class Fit:
    """A fit of the energies of a model to measurements.

    :param model: the ReactionModel. It does not need to have been run.
    :param data: file name of a csv table, a pandas DataFrame, a dictionary of
        columns or a list of dictionaries with one row each. Columns:

        * conditions: temperature (K), voltage (V), pH, p:<gas> (bar, for
          example p:CO_g) or any descriptor of the model. What is missing or
          empty keeps the value of the model.
        * measurements: rate:<gas> (molecules made per site and second,
          negative if the gas is consumed; a step that makes two counts
          twice, unlike in production_rate), current (mA/cm2, negative for
          reduction) and coverage:<adsorbate>.
        * error or error:<measurement>: standard deviation, in decades (log10)
          for rates and currents, and absolute for coverages.
    :param parameters: what is fitted, a dictionary from names to the expected
        error in eV. A name is an adsorbate or transition state, or two of
        them joined by & for their interaction parameter ('CO_s&CO_s' is the
        self-interaction of CO). A single number stands for the energies of
        all adsorbates and transition states.
    :param entropies: also fit entropies, a dictionary from names of
        adsorbates or transition states to the expected error in eV/K, or a
        number for all transition states (activation entropies). They change
        how fast the rates rise with temperature, so the data needs several
        temperatures. In the results they are called S(<name>), relative to
        the entropy the model already has: an entropy changes a free energy
        by -(T - reference temperature)*S, so nothing at the reference
        temperature. The fitted energies are free energies there.
    :param reference_temperature: temperature (K) at which the free energies
        of the model hold. By default the temperature of the model, or the
        mean of the data if temperature is a descriptor.
    :param site_density_factor: how well the number of active sites is known:
        2 means within a factor of about 2. 1 keeps it fixed. Needed for
        rates and currents, because an error in it looks like an error in the
        energies.
    :param site_density: active sites per cm2, only needed for currents.
    :param surface: surface that was measured, for models in which the
        energies are descriptors.
    :param robust: limit the pull of outliers.
    :param backend: class that solves the rows, see :class:`NumpyBackend`.
    """

    def __init__(self, model, data, parameters, site_density_factor=None,
                 site_density=None, surface=None, robust=False,
                 backend=NumpyBackend, entropies=None,
                 reference_temperature=None):
        self.robust = robust
        self.surface = surface
        self.model = _private_copy(model)
        self.rows = _read(data)
        with self._quiet():
            self.model.prepare()
            self.model.solver.compile()
        self._read_measurements()
        self._read_parameters(parameters, entropies, site_density_factor,
                              site_density)
        self._shifts0 = dict(getattr(self.model, 'energy_shifts', None) or {})
        self._entropies0 = dict(
            getattr(self.model, 'entropy_shifts', None) or {})
        self._interactions0 = dict(
            getattr(self.model, 'interaction_shifts', None) or {})
        self._find_reference_temperature(reference_temperature)
        with self._quiet():
            self._read_conditions()
        self._check_interactions()
        self._find_start(site_density)
        self.backend = backend(self.model)
        self._start = None

    @staticmethod
    def _quiet():
        # The thermodynamics code prints for every point in some modes.
        return contextlib.redirect_stdout(io.StringIO())

    # reading the input

    def _read_measurements(self):
        m = self.model
        self.measurements = []
        for i, row in enumerate(self.rows):
            columns = [c for c in row
                       if c == 'current' or c.startswith(('rate:',
                                                          'coverage:'))]
            for c in columns:
                if row[c] is None:
                    continue
                error = row.get('error:' + c)
                if error is None and len(columns) == 1:
                    error = row.get('error')
                if error is None or not error > 0:
                    raise ValueError(
                        'Row {}: no positive error for {}. Add a column '
                        '{}.'.format(i + 1, c, 'error' if len(columns) == 1
                                     else 'error:' + c))
                new = Measurement(i, c, row[c], error)
                if new.kind != 'coverage' and row[c] == 0:
                    raise ValueError('Row {}: {} is 0, which has no logarithm.'
                                     .format(i + 1, c))
                self.measurements.append(new)
        if not self.measurements:
            raise ValueError('The data has no column current, rate:<gas> or '
                             'coverage:<adsorbate> with values.')
        net = m.solver._float64_network
        species = net.adsorbates + net.sites
        self.gas = []  # index of the gas or coverage of each measurement
        for x in self.measurements:
            if x.kind == 'coverage':
                self.gas.append(_find(x.species, species, x.name))
                continue
            if x.kind == 'current':
                names = [g for g in net.gases
                         if g.split('_')[0] in ('ele', 'pe')]
                if len(names) != 1:
                    raise ValueError('A current needs a model with ele_g or '
                                     'pe_g.')
                g = net.gases.index(names[0])
            else:
                g = _find(x.species, net.gases, x.name)
            self.gas.append(g)

    def _read_parameters(self, parameters, entropies, factor, site_density):
        m = self.model
        generated = m.echem_transition_state_names or ()
        energies = [n for n in m.adsorbate_names + m.transition_state_names
                    if n not in generated]
        if not isinstance(parameters, dict):
            parameters = dict.fromkeys(energies, parameters)
        self.names, self.prior = [], []
        for name, width in parameters.items():
            if '&' in name:
                pair = name.split('&')
                if m.adsorbate_interaction_model in (None, 'ideal'):
                    raise ValueError(name + ': the model has no adsorbate '
                                     'interactions.')
                for n in pair:
                    _find(n, energies, name)
                if len(pair) != 2 or not set(pair) & set(m.adsorbate_names) \
                        or (pair[0] == pair[1]
                            and pair[0] not in m.adsorbate_names):
                    raise ValueError(name + ': one of the two must be an '
                                     'adsorbate.')
                name = '&'.join(sorted(pair))
            elif name in generated:
                raise ValueError(
                    name + ' is generated from the energies of the initial '
                    'and final state, and follows them. It has no own energy.')
            else:
                _find(name, energies, 'parameters')
            if name in self.names:
                raise ValueError(name + ' is given twice.')
            if not (width > 0 and math.isfinite(width)):
                raise ValueError(name + ': the expected error must be '
                                 'positive.')
            self.names.append(name)
            self.prior.append(float(width))
        n_energies = len(self.names)
        if entropies is None:
            entropies = {}
        elif not isinstance(entropies, dict):
            entropies = dict.fromkeys(
                (n for n in m.transition_state_names if n not in generated),
                entropies)
        for name, width in entropies.items():
            if name in generated:
                raise ValueError(name + ' is generated and has no own '
                                 'entropy.')
            _find(name, energies, 'entropies')
            if not (width > 0 and math.isfinite(width)):
                raise ValueError(name + ': the expected error of the entropy '
                                 'must be positive.')
            self.names.append(_entropy(name))
            self.prior.append(float(width))
        self._entropy_names = list(entropies)
        kinds = {x.kind for x in self.measurements}
        if kinds - {'coverage'}:
            if factor is None:
                raise ValueError(
                    'Give site_density_factor: 2 if the number of active '
                    'sites is known within a factor of 2, 1 if it is exact.')
            if not factor >= 1:
                raise ValueError('site_density_factor must be at least 1.')
            if factor > 1:
                self.names.append(SITE_DENSITY)
                self.prior.append(math.log10(factor))
        if 'current' in kinds and not site_density:
            raise ValueError('Give site_density (sites per cm2) to compare '
                             'with currents.')
        self.current_unit = (_ELECTRON*1000*site_density
                             if site_density else None)
        if not self.names:
            raise ValueError('There is nothing to fit.')
        self.prior = np.array(self.prior)
        self._energy_names = [n for n in self.names[:n_energies]
                              if '&' not in n]
        self._interaction_names = [n for n in self.names[:n_energies]
                                   if '&' in n]

    def _find_reference_temperature(self, given):
        m = self.model
        T0 = getattr(m, 'entropy_shift_temperature', None)
        if self._entropies0 and T0:
            if given and given != T0:
                raise ValueError(
                    'The model has entropy_shifts for {} K, so this must be '
                    'the reference_temperature.'.format(T0))
            given = T0
        if not given and 'temperature' not in m.descriptor_names:
            given = m.temperature
        if not given:
            given = np.mean([row['temperature'] for row in self.rows
                             if row.get('temperature') is not None] or [0.])
        self.reference_temperature = float(given)

    def _read_conditions(self):
        """Solver inputs of every row, for the energies of the model, and how
        they change with the fitted energies."""
        m = self.model
        gases = list(m.gas_names)
        descriptors = list(m.descriptor_names)
        if type(m.scaler).__name__ == 'ConcentrationScaler':
            raise ValueError('Fits do not support the ConcentrationScaler. '
                             'Use the ThermodynamicScaler and p:<gas> columns.')
        if m.pressure_mode not in ('static', 'concentration'):
            raise ValueError('Fits do not support pressure_mode = {!r}.'
                             .format(m.pressure_mode))
        known = set(_CONDITIONS) | set(descriptors) | {
            'p:' + g for g in gases}
        ignored = set()
        for row in self.rows:
            for c in row:
                if c in known or c.startswith('#') or c == 'error':
                    continue
                base = c[6:] if c.startswith('error:') else c
                if not (base == 'current' or base.startswith(
                        ('rate:', 'coverage:'))):
                    raise ValueError(
                        'Unknown column {!r}. Conditions of this model: {}. '
                        'Start the name of a column with # to ignore it.'
                        .format(c, ', '.join(sorted(known))))
        for name in ('pressure', 'logPressure'):
            if name not in descriptors and m.pressure_mode == 'static':
                ignored.add(name)
        # (hasattr of a scaler is True for any name)
        scales = hasattr(type(m.scaler), 'parameterize')
        surface = None
        if self.surface is not None:
            if self.surface not in m.surface_names:
                raise ValueError('surface must be one of ' +
                                 ', '.join(m.surface_names))
            if scales:
                m.scaler.parameterize()
                surface = dict(zip(descriptors,
                                   m.descriptor_dict[self.surface]))
        defaults = {c: getattr(m, c, None) for c in _CONDITIONS}
        pressures0 = {g: m.species_definitions[g].get('pressure')
                      for g in gases}
        n_ads_ts = len(m.adsorbate_names) + len(m.transition_state_names)
        names = list(dict.fromkeys(self._energy_names + self._entropy_names))
        self._shifted = names
        eye = np.eye(len(names))
        m.energy_shifts = dict(self._shifts0)
        for k, n in enumerate(names):
            m.energy_shifts[n] = m.energy_shifts.get(n, 0.) + Dual(0., eye[k])

        inputs = {k: [] for k in ('parameters', 'gas_energies',
                                  'site_energies', 'temperature', 'ln_p')}
        self._energy_directions, self._interaction_vectors = [], []
        self._energies0 = []
        for i, row in enumerate(self.rows):
            where = 'Row {}: '.format(i + 1)
            given = {g: row['p:' + g] for g in gases
                     if row.get('p:' + g) is not None}
            for c in ignored:
                if row.get(c) is not None:
                    raise ValueError(
                        where + c + ' has no effect in this model. Give the '
                        'pressure of each gas in columns p:<gas>.')
            for c, default in defaults.items():
                new = row.get(c)
                if new is None:
                    new = default
                if new is not None:
                    setattr(m, c, new)
            point = []
            for d in descriptors:
                x = row.get(d)
                if x is None and surface:
                    x = surface[d]
                if x is None:
                    x = _number(defaults.get(d))
                if x is None and d in ('pressure', 'logPressure') and all(
                        g in given or
                        not m.species_definitions[g].get('concentration')
                        for g in gases):
                    x = 1. if d == 'pressure' else 0.  # no gas depends on it
                if x is None:
                    raise ValueError(
                        where + 'no value for the descriptor {}. Add a column '
                        'for it{}.'.format(
                            d, ', or give surface' if scales else ''))
                point.append(float(x))

            def evaluate():
                m._descriptors = m.mapper._descriptors = list(point)
                return m.scaler.get_rxn_parameters(list(point))

            m.__dict__.pop('_gas_pressures', None)
            for g in gases:
                p = given.get(g, pressures0[g])
                m.species_definitions[g].pop('pressure', None)
                if p is not None:
                    m.species_definitions[g]['pressure'] = p
                elif m.pressure_mode == 'static' and not {
                        'pressure', 'logPressure'} & set(descriptors):
                    raise ValueError(where + 'no pressure of {0}. Add a '
                                     'column p:{0}.'.format(g))
            q = evaluate()
            if given:
                new = [given.get(g, float(p))
                       for g, p in zip(gases, m.gas_pressures)]
                m._gas_pressures = new
                for g, p in zip(gases, new):
                    m.species_definitions[g]['pressure'] = p
                q = evaluate()
            p = np.array([float(x) for x in m.gas_pressures])
            if (p < 0).any() or not np.isfinite(p).all():
                raise ValueError(where + 'a pressure is negative.')
            q = [np.ravel(x)[0] if not isinstance(x, Dual) else x for x in q]
            for key, values in (
                    ('parameters', [float(value(x)) for x in q]),
                    ('gas_energies', [float(x) for x in m._gas_energies]),
                    ('site_energies', [float(x) for x in m._site_energies]),
                    ('temperature', float(m.temperature))):
                inputs[key].append(values)
            with np.errstate(divide='ignore'):
                inputs['ln_p'].append(np.log(p))
            # at the reference temperature
            self._energies0.append([
                float(value(m._electronic_energy_dict[n]))
                + (float(m.temperature) - self.reference_temperature)
                * self._entropies0.get(n, 0.)
                for n in names])
            zero = np.zeros(len(names))
            self._energy_directions.append(np.array(
                [x.d if isinstance(x, Dual) else zero for x in q]
                ).reshape(len(q), len(names)))
            self._interaction_vectors.append(tuple(
                float(x) for x in m._interaction_param_vector[n_ads_ts:])
                if self._interaction_names else None)
        m.energy_shifts = dict(self._shifts0)
        self.inputs = {k: np.array(v, float).reshape(len(self.rows), -1)
                       if k != 'temperature' else np.array(v)
                       for k, v in inputs.items()}
        self._n_ads_ts = n_ads_ts
        T = self.inputs['temperature']
        if self._entropy_names and np.ptp(T) == 0:
            raise ValueError('Entropies can only be fitted to data at '
                             'different temperatures.')

    def _find_start(self, site_density):
        """The value of each fitted quantity in the model, None if it is not
        the same in all rows."""
        m = self.model
        self.start = {}
        energies = np.array(self._energies0)
        for name in self._energy_names:
            e = energies[:, self._shifted.index(name)]
            self.start[name] = None if np.ptp(e) > 1e-9 else float(e[0])
        species = m.adsorbate_names + m.transition_state_names
        if self._interaction_names:
            matrices = [
                m.thermodynamics.adsorbate_interactions.params_to_matrix(
                    [0.]*self._n_ads_ts + list(v))/(m.interaction_strength
                                                    or 1.)
                for v in dict.fromkeys(self._interaction_vectors)]
        for name in self._interaction_names:
            i, j = (species.index(n) for n in name.split('&'))
            e = np.array([float(x[i, j]) for x in matrices])
            self.start[name] = None if np.ptp(e) > 1e-9 else float(e[0])
        for name in self._entropy_names:
            self.start[_entropy(name)] = self._entropies0.get(name, 0.)
        if SITE_DENSITY in self.names:
            self.start[SITE_DENSITY] = math.log10(site_density or 1.)

    def _check_interactions(self):
        """The geometric mean of two self-interactions has an infinite
        derivative where one of them is zero."""
        m = self.model
        n = len(m.adsorbate_names)
        if n < 2 or not self._interaction_names or \
                m.cross_interaction_mode != 'geometric_mean':
            return
        for name in self._interaction_names:
            a, b = name.split('&')
            if a != b:
                continue
            k = m.adsorbate_names.index(a)
            for vector in self._interaction_vectors:
                if vector[k] + self._interactions0.get(name, 0.) == 0:
                    raise ValueError(
                        '{}: the self-interaction is exactly 0, where the '
                        'geometric mean (cross_interaction_mode) can not be '
                        'differentiated. Give it a small value in the setup '
                        'file, or do not fit it.'.format(name))

    # evaluating the model

    def _solver_inputs(self, x):
        """Solver inputs and their derivatives for the shifts x."""
        inputs = dict(self.inputs)
        q = self.inputs['parameters'].copy()
        n, n_q = q.shape
        directions = np.zeros((n, n_q, len(self.names)))
        # An entropy changes the energy by -(T - reference temperature)*dS.
        from_energies = np.zeros((len(self._shifted), len(self.names)))
        from_entropies = np.zeros_like(from_energies)
        for e in self._energy_names:
            from_energies[self._shifted.index(e), self.names.index(e)] = 1.
        for e in self._entropy_names:
            from_entropies[self._shifted.index(e),
                           self.names.index(_entropy(e))] = -1.
        for i, d in enumerate(self._energy_directions):
            dT = self.inputs['temperature'][i] - self.reference_temperature
            directions[i] = d @ (from_energies + dT*from_entropies)
            q[i] += directions[i] @ x
        if self._interaction_names:
            matrices = {}
            unit = np.eye(len(self.names))
            shifts = dict(self._interactions0)
            for name in self._interaction_names:
                k = self.names.index(name)
                shifts[name] = shifts.get(name, 0.) + Dual(float(x[k]),
                                                           unit[k])
            m = self.model
            for i, vector in enumerate(self._interaction_vectors):
                if vector not in matrices:
                    m.interaction_shifts = shifts
                    try:
                        matrix = m.thermodynamics.adsorbate_interactions \
                            .params_to_matrix([0.]*self._n_ads_ts
                                              + list(vector)).ravel()
                    finally:
                        m.interaction_shifts = dict(self._interactions0)
                    matrices[vector] = (
                        np.array([float(value(e)) for e in matrix]),
                        np.array([e.d if isinstance(e, Dual) else 0.*unit[0]
                                  for e in matrix]))
                values, derivatives = matrices[vector]
                q[i, self._n_ads_ts:] = values
                directions[i][self._n_ads_ts:] += derivatives
        inputs['parameters'] = q
        return inputs, directions

    def predict(self, x=None):
        """Model values for all measurements in the unit of the data, and a
        list with the problem of each (None if there is none), for the shifts
        x (0 by default)."""
        x = np.zeros(len(self.names)) if x is None else np.asarray(x, float)
        values, _, problems = self._evaluate(x, derivatives=False)
        for k, y in enumerate(self.measurements):
            if y.kind != 'coverage' and problems[k] is None:
                values[k] = math.copysign(10**values[k], y.measured)
        return values, problems

    def _evaluate(self, x, derivatives=True):
        """Values as compared (log10 of rates and currents), their derivatives
        to x and problems."""
        inputs, directions = self._solver_inputs(x)
        out = self.backend.evaluate(
            inputs, directions if derivatives else None, self._start)
        self._start = np.where(out['solved'][:, None], out['ln_theta'],
                               np.nan)
        offset = (x[self.names.index(SITE_DENSITY)]
                  if SITE_DENSITY in self.names else 0.)
        n = len(self.measurements)
        values = np.full(n, np.nan)
        jacobian = np.zeros((n, len(self.names)))
        problems = [None]*n
        for k, (y, g) in enumerate(zip(self.measurements, self.gas)):
            if not out['solved'][y.row]:
                problems[k] = 'no steady state found'
            elif y.kind == 'coverage':
                values[k] = math.exp(out['ln_theta'][y.row, g])
                if derivatives:
                    jacobian[k] = values[k]*out['d_ln_theta'][y.row, g]
            else:
                rate = out['production'][y.row, g]
                if not rate*y.measured > 0:
                    problems[k] = ('the model gives {:.3g} per site and '
                                   'second, not the same sign'.format(rate))
                    continue
                values[k] = math.log10(abs(rate)) + offset
                if y.kind == 'current':
                    values[k] += math.log10(self.current_unit)
                if derivatives:
                    jacobian[k] = out['d_production'][y.row, g]/rate/_LN10
                    if SITE_DENSITY in self.names:
                        jacobian[k, self.names.index(SITE_DENSITY)] += 1.
        return values, jacobian, problems

    def _residuals(self, x):
        """Weighted residuals (data, then expected errors) and derivatives.
        Not finite if a row has a problem: least_squares then takes a shorter
        step."""
        values, jacobian, problems = self._evaluate(x)
        n = len(self.measurements)
        if any(problems):
            return np.full(n + len(x), np.inf), None
        z = (values - self._targets)/self._errors
        jacobian = jacobian/self._errors[:, None]
        if self.robust:
            z, slope = _soft(z)
            jacobian = jacobian*slope[:, None]
        return (np.concatenate([z, x/self.prior]),
                np.vstack([jacobian, np.diag(1/self.prior)]))

    @property
    def _targets(self):
        return np.array([y.measured if y.kind == 'coverage'
                         else math.log10(abs(y.measured))
                         for y in self.measurements])

    @property
    def _errors(self):
        return np.array([y.error for y in self.measurements])

    # fitting

    def run(self, starts=8, seed=0):
        """Fit from the energies of the model and from starts - 1 random
        points within the expected errors, and return the best as a
        :class:`FitResult`."""
        if starts < 1:
            raise ValueError('starts must be at least 1.')
        random = np.random.default_rng(seed)
        points = [np.zeros(len(self.names))] + [
            random.normal(0, self.prior) for _ in range(starts - 1)]
        fits, failed = [], 0
        for x0 in points:
            self._start = None
            fit = self._minimize(x0)
            if fit is None:
                failed += 1
            else:
                fits.append((fit.cost, fit.x, fit.success))
        if not fits:
            self._start = None
            _, problems = self.predict()
            lines = ['  row {}, {}: {}'.format(y.row + 1, y.name, p)
                     for y, p in zip(self.measurements, problems) if p]
            raise ValueError('No starting point could be evaluated. With the '
                             'energies of the model:\n' + '\n'.join(lines))
        fits.sort(key=lambda f: f[0])
        cost, x, success = fits[0]
        self._start = None
        # by how much the sum of squares of other minima is higher
        others = [2*(f[0] - cost) for f in fits
                  if f[0] > cost + max(0.01, 1e-4*cost)]
        return FitResult(self, x, success, len(points), failed, others)

    def _minimize(self, x0):
        last = {}

        def residuals(x):
            last['x'] = x.copy()
            last['f'], last['j'] = self._residuals(x)
            return last['f']

        def jacobian(x):
            if not np.array_equal(last['x'], x):
                residuals(x)
            return last['j']

        if not np.isfinite(residuals(x0)).all():
            return None
        return least_squares(
            lambda x: last['f'] if np.array_equal(last['x'], x)
            else residuals(x), x0, jac=jacobian, x_scale='jac',
            xtol=1e-10, ftol=1e-10, gtol=1e-10)


class FitResult:
    """Result of :meth:`Fit.run`.

    :ivar names: names of the fitted quantities
    :ivar shifts: change of each one, in eV, eV/K for entropies and decades
        for the site density
    :ivar start: value of each one before the fit (None if it differs between
        the rows). Its uncertainty is the expected error, in prior.
    :ivar values: value of each one after the fit
    :ivar uncertainties: standard deviation of each shift, from the
        derivatives at the best fit
    :ivar covariance: matrix, in the order of names
    :ivar table: a dictionary for each measurement with its row, name,
        conditions, measured and predicted value, and deviation
        ((predicted - measured)/error, from logarithms for rates and currents)
    :ivar other_minima: for each start that ended at a worse fit, by how much
        its sum of squares is higher
    :ivar warnings: what to be careful about
    """

    def __init__(self, fit, x, success, starts, failed, others):
        self.names = list(fit.names)
        self.prior = dict(zip(fit.names, fit.prior.tolist()))
        self.shifts = dict(zip(fit.names, x.tolist()))
        self.start = dict(fit.start)
        self.values = {n: None if v is None else v + self.shifts[n]
                       for n, v in self.start.items()}
        self.reference_temperature = (
            fit.reference_temperature if fit._entropies0
            or fit._entropy_names else None)
        self._site_density_given = fit.current_unit is not None
        self.starts, self.failed_starts = starts, failed
        self.other_minima = others
        values, jacobian, _ = fit._evaluate(x)
        deviation = (values - fit._targets)/fit._errors
        weighted = jacobian/fit._errors[:, None]
        if fit.robust:
            weighted = weighted*_soft(deviation)[1][:, None]
        # scaled to the expected errors, which keeps the inverse accurate
        scaled = weighted*fit.prior
        inverse = np.linalg.inv(scaled.T @ scaled + np.eye(len(x)))
        self.covariance = inverse*np.outer(fit.prior, fit.prior)
        sd = np.sqrt(np.diag(self.covariance))
        self.uncertainties = dict(zip(fit.names, sd.tolist()))
        self.correlations = self.covariance/np.outer(sd, sd)
        self.chi2 = float(np.sum(deviation**2))
        self.table = []
        for y, v, d in zip(fit.measurements, values, deviation):
            conditions = {
                c: r for c, r in fit.rows[y.row].items() if r is not None
                and not c.startswith(('#', 'error', 'rate:', 'coverage:'))
                and c != 'current'}
            self.table.append(dict(
                row=y.row + 1, name=y.name, conditions=conditions,
                measured=y.measured, error=y.error, deviation=float(d),
                predicted=float(v) if y.kind == 'coverage' else
                math.copysign(10**v, y.measured)))
        # shifts for the model, including those it had before the fit
        self.energy_shifts = dict(fit._shifts0)
        self.interaction_shifts = dict(fit._interactions0)
        self.entropy_shifts = dict(fit._entropies0)
        for name in fit._energy_names:
            self.energy_shifts[name] = float(
                self.energy_shifts.get(name, 0.) + self.shifts[name])
        for name in fit._entropy_names:
            self.entropy_shifts[name] = float(
                self.entropy_shifts.get(name, 0.)
                + self.shifts[_entropy(name)])
        for name in fit._interaction_names:
            self.interaction_shifts[name] = float(
                self.interaction_shifts.get(name, 0.) + self.shifts[name])
        self.warnings = self._find_warnings(success, scaled)

    def _find_warnings(self, success, scaled):
        out = []
        if not success:
            out.append('The fit stopped before it converged.')
        used = np.any(scaled, axis=0)
        for name in np.array(self.names)[~used]:
            out.append('{} has no effect on any measurement (for example a '
                       'barrierless or unused step).'.format(name))
        # Directions, in units of the expected errors, about which the data
        # says less than the expected errors do.
        names = np.array(self.names)[used]
        information, vectors = np.linalg.eigh(
            scaled[:, used].T @ scaled[:, used])
        for size, v in zip(information, vectors.T):
            if size >= 1:
                break
            large = np.nonzero(np.abs(v) > 0.3)[0]
            if len(large) == 1:
                out.append('{} is not determined by the data: its uncertainty '
                           'is mostly the expected error.'.format(
                               names[large[0]]))
            else:
                v = v*np.sign(v[large[0]])
                out.append('The data does not determine a joint change of {}.'
                           .format(', '.join('{} ({})'.format(
                               names[k], '+' if v[k] > 0 else '-')
                               for k in large)))
        for i in range(len(self.names)):
            for j in range(i):
                c = self.correlations[i, j]
                if abs(c) > 0.95:
                    out.append('{} and {} can not be separated (correlation '
                               '{:.2f}).'.format(self.names[j], self.names[i],
                                                 c))
        for name in self.names:
            ratio = abs(self.shifts[name])/self.prior[name]
            if ratio > 2:
                out.append('{} moved by {:.1f} times its expected error. The '
                           'mechanism or active site may be wrong.'
                           .format(name, ratio))
        if self.chi2 > 2*len(self.table):
            out.append('The model misses the data by more than their errors '
                       '(chi2 {:.3g} for {} measurements), so the '
                       'uncertainties are too small.'.format(
                           self.chi2, len(self.table)))
        out += self._trends()
        if self.other_minima:
            out.append('{} of {} starts ended at a worse fit (best of them: '
                       'sum of squares {:.4g} higher).'.format(
                           len(self.other_minima), self.starts,
                           min(self.other_minima)))
        if self.failed_starts:
            out.append('{} of {} starts could not be evaluated.'.format(
                self.failed_starts, self.starts))
        return out

    def _trends(self):
        """Deviations that change systematically with a condition."""
        out = []
        for name in sorted({t['name'] for t in self.table}):
            rows = [t for t in self.table if t['name'] == name]
            for c in sorted({c for t in rows for c in t['conditions']}):
                pairs = [(t['conditions'][c], t['deviation']) for t in rows
                         if c in t['conditions']]
                x, y = np.array(pairs).T
                if len(pairs) < 8 or np.ptp(x) == 0 or np.abs(y).max() < 1:
                    continue
                if pearsonr(x, y)[1] < 0.01:
                    out.append('The deviations of {} change systematically '
                               'with {}.'.format(name, c))
        return out

    def summary(self):
        """The result as text."""
        width = max(len(n) for n in self.names)
        lines = ['{:<{}}  {:>16}  {:>16}  {:>7}  {:>12}'.format(
            'Parameter', width, 'start', 'fitted', 'change',
            'change/error')]
        for n in self.names:
            # entropies in meV/K
            scale = 1000. if n.startswith('S(') else 1.
            start, end = ('{:>7}'.format('varies') if v is None else
                          '{:>7.3f}'.format(v*scale)
                          for v in (self.start[n], self.values[n]))
            lines.append('{:<{}}  {} \u00b1 {:>6.3f}  {} \u00b1 {:>6.3f}  '
                         '{:>+7.3f}  {:>+12.1f}'.format(
                             n, width, start, self.prior[n]*scale, end,
                             self.uncertainties[n]*scale,
                             self.shifts[n]*scale,
                             self.shifts[n]/self.prior[n]))
        outside = [n for n in self.names
                   if abs(self.shifts[n]) > self.prior[n]]
        lines.append('Energies are in eV' + (
            ' (free energies at {:g} K) and entropies, relative to the '
            'model and without effect at that temperature, in meV/K'.format(self.reference_temperature)
            if self.reference_temperature else '') + '.')
        lines.append('The error of the start is its expected error. ' + (
            'Outside it after the fit: ' + ', '.join(outside) if outside else
            'All fitted values are within it') + '.')
        if SITE_DENSITY in self.names:
            lines.append('The site density is {:.2g} times the given one{}.'
                         .format(10**self.shifts[SITE_DENSITY],
                                 '' if self._site_density_given else
                                 ', which counts as 1'))
        lines += ['', '{:>4}  {:<16}  {:>11}  {:>11}  {:>9}'.format(
            'Row', 'Measurement', 'measured', 'model', 'deviation')]
        for t in self.table:
            lines.append('{:>4}  {:<16}  {:>11.4g}  {:>11.4g}  {:>+9.1f}'
                         .format(t['row'], t['name'], t['measured'],
                                 t['predicted'], t['deviation']))
        lines.append('Deviations are in units of the error of each '
                     'measurement.')
        if self.warnings:
            lines += ['', 'Warnings'] + ['- ' + w for w in self.warnings]
        lines += ['', 'For the setup file:', self.setup_text()]
        return '\n'.join(lines)

    def setup_text(self):
        """Lines that give a setup file the fitted energies."""
        lines = []
        for name in ('energy_shifts', 'entropy_shifts', 'interaction_shifts'):
            shifts = getattr(self, name)
            if shifts:
                lines.append('{} = {!r}'.format(
                    name, {k: round(v, 9) for k, v in shifts.items()}))
                if name == 'entropy_shifts':
                    lines.append('entropy_shift_temperature = {!r}'.format(
                        self.reference_temperature))
        return '\n'.join(lines)

    def apply(self, model):
        """Give a model the fitted energies. Its results are removed, so that
        the next run() calculates them again. The site density is not part of
        a model."""
        if self.energy_shifts:
            model.energy_shifts = dict(self.energy_shifts)
        if self.entropy_shifts:
            model.entropy_shifts = dict(self.entropy_shifts)
            model.entropy_shift_temperature = self.reference_temperature
        if self.interaction_shifts:
            model.interaction_shifts = dict(self.interaction_shifts)
        for name in list(model.__dict__):
            if name.endswith(('_map', '_temp')) or name == 'stdout':
                del model.__dict__[name]
        model._solved = None


def _soft(z):
    """Residuals that grow as the square root for outliers, so that their
    squares are the soft L1 loss, and their derivative to z."""
    root = np.sqrt(1 + z*z)
    # sqrt(2(root - 1)) without cancellation
    soft = z*np.sqrt(2/(root + 1))
    with np.errstate(invalid='ignore', divide='ignore'):
        slope = np.where(z == 0, 1., z/root/soft)
    return soft, slope


def _find(name, names, where):
    names = list(names)
    if name not in names:
        raise ValueError('{}: {!r} is not one of {}.'.format(
            where, name, ', '.join(names)))
    return names.index(name)
