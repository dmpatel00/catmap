"""Steady-state solver that works in 64-bit floats, without mpmath.

The other solvers evaluate dtheta/dt as a sum over the elementary steps.
The forward and reverse rates of a fast step nearly cancel in it, and the
slow net rates of interest are lost in rounding unless many digits are
kept. This solver avoids those cancellations instead:

* The unknowns are u = ln(theta). Rate constants and rates are kept as
  logarithms too, so nothing can underflow.
* The balances of the adsorbates are combined (row reduction of the
  stoichiometry in exact fractions) so that every fast step appears in one
  of them only, as in :class:`Balances`. Each is solved in the form
  ln(production) - ln(consumption) = 0.
* Net rates of steps near equilibrium come from the balances and from the
  thermodynamics of closed reaction cycles (:meth:`Solution._net_rates`),
  not from the difference of the forward and reverse rate.
* Degrees of rate control and similar derivatives use automatic
  differentiation: the generated rate_constants function is run with dual
  numbers, and the implicit function theorem gives the response of the
  steady state. No solve is repeated and no perturbation size is needed.
"""
import math
from fractions import Fraction

import numpy as np

from . import steady_state_solver
from .steady_state_solver import SteadyStateSolver
from catmap.data import templates

# Below this |ln(forward/reverse)| the net rate of a step is not taken from
# the difference of its forward and reverse rate.
_NEAR_EQUILIBRIUM = 0.1
_MIN_LN = -1400.  # ln(theta) used for a guess of theta = 0


class Dual:
    """A number `v` with its derivatives `d` (array) to some inputs."""
    __slots__ = ('v', 'd')
    __hash__ = None
    __array_ufunc__ = None  # numpy numbers leave the arithmetic to this class

    def __init__(self, v, d):
        self.v = v
        self.d = d

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __pos__(self):
        return self

    def __abs__(self):
        return -self if self.v < 0 else self

    def __add__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v + other.v, self.d + other.d)
        return Dual(self.v + other, self.d)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v - other.v, self.d - other.d)
        return Dual(self.v - other, self.d)

    def __rsub__(self, other):
        return Dual(other - self.v, -self.d)

    def __mul__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v*other.v, self.d*other.v + other.d*self.v)
        if isinstance(other, LogNumber):
            return NotImplemented
        return Dual(self.v*other, self.d*other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Dual):
            q = self.v/other.v
            return Dual(q, (self.d - q*other.d)/other.v)
        return Dual(self.v/other, self.d/other)

    def __rtruediv__(self, other):
        q = other/self.v
        return Dual(q, (-q/self.v)*self.d)

    def __pow__(self, n):
        if isinstance(n, Dual):
            return dual_exp(n*dual_log(self))
        if n == 0:
            return Dual(1., 0.*self.d)
        return Dual(self.v**n, (n*self.v**(n - 1))*self.d)

    def __rpow__(self, base):
        return dual_exp(self*math.log(base))

    def __bool__(self):
        return bool(self.v)

    def __float__(self):
        return float(self.v)

    def __eq__(self, other):
        return self.v == value(other)

    def __lt__(self, other):
        return self.v < value(other)

    def __le__(self, other):
        return self.v <= value(other)

    def __gt__(self, other):
        return self.v > value(other)

    def __ge__(self, other):
        return self.v >= value(other)


class LogNumber:
    """A positive number kept as its logarithm (a float or a Dual)."""
    __slots__ = ('ln',)

    def __init__(self, ln):
        self.ln = ln

    def __mul__(self, other):
        if isinstance(other, LogNumber):
            return LogNumber(self.ln + other.ln)
        return LogNumber(self.ln + dual_log(other))

    __rmul__ = __mul__


def value(x):
    return x.v if isinstance(x, Dual) else x


def dual_exp(x):
    if isinstance(x, Dual):
        e = math.exp(x.v)
        return Dual(e, e*x.d)
    return math.exp(x)


def dual_log(x):
    if isinstance(x, Dual):
        return Dual(math.log(x.v), x.d/x.v)
    return math.log(x) if x > 0 else -math.inf


def dual_sqrt(x):
    if isinstance(x, Dual):
        s = math.sqrt(x.v)
        return Dual(s, x.d/(2*s))
    return math.sqrt(x)


def log_sum(a, weights):
    """ln(sum(weights*exp(a))) and its derivatives to a."""
    top = a.max()
    e = weights*np.exp(a - top)
    total = e.sum()
    return top + math.log(total), e/total


def _floats(values):
    return [float(np.ravel(v)[0]) for v in values]


class Network:
    """The parts of a reaction network that do not depend on the energies."""

    def __init__(self, model):
        rxns = model.elementary_rxns
        self.adsorbates = list(model.adsorbate_names)
        self.sites = [s for s in model.site_names if s != 'g']
        self.gases = list(model.gas_names)
        # energies of the sites are listed in the order of site_names
        self.site_index = [model.site_names.index(s) for s in self.sites]
        species = self.adsorbates + self.sites
        definitions = model.species_definitions

        def count(names, state):
            return np.array([[rxn[state].count(n) for rxn in rxns]
                             for n in names], dtype=int).reshape(
                                 len(names), len(rxns))

        # reaction orders of the forward and the reverse rates
        self.order_f = count(species, 0).T.astype(float)
        self.order_r = count(species, -1).T.astype(float)
        self.gas_order_f = count(self.gases, 0).T.astype(float)
        self.gas_order_r = count(self.gases, -1).T.astype(float)
        # net number of each species formed
        self.ads_net = count(self.adsorbates, -1) - count(self.adsorbates, 0)
        self.gas_net = count(self.gases, -1) - count(self.gases, 0)
        self.site_net = count(self.sites, -1) - count(self.sites, 0)
        # turnover frequencies as defined by get_turnover_frequency
        self.tof = np.array(
            [[-1 if g in rxn[0] else 1 if g in rxn[-1] else 0 for rxn in rxns]
             for g in self.gases], dtype=int).reshape(
                 len(self.gases), len(rxns))
        self.groups = [
            np.array([i for i, a in enumerate(species)
                      if definitions[a]['site'] == s]) for s in self.sites]
        self.totals = [float(definitions[s].get('total', 1))
                       for s in self.sites]
        self._balances = {}

    def balances(self, ln_f, ln_r):
        """Balances, row-reduced for the order of the steps by gross rate."""
        order = tuple(np.argsort(-np.maximum(ln_f, ln_r), kind='stable'))
        if order not in self._balances:
            self._balances[order] = Balances(self, order)
        return self._balances[order]


class Balances:
    """The adsorbate balances sum_j N_ij r_j = 0, reduced with the fastest
    possible steps as pivots.

    Row i reads r[pivots[i]] + sum_k reduced[i,k] r[others[k]] = 0. So the net
    rate of each pivot follows from those of the other (slower) steps, and so
    do the turnover frequencies. For each other step k,
    e_k - sum_i reduced[i,k] e_pivots[i] is a cycle: a combination of steps
    that leaves every adsorbate unchanged.
    """

    def __init__(self, network, order):
        rows = [[Fraction(int(v)) for v in row] for row in network.ads_net]
        n = len(rows)
        pivots = []
        for j in order:
            r = len(pivots)
            if r == n:
                break
            k = next((i for i in range(r, n) if rows[i][j] != 0), None)
            if k is None:
                continue
            rows[r], rows[k] = rows[k], rows[r]
            scale = rows[r][j]
            rows[r] = [v/scale for v in rows[r]]
            for i in range(n):
                if i != r and rows[i][j] != 0:
                    c = rows[i][j]
                    rows[i] = [x - c*y for x, y in zip(rows[i], rows[r])]
            pivots.append(int(j))
        if len(pivots) < n:
            raise ArithmeticError(
                'the reactions do not determine all coverages')
        self.pivots = pivots
        self.others = [j for j in range(network.ads_net.shape[1])
                       if j not in pivots]
        self.rows = np.array([[float(v) for v in row] for row in rows]
                             ).reshape(n, network.ads_net.shape[1])
        self.reduced = self.rows[:, self.others]

        def along_cycles(net):
            """Net change of some species over each cycle (exact)."""
            return [[Fraction(int(row[k])) - sum(
                rows[i][k]*int(row[p]) for i, p in enumerate(pivots))
                for row in net] for k in self.others]

        self.cycle_gas = along_cycles(network.gas_net)
        self.cycle_site = along_cycles(network.site_net)
        self.tof = np.array(
            [[float(v) for v in row] for row in along_cycles(network.tof)]
            ).reshape(len(self.others), len(network.gases)).T


class Point:
    """The steady-state equations for one set of parameters."""

    def __init__(self, network, rate_constants,
                 rate_constants_with_derivatives, response_function, ideal,
                 parameters, gas_energies, site_energies, temperature, kB,
                 pressures):
        self.network = network
        self.rate_constants = rate_constants
        self.rate_constants_with_derivatives = rate_constants_with_derivatives
        self.response_function = response_function
        self.ideal = ideal
        self.parameters = parameters
        self.gas_energies = gas_energies
        self.site_energies = site_energies
        self.temperature = temperature
        self.kB = kB
        self.n_ads = len(network.adsorbates)
        self.n = self.n_ads + len(network.sites)
        self.ln_p = np.array([math.log(p) if p > 0 else -math.inf
                              for p in pressures])
        self.ln_pf = self._pressure_term(network.gas_order_f)
        self.ln_pr = self._pressure_term(network.gas_order_r)
        self._ideal_constants = None
        self.scale = 1.  # factor on ln(rate constants), see _continuation

    def _pressure_term(self, orders):
        used = np.where(orders != 0, self.ln_p, 0.)
        return np.sum(np.where(orders != 0, orders*used, 0.), axis=1)

    def ln_rate_constants(self, parameters, theta, gas_energies,
                          site_energies, temperature, n_derivatives):
        """ln of the forward and reverse rate constants and derivatives."""
        kf, kr, _, _ = self.rate_constants(
            parameters, theta, gas_energies, site_energies, temperature,
            self.response_function, float, list, LogNumber, dual_sqrt,
            include_derivatives=False)
        zero = np.zeros(n_derivatives)
        out = []
        for ks in (kf, kr):
            lns = [k.ln for k in ks]
            out.append(np.array([value(x) for x in lns], float))
            out.append(np.array([x.d if isinstance(x, Dual) else zero
                                 for x in lns]).reshape(
                                     len(lns), n_derivatives))
        return out

    def ln_rates(self, u, automatic=True):
        """ln of the forward and reverse rates, and derivatives to u.

        With automatic=False the derivatives of the rate constants are those
        that the generated function returns. They are much faster to get, and
        good enough for the iterations."""
        net = self.network
        na = self.n_ads
        theta = np.exp(u)
        if self.ideal:
            if self._ideal_constants is None:
                self._ideal_constants = self.ln_rate_constants(
                    self.parameters, [0.]*na, self.gas_energies,
                    self.site_energies, self.temperature, 0)
            kf, _, kr, _ = self._ideal_constants
            jf, jr = net.order_f, net.order_r
        elif not automatic:
            kf, kr, dkf, dkr = self.rate_constants_with_derivatives(
                self.parameters, [float(t) for t in theta[:na]],
                self.gas_energies, self.site_energies, self.temperature,
                self.response_function, float, list, LogNumber, math.sqrt,
                include_derivatives=True)
            kf, kr = (np.array([k.ln for k in ks]) for ks in (kf, kr))
            scale = theta[:na]/(self.kB*self.temperature)
            jf, jr = net.order_f.copy(), net.order_r.copy()
            jf[:, :na] += np.array(dkf, float)*scale
            jr[:, :na] += np.array(dkr, float)*scale
        else:
            seeds = np.diag(theta[:na])  # derivatives to ln(theta)
            kf, dkf, kr, dkr = self.ln_rate_constants(
                self.parameters,
                [Dual(float(t), s) for t, s in zip(theta, seeds)],
                self.gas_energies, self.site_energies, self.temperature, na)
            jf, jr = net.order_f.copy(), net.order_r.copy()
            jf[:, :na] += dkf
            jr[:, :na] += dkr
        if self.scale != 1.:
            s = self.scale
            jf = net.order_f + s*(jf - net.order_f)
            jr = net.order_r + s*(jr - net.order_r)
            kf, kr = s*kf, s*kr
        return (kf + self.ln_pf + net.order_f @ u,
                kr + self.ln_pr + net.order_r @ u, jf, jr)

    def equations(self, u, automatic=True):
        """Residuals of the reduced balances and site totals, the matrix of
        their derivatives to u, and what the derivatives to other inputs
        need."""
        ln_f, ln_r, jf, jr = self.ln_rates(u, automatic)
        balances = self.network.balances(ln_f, ln_r)
        ln = np.concatenate([ln_f, ln_r])
        active = np.isfinite(ln)
        weights = np.zeros((self.n_ads, len(ln)))
        residual = np.zeros(self.n)
        for i, row in enumerate(balances.rows):
            c = np.concatenate([row, -row])
            made = (c > 0) & active
            used = (c < 0) & active
            if not made.any() or not used.any():
                raise ArithmeticError('a species is only made or only used')
            a, weights[i, made] = log_sum(ln[made], c[made])
            b, w = log_sum(ln[used], -c[used])
            weights[i, used] = -w
            residual[i] = a - b
        matrix = np.zeros((self.n, self.n))
        matrix[:self.n_ads] = weights @ np.concatenate([jf, jr])
        for i, (group, total) in enumerate(zip(self.network.groups,
                                               self.network.totals)):
            a, w = log_sum(u[group], np.ones(len(group)))
            residual[self.n_ads + i] = a - math.log(total)
            matrix[self.n_ads + i, group] = w
        return residual, matrix, weights

    def normalize(self, u):
        for group, total in zip(self.network.groups, self.network.totals):
            u[group] += math.log(total) - log_sum(
                u[group], np.ones(len(group)))[0]
        return u

    def solve(self, guess):
        """ln(theta) at steady state and the number of iterations."""
        error = None
        # largest change of ln(theta) per step, largest number of steps
        for max_step, max_iter, automatic in (
                (8., 60, False), (1., 200, False), (0.2, 600, False),
                (1., 200, True)):
            if automatic and self.ideal:
                break  # the derivatives are the same
            try:
                return self._newton(guess, max_step, max_iter, automatic)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
                error = e
        try:
            return self._continuation()
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            raise ArithmeticError(str(error))

    def _continuation(self):
        """Solution without a guess, for points where Newton's method runs in
        circles. With ln(rate constants) = 0 the equations are easy; they are
        then scaled up to their real values, each solution being the guess
        for the next."""
        u = np.zeros(self.n)
        done, step, total = 0., 0.05, 0
        try:
            self.scale = 0.
            u, n = self._newton(u, 1., 200, True)
            while done < 1.:
                total += n
                self.scale = min(1., done + step)
                try:
                    new, n = self._newton(u, 8., 30, True)
                except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                    step /= 4
                    if step < 1e-6:
                        raise
                    continue
                u, done = new, self.scale
                step *= 1.5
        finally:
            self.scale = 1.
        return u, total + n

    def _newton(self, guess, max_step, max_iter, automatic):
        u = self.normalize(np.array(guess, float))
        for i in range(1, max_iter + 1):
            residual, matrix, _ = self.equations(u, automatic)
            step = np.linalg.solve(matrix, -residual)
            size = np.abs(step).max()
            if not np.isfinite(size):
                raise ArithmeticError('no finite Newton step')
            u = self.normalize(u + step*min(1., max_step/size))
            if size < 1e-9:
                residual, matrix, _ = self.equations(u)
                u = u + np.linalg.solve(matrix, -residual)
                # Relative imbalance of every species: unlike a limit on
                # dtheta/dt, this does not depend on how large the rates are.
                imbalance = np.abs(self.equations(u)[0]).max()
                if not imbalance < 1e-9:
                    raise ArithmeticError('balances are not closed')
                return u, i
        raise ArithmeticError('no convergence')


class Solution:
    """Coverages, rates and derivatives at the steady state of a Point."""

    def __init__(self, point, u, iterations):
        self.point = point
        self.u = u
        self.iterations = iterations
        self.ln_f, self.ln_r, _, _ = point.ln_rates(u)
        self.balances = point.network.balances(self.ln_f, self.ln_r)
        self.forward = np.exp(self.ln_f)
        self.reverse = np.exp(self.ln_r)
        self.theta = np.exp(u)
        self._net_rates()

    def _net_rates(self):
        """Net rates of all steps and turnover frequencies.

        Far from equilibrium the net rate is forward - reverse. Near it, the
        affinity A = ln(forward/reverse) is needed with more digits than the
        difference of the logarithms has. The affinities over a cycle add up
        to the free energy change of the gases (and sites) over the cycle, in
        which all adsorbates cancel. That is exactly zero for a closed loop.
        With A = -ln(1 - r/forward) for the pivots, whose r follow from the
        balances, this determines the small A of the other steps.
        """
        b = self.balances
        both = np.isfinite(self.ln_f) & np.isfinite(self.ln_r)
        self.both = both
        affinity = np.full(len(both), math.inf)
        affinity[both] = self.ln_f[both] - self.ln_r[both]
        affinity[~np.isfinite(self.ln_f)] = -math.inf
        others, pivots = np.array(b.others, int), np.array(b.pivots, int)
        near = np.abs(affinity) < _NEAR_EQUILIBRIUM
        # steps whose cycle has only reversible steps
        closed = np.array([both[k] and all(
            both[p] for p, c in zip(pivots, b.reduced[:, i]) if c)
            for i, k in enumerate(others)], bool)
        self.small = np.nonzero(near[others] & closed)[0]
        self.small_pivots = np.nonzero(near[pivots])[0]
        self.large_pivots = np.nonzero(~near[pivots] & both[pivots])[0]
        rates = self._from_affinity(np.arange(len(both)), affinity)
        if len(self.small):
            m = others[self.small]
            p = pivots[self.small_pivots]
            coupling = b.reduced[np.ix_(self.small_pivots, self.small)]
            constant = np.array([self._cycle_affinity(i)
                                 for i in self.small])
            q = self.large_pivots
            constant += affinity[pivots[q]] @ b.reduced[np.ix_(q, self.small)]
            A = affinity[m]
            for _ in range(50):
                rates[m] = self._from_affinity(m, A)
                rp = -b.reduced[self.small_pivots] @ rates[others]
                x = rp/self.forward[p]
                if not (x < 1).all():
                    raise ArithmeticError('net rate above the forward rate')
                f = A - constant + np.log1p(-x) @ coupling
                jac = np.eye(len(m)) + (coupling.T/(self.forward[p] - rp)
                                        ) @ (coupling*self._reverse(m, A))
                dA = np.linalg.solve(jac, -f)
                A = A + dA
                if (np.abs(dA) <= 1e-13*np.abs(A)).all():
                    break
            affinity[m] = A
            rates[m] = self._from_affinity(m, A)
        rates[pivots] = -b.reduced @ rates[others]
        self.affinity = affinity
        self.rates = rates
        self.tof = b.tof @ rates[others]

    def _reverse(self, steps, affinity):
        return self.forward[steps]*np.exp(-affinity)

    def _from_affinity(self, steps, affinity):
        A = affinity
        with np.errstate(over='ignore', invalid='ignore'):
            return np.where(A >= 0, -self.forward[steps]*np.expm1(-A),
                            self.reverse[steps]*np.expm1(A))

    def _cycle_affinity(self, i):
        """Sum of the affinities over cycle i, from its overall reaction."""
        b, pt = self.balances, self.point
        kT = pt.kB*pt.temperature
        # exact sum of the energies, so that it is zero at equilibrium
        energy = sum((n*Fraction(e) for n, e in zip(
            b.cycle_gas[i], pt.gas_energies) if n), Fraction(0))
        energy += sum((n*Fraction(pt.site_energies[j]) for n, j in zip(
            b.cycle_site[i], pt.network.site_index) if n), Fraction(0))
        out = -float(energy)/kT
        out -= math.fsum(float(n)*x for n, x in zip(b.cycle_gas[i], pt.ln_p)
                         if n)
        out -= math.fsum(float(n)*x for n, x in zip(
            b.cycle_site[i], self.u[pt.n_ads:]) if n)
        return out

    def tof_derivatives(self, parameters=None, gas_energies=None,
                        site_energies=None, temperature=None, ln_p=None):
        """Derivatives of the turnover frequencies along m directions. Each
        argument is an array (number of inputs, m) with the change of those
        inputs along every direction (None if they do not change)."""
        pt, net, b = self.point, self.point.network, self.balances
        given = [x for x in (parameters, gas_energies, site_energies,
                             temperature, ln_p) if x is not None]
        m = np.shape(given[0])[-1]
        n_ads = pt.n_ads

        def seeded(values, seeds):
            if seeds is None:
                return list(values)
            return [Dual(v, np.concatenate([s, np.zeros(n_ads)]))
                    if np.any(s) else v for v, s in zip(values, seeds)]

        # dual numbers for the inputs and, unless ideal, for the coverages
        theta = [0.]*n_ads
        if not pt.ideal:
            theta = [Dual(float(self.theta[i]), np.concatenate(
                [np.zeros(m), self.theta[i]*np.eye(n_ads)[i]]))
                for i in range(n_ads)]
        T = pt.temperature
        if temperature is not None:
            T = seeded([T], [np.ravel(temperature)])[0]
        _, df, _, dr = pt.ln_rate_constants(
            seeded(pt.parameters, parameters), theta,
            seeded(pt.gas_energies, gas_energies),
            seeded(pt.site_energies, site_energies), T, m + n_ads)
        jf, jr = net.order_f.copy(), net.order_r.copy()
        jf[:, :n_ads] += df[:, m:]
        jr[:, :n_ads] += dr[:, m:]
        df, dr = df[:, :m], dr[:, :m]
        if ln_p is not None:
            df = df + net.gas_order_f @ ln_p
            dr = dr + net.gas_order_r @ ln_p

        # implicit function theorem: how ln(theta) follows the inputs
        _, matrix, weights = pt.equations(self.u)
        matrix = matrix.copy()
        matrix[:n_ads] = weights @ np.concatenate([jf, jr])
        rhs = np.zeros((pt.n, m))
        rhs[:n_ads] = -weights @ np.concatenate([df, dr])
        du = np.linalg.solve(matrix, rhs)
        df = df + jf @ du  # total derivatives of ln(forward), ln(reverse)
        dr = dr + jr @ du

        # net rates away from equilibrium
        others, pivots = np.array(b.others, int), np.array(b.pivots, int)
        rates = self.rates
        d_rates = np.where(
            np.isfinite(self.ln_f)[:, None], rates[:, None]*df,
            rates[:, None]*dr)
        d_affinity = df - dr
        d_rates += np.where(self.both[:, None],
                            self.reverse[:, None]*d_affinity, 0.)
        if len(self.small):
            # derivative of the equations solved in _net_rates
            k = others[self.small]
            p = pivots[self.small_pivots]
            coupling = b.reduced[np.ix_(self.small_pivots, self.small)]
            q = self.large_pivots
            constant = (b.reduced[np.ix_(q, self.small)].T
                        @ d_affinity[pivots[q]])
            for j, i in enumerate(self.small):
                constant[j] += self._cycle_affinity_derivative(
                    i, m, gas_energies, site_energies, temperature, ln_p, du)
            reverse = self._reverse(k, self.affinity[k])
            reverse_p = self.forward[p] - rates[p]
            d_rates[k] = rates[k][:, None]*df[k]
            dp = (-b.reduced[self.small_pivots] @ d_rates[others]
                  - rates[p][:, None]*df[p])/reverse_p[:, None]
            jac = np.eye(len(k)) + (coupling.T/reverse_p) @ (coupling*reverse)
            dA = np.linalg.solve(jac, constant + coupling.T @ dp)
            d_rates[k] += reverse[:, None]*dA
        return b.tof @ d_rates[others]

    def _cycle_affinity_derivative(self, i, m, gas_energies, site_energies,
                                   temperature, ln_p, du):
        b, pt = self.balances, self.point
        kT = pt.kB*pt.temperature
        gas = np.array([float(n) for n in b.cycle_gas[i]])
        site = np.array([float(n) for n in b.cycle_site[i]])
        out = -site @ du[pt.n_ads:]
        if gas_energies is not None:
            out = out - gas @ gas_energies/kT
        if site_energies is not None:
            out = out - site @ np.asarray(site_energies)[
                pt.network.site_index]/kT
        if temperature is not None:
            energy = gas @ np.array(pt.gas_energies) + site @ np.array(
                pt.site_energies)[pt.network.site_index]
            out = out + energy/kT/pt.temperature*np.ravel(temperature)
        if ln_p is not None:
            out = out - gas @ ln_p
        return out


class Float64Solver(SteadyStateSolver):
    """Steady-state solver in 64-bit floats. Select it in the setup file with

        solver = 'Float64Solver'

    It solves the same equations as the numbers solver, and stores the same
    outputs (as floats). `tolerance`, `decimal_precision`, `fix_x_star` and
    `perturbation_size` have no effect.
    """
    # ReactionModel.run uses numerical_representation = 'python' with it
    float_only = True

    def __init__(self, reaction_model=None):
        SteadyStateSolver.__init__(self, reaction_model)
        self._float64_network = None
        self._float64_solution = None
        self._float64_tofs = None

    # setting up and solving

    def compile(self):
        compiled = self._compiled
        SteadyStateSolver.compile(self)
        if not compiled or self._float64_network is None:
            # The version of the function without derivatives, which works for
            # all interaction models when only the energies are dual numbers.
            source = templates['rate_constants_no_derivatives']
            local = {}
            exec(source, vars(steady_state_solver), local)
            self._float64_rate_constants = local['rate_constants']
            self._float64_network = Network(self)

    def _point(self, rxn_parameters):
        return Point(
            self._float64_network, self._float64_rate_constants,
            self.rate_constants,
            self.interaction_response_function,
            self.adsorbate_interaction_model in [None, 'ideal'],
            _floats(rxn_parameters), _floats(self._gas_energies),
            _floats(self._site_energies), float(self.temperature),
            float(self._kB), _floats(self.gas_pressures))

    def _guess_to_ln(self, numbers):
        if self.numbers_type == 'exponential':
            return np.array([float(x) for x in numbers])
        out = []
        for x in numbers:
            x = abs(float(x))
            out.append(_MIN_LN if x == 0 else -_MIN_LN if math.isinf(x)
                       else 2*math.log(x))
        return np.array(out)

    def _solve(self, rxn_parameters, numbers=None):
        """Solution for rxn_parameters, starting from numbers."""
        point = self._point(rxn_parameters)
        key = (tuple(point.parameters), tuple(point.gas_energies),
               tuple(point.site_energies), point.temperature,
               tuple(point.ln_p))
        solution = self._float64_solution
        if solution is None or solution.key != key:
            if numbers is None:
                numbers = self._numbers
            if numbers is None:
                raise ValueError('No initial numbers supplied. Mapper must '
                                 'supply initial guess')
            try:
                with np.errstate(all='ignore'):
                    u, n_iter = point.solve(self._guess_to_ln(numbers))
                    solution = Solution(point, u, n_iter)
            except (ArithmeticError, ValueError,
                    np.linalg.LinAlgError) as error:
                self.log('rootfinding_cancel', n_iter=0, resid=str(error))
                raise ValueError('Solver cancellation: {}. (resid=1e99)'
                                 .format(error))
            self.log('rootfinding_success', n_iter=n_iter, priority=1)
            solution.key = key
            self._float64_solution = solution
        self._rxn_parameters = rxn_parameters
        self._coverage = [float(t) for t in solution.theta]
        if self.numbers_type == 'exponential':
            self._numbers = [float(x) for x in solution.u]
        else:
            self._numbers = [math.exp(max(x, _MIN_LN)/2) for x in solution.u]
        return solution

    def get_coverage(self, rxn_parameters, c0=None, findrootArgs={}):
        if c0 is None:
            raise ValueError('No initial numbers supplied. Mapper must supply '
                             'initial guess')
        self._solve(rxn_parameters, c0)
        return list(self._coverage)

    def change_x_to_theta(self, x):
        point = self._float64_network
        u = self._guess_to_ln(x)
        for group, total in zip(point.groups, point.totals):
            u[group] += math.log(total) - log_sum(
                u[group], np.ones(len(group)))[0]
        return [float(t) for t in np.exp(u)]

    def get_residual(self, coverages, validate_coverages=True,
                     refresh_rate_constants=True):
        """Largest relative imbalance of the coverages, as |ln(production/
        consumption)|."""
        if refresh_rate_constants:
            self._rxn_parameters = self.scaler.get_rxn_parameters(
                self._descriptors)
        u = np.array([math.log(c) if c > 0 else _MIN_LN
                      for c in _floats(coverages)])
        try:
            with np.errstate(all='ignore'):
                r = self._point(self._rxn_parameters).equations(u, False)[0]
        except (ArithmeticError, ValueError):
            return 1e99
        resid = float(np.abs(r).max())
        return resid if math.isfinite(resid) else 1e99

    # rates

    def get_rate(self, rxn_parameters, coverages=None, verify_coverages=True,
                 **coverage_kwargs):
        solution = self._solve(rxn_parameters)
        return [float(r) + 0. for r in solution.rates]

    def get_turnover_frequency(self, rxn_parameters, rates=None,
                               verify_coverages=True):
        if self._float64_tofs is not None:  # see get_selectivity_control
            return self._float64_tofs
        if rates is not None:
            return SteadyStateSolver.get_turnover_frequency(
                self, rxn_parameters, rates)
        solution = self._solve(rxn_parameters)
        self._turnover_frequency = [float(t) + 0. for t in solution.tof]
        return self._turnover_frequency

    def get_directional_rates(self, rxn_parameters):
        solution = self._solve(rxn_parameters)
        self._directional_rates = [
            float(r) for r in np.concatenate(
                [solution.forward, solution.reverse])]
        return self._directional_rates

    # derivatives of the rates

    def get_rate_control(self, rxn_parameters):
        """Degrees of rate control by automatic differentiation.

        Where a transition state is exactly level with the initial or final
        state, or a step has no transition state and its two ends are level,
        the rate depends on the direction in which an energy changes. The
        value for lowering or raising it is returned then, not the mean."""
        solution = self._solve(rxn_parameters)
        n_par = len(solution.point.parameters)
        n = len(self.adsorbate_names) + len(self.transition_state_names)
        with np.errstate(all='ignore'):
            d_tof = solution.tof_derivatives(
                parameters=np.eye(n_par)[:, :n])
        kT = solution.point.kB*solution.point.temperature
        return [[float(-kT*x/tof) + 0. for x in row] + [0.]*(n_par - n)
                if tof else [0.]*n_par
                for tof, row in zip(solution.tof, d_tof)]

    def get_selectivity_control(self, rxn_parameters):
        """Degrees of selectivity control by automatic differentiation."""
        solution = self._solve(rxn_parameters)
        n_par = len(solution.point.parameters)
        with np.errstate(all='ignore'):
            d_tof = solution.tof_derivatives(parameters=np.eye(n_par))
        kT = solution.point.kB*solution.point.temperature
        # get_selectivity works on dual numbers as on floats
        self._float64_tofs = [Dual(float(t), d)
                              for t, d in zip(solution.tof, d_tof)]
        try:
            selectivities = self.get_selectivity(rxn_parameters)
        finally:
            self._float64_tofs = None
        return [[float(-kT*x/s.v) + 0. for x in s.d]
                if isinstance(s, Dual) and s.v else [0.]*n_par
                for s in selectivities]

    def get_rxn_order(self, rxn_parameters, epsilon=None):
        """Reaction orders d ln(TOF)/d ln(p) by automatic differentiation.
        A gas with zero pressure has order 0."""
        solution = self._solve(rxn_parameters)
        with np.errstate(all='ignore'):
            d_tof = solution.tof_derivatives(ln_p=np.diag(
                np.isfinite(solution.point.ln_p).astype(float)))
        self._rxn_order = [
            [_log_derivative(tof, row[i])
             for tof, row in zip(solution.tof, d_tof)]
            for i in range(len(self.gas_names))]
        return self._rxn_order

    def get_apparent_activation_energy(self, rxn_parameters, epsilon=1e-5):
        """Apparent activation energies T^2 d ln|TOF|/dT, in the units of the
        other solvers.

        The derivatives of the rates to the temperature and the energies are
        automatic. How the free energies (and pressures) themselves change
        with temperature comes from the thermodynamics code, which only gives
        values, so those are central differences over T*(1 -+ epsilon)."""
        solution = self._solve(rxn_parameters)
        T = float(self.temperature)
        descriptors = list(self._rxm.mapper._descriptors)

        def inputs(temperature):
            self.temperature = temperature
            at = list(descriptors)
            if 'temperature' in self._rxm.descriptor_names:
                at[self._rxm.descriptor_names.index('temperature')] = \
                    temperature
            point = self._point(self._rxm.scaler.get_rxn_parameters(at))
            return [np.array(x) for x in (
                point.parameters, point.gas_energies, point.site_energies,
                np.where(np.isfinite(point.ln_p), point.ln_p, 0.))]

        old = self.temperature
        try:
            high, low = inputs(T*(1 + epsilon)), inputs(T*(1 - epsilon))
        finally:
            inputs(old)
        change = [((h - l)/(2*epsilon*T))[:, None]
                  for h, l in zip(high, low)]
        with np.errstate(all='ignore'):
            d_tof = solution.tof_derivatives(
                parameters=change[0], gas_energies=change[1],
                site_energies=change[2], temperature=np.ones((1, 1)),
                ln_p=change[3])
        R = 8.31447e-3/96.485307  # units of eV, as in MeanFieldSolver
        self._apparent_activation_energy = [
            R*T**2*_log_derivative(tof, row[0])
            for tof, row in zip(solution.tof, d_tof)]
        return self._apparent_activation_energy


def _log_derivative(x, dx):
    """d ln|x|, which is undefined where x is zero but changes."""
    if x:
        return float(dx/x)
    return 0. if dx == 0 else math.nan
