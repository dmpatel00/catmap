"""The C backend of the numbers solver gives the same numbers as the Python
solver, to the last digit, and leaves what it cannot do to it."""
import collections
import ctypes
import importlib
import os
import random
import sys
import warnings

import mpmath as mp
import pytest

import catmap
from catmap.solvers import c_backend
import tutorial_models as tm
from test_rate_consistency import alkaline_her_with_gas_energies


def _solver_modules():
    """catmap loads its solvers a second time as the package 'solvers'."""
    path = os.path.dirname(catmap.__file__)
    if path not in sys.path:
        sys.path.append(path)
    return [importlib.import_module(p + 'numbers_solver')
            for p in ('catmap.solvers.', 'solvers.')]


def _raw(values):
    """All digits, not only what repr() or float() shows."""
    return [mp.mpf(v)._mpf_ for v in values]


def _outcome(solve):
    try:
        return 'solved', _raw(solve())
    except ValueError as error:
        return 'failed', str(error)


@pytest.fixture
def side_by_side(monkeypatch, c_library):
    """Do every solve with both backends and require the same outcome.
    Returns the counts of what was compared."""
    counts = collections.Counter()
    rng = random.Random(0)

    def make(module):
        original = module.SteadyStateNumbersSolver.get_steady_state_numbers
        backend = module.c_backend

        def check_rate_functions(self, fn, jac):
            """Rates and Jacobian at coverages far from the solution."""
            kind = backend._kind(fn)
            groups = backend._input_groups(self, kind)
            model = backend.get_model(self, kind, groups)
            spread = rng.choice([0, 1, 5, 20])
            x = [mp.mpf(rng.uniform(.1, 3))*mp.mpf(10)**-rng.uniform(0, spread)
                 for _ in range(model.n)]
            theta, f, J = model.evaluate(groups, x)
            expected = self.change_x_to_theta(x)
            assert _raw(theta) == _raw(expected)
            assert _raw(f) == _raw(fn(expected))
            assert _raw(J) == _raw(v for row in jac(expected).tolist()
                                   for v in row)
            covered = float(sum(expected[:len(self.adsorbate_names)]))
            counts['low' if covered < .2 else
                   'middle' if covered < .3 else 'high'] += 1

        def both(self, rxn_parameters, fn, jac, c0=None):
            def run_c():
                result = backend.solve_numbers(self, rxn_parameters, fn, c0)
                counts['left to Python'] += result is None
                return result if result is not None else run_python()

            def run_python():
                self._rxm.solver_backend = 'python'
                try:
                    return original(self, rxn_parameters, fn, jac, c0)
                finally:
                    self._rxm.solver_backend = 'c'

            in_c = _outcome(run_c)
            numbers_c = _raw(self._numbers) if in_c[0] == 'solved' else None
            in_python = _outcome(run_python)
            assert in_c == in_python
            if numbers_c:
                assert numbers_c == _raw(self._numbers)
            counts[in_c[0]] += 1
            if counts['solved'] + counts['failed'] <= 60:
                check_rate_functions(self, fn, jac)
            return run_python()

        monkeypatch.setattr(module.SteadyStateNumbersSolver,
                            'get_steady_state_numbers', both)

    for module in _solver_modules():
        make(module)
    return counts


@pytest.mark.parametrize('name, attrs', [
    ('CO_oxidation', dict(resolution=4)),
    ('CO_oxidation', dict(resolution=3, decimal_precision=50, tolerance=1e-30)),
    ('CO_oxidation_interactions', dict(resolution=2)),
    ('EtOH_second_order', dict(resolution=1)),
    ('alkaline_HER_Pt', dict(resolution=[4, 2])),
    ('HER', dict(resolution=3)),
])
def test_same_numbers_as_python(name, attrs, tmp_path, side_by_side):
    tm.run_model(name, tmp_path, 'fast', attrs=dict(attrs, solver_backend='c'))
    assert side_by_side['solved']
    assert not side_by_side['left to Python']
    if name == 'CO_oxidation':
        assert side_by_side['failed']  # failed attempts are compared too
    if name == 'CO_oxidation_interactions':
        # all pieces of the interaction response function
        assert side_by_side['low'] and side_by_side['high']


def test_gas_energies_that_are_rounded(tmp_path, monkeypatch, side_by_side):
    """Sums of float energies are rounded to double precision, as in Python."""
    monkeypatch.chdir(tmp_path)
    alkaline_her_with_gas_energies(tmp_path, solver_backend='c')
    assert side_by_side['solved'] and not side_by_side['left to Python']


def test_exponential_numbers(tmp_path, side_by_side):
    """Often singular: those solves continue in Python."""
    tm.run_model('HER', tmp_path, 'fast', attrs=dict(
        resolution=3, numbers_type='exponential', solver_backend='c'))
    assert side_by_side['solved'] > side_by_side['left to Python']


def _tape_value(fn, x):
    """fn(x) from the recorded operations, evaluated with mpmath."""
    tape = c_backend.Tape()
    results = tape.explore(fn, tape.node('input', 'x', 0))
    values = []
    for op, *args in tape.nodes:
        a = [values[i] for i in args if isinstance(i, int) and i < len(values)]
        values.append(
            x if op == 'input' else
            mp.mp.make_mpf(args[0]) if op == 'const' else
            a[0] + a[1] if op == 'add' else a[0] - a[1] if op == 'sub' else
            a[0]*a[1] if op == 'mul' else
            (a[0]/a[1] if a[1] else mp.nan) if op == 'div' else
            -a[0] if op == 'neg' else
            +a[0] if op == 'mpf' else
            values[args[0]]*args[1] if op == 'mulsi' else
            values[args[0]]**args[1] if op == 'powsi' and values[args[0]] else
            mp.nan if op == 'powsi' else
            values[args[3]] if {'le': values[args[1]] <= values[args[2]],
                                'lt': values[args[1]] < values[args[2]],
                                'eq': values[args[1]] == values[args[2]],
                                }[args[0]] else values[args[4]])
    return [values[tape.ref(r)] for r in results]


@pytest.mark.parametrize('theta', [0, .1, .2, .2001, .25, .3, .3001, .9])
def test_every_piece_of_the_response_function(theta):
    from catmap.functions import smooth_piecewise_linear
    theta = mp.mpf(theta)
    assert (_tape_value(smooth_piecewise_linear, theta)
            == list(smooth_piecewise_linear(theta)))


def test_row_of_max_matches_python():
    from catmap.functions import row_of_max
    rows = [[1], [2], [3]]
    for values in ([3, 1, 2], [1, 3, 2], [1, 2, 3], [3, 3, 1], [1, 3, 3]):
        tape = c_backend.Tape()
        picked = tape.row_of_max(values, rows, max(values))
        # plain numbers: the recorded choice is between constants
        node = tape.nodes[picked[0].i]

        def follow(node):
            if node[0] == 'const':
                return mp.mp.make_mpf(node[1])
            _, op, a, b, yes, no = node
            equal = tape.nodes[a] == tape.nodes[b]
            return follow(tape.nodes[yes if equal else no])
        assert follow(node) == row_of_max(values, rows, max(values))[0]


def test_data_dependent_branch_is_refused():
    tape = c_backend.Tape()
    with pytest.raises(NotImplementedError):
        bool(tape.node('input', 'x', 0) > 1)


def _run_small(tmp_path, **attrs):
    return tm.run_model('CO_oxidation', tmp_path, 'fast',
                        attrs=dict(attrs, resolution=2))


def test_python_solver_without_compiler(tmp_path, monkeypatch):
    """No compiler: one warning, and the results of the Python solver."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    expected = _run_small(tmp_path / 'a')
    monkeypatch.setenv('CC', str(tmp_path / 'no-such-compiler'))
    monkeypatch.setenv('CATMAP_CACHE_DIR', str(tmp_path / 'cache'))
    for module in _solver_modules():
        monkeypatch.setattr(module.c_backend, '_library', None)
        monkeypatch.setattr(module.c_backend, '_library_error', None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert _run_small(tmp_path / 'b', solver_backend='c') == expected
    assert sum('MPFR' in str(w.message) for w in caught) == 1


def test_fix_x_star_uses_the_python_solver(tmp_path, c_library, monkeypatch):
    def fail(*args):
        raise AssertionError('should not be used')
    for module in _solver_modules():
        monkeypatch.setattr(module.c_backend, 'get_model', fail)
    _run_small(tmp_path, solver_backend='c', fix_x_star=True)


def test_unknown_backend(tmp_path):
    with pytest.raises(AttributeError, match='solver_backend'):
        _run_small(tmp_path, solver_backend='fortran')


@pytest.mark.parametrize('numerator', [0, 1])
def test_nan_and_infinity_are_left_to_python(numerator, c_library):
    """The rates 0/0 and 1/0, for one adsorbate and its free site."""
    ints, ops = c_backend._ints, c_backend.OPS
    # registers: 0, 1 coverages; 2 constant; 3 zero; 4 constant/zero
    rates = [ops['sub'], 3, 0, 0, 0, 0, ops['div'], 4, 2, 3, 0, 0]
    model = c_library.cm_new(
        100, ints([100]*5), 5, 2, 1, c_backend._encode([numerator]), 0, 2, 1, ints([4, 4]),
        ints([-1]*4), ints([0, 0]), c_backend._encode([1]), 0, 10,
        ints(rates), 2, ints([]), 0)
    status, n_iter = ctypes.c_int(), ctypes.c_int()
    c_library.cm_solve(model, b'', c_backend._encode([1, 1]),
                       c_backend._encode([1e-50]), 5,
                       ctypes.byref(status), ctypes.byref(n_iter))
    c_library.cm_free(model)
    assert status.value == c_backend.NOT_A_NUMBER


FUNCTIONS = ['rate_constants', 'elementary_rates',
             'ideal_mean_field_steady_state',
             'interacting_mean_field_steady_state']


@pytest.mark.parametrize('name, attrs', [
    ('CO_oxidation', {}),
    ('CO_oxidation_interactions', dict(resolution=2)),
    ('EtOH_second_order', dict(resolution=1)),
    ('alkaline_HER_Pt', dict(resolution=2)),  # with rate control
    ('ORR_thermo', {}),
])
def test_functions_outside_the_solver(name, attrs, tmp_path, monkeypatch,
                                      c_library):
    """Each call of a generated function gives the same digits in C."""
    counts = collections.Counter()

    def make(backend):
        original = backend.call

        def both(solver, function, *inputs):
            result = original(solver, function, *inputs)
            if result is None:
                counts['left to Python'] += 1
                return None
            args = list(inputs)
            if function in ('rate_constants',
                            'interacting_mean_field_steady_state'):
                args[-1] = args[-1][0]
                args += [solver.interaction_response_function, mp.mpf,
                         mp.matrix, mp.exp, mp.sqrt]
            else:
                args += [mp.mpf, mp.matrix]
            expected = getattr(solver, function)(*args)
            if function == 'rate_constants':
                expected = expected[0] + expected[1]
            assert _raw(result) == _raw(expected)
            counts[function] += 1
            return result
        monkeypatch.setattr(backend, 'call', both)

    for module in _solver_modules():
        make(module.c_backend)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*C backend')
        tm.run_model(name, tmp_path, 'fast',
                     attrs=dict(attrs, solver_backend='c'))
    assert counts['rate_constants'] and counts['elementary_rates']
    assert counts[FUNCTIONS[2]] or counts[FUNCTIONS[3]]
    assert counts['left to Python'] < .1*sum(counts.values())


def _c_function(source, *inputs):
    class Solver:
        _function_strings = {'f': source}
    signatures = [[c_backend._signature(v) for v in inputs]]
    return c_backend.CFunction(Solver, 'f', signatures,
                               c_backend.library())(list(inputs))


@pytest.mark.parametrize('body', [
    'x[0] + x[1] + x[2]',            # floats first, then an mpf
    'x[2] + x[0] + x[1]',            # always an mpf
    'mpf(0) + x[0] + x[1]',          # an mpf from the start
    '(x[0] + x[1])*3 + x[2]',
    'max([x[0], x[2]]) - x[1]',      # the float is the larger one
    'max([x[1], x[2]]) - x[0]',      # the mpf is the larger one
    '-max([x[1], x[2]])/x[0]',
])
def test_floats_are_rounded_like_floats(body, c_library):
    source = 'def f(x, mpf, matrix):\n    return [{}]'.format(body)
    x = [1.1, 0.123456789, mp.mpf(1)/3]
    locs = {}
    exec(source, {}, locs)
    assert _raw(_c_function(source, *x)) == _raw(locs['f'](x, mp.mpf, None))


def test_what_floats_cannot_do_in_c_is_refused(c_library):
    for body in ('sum(x)', 'x[0]**2'):
        with pytest.raises(NotImplementedError):
            _c_function('def f(x, mpf, matrix): return [{}]'.format(body),
                        1.1, 0.2, 0.3)


def test_exponent_out_of_range_is_left_to_python(c_library):
    source = 'def f(x, mpf, matrix): return [x[0]*x[0]]'
    assert _c_function(source, mp.ldexp(1, -2**62 + 10)) is None
    assert _c_function(source, mp.ldexp(1, 2**62 - 10)) is None
