"""Optional C backend of the numbers solver (``solver_backend = 'c'``).

The rate equations are not written again in C. The Python functions that
CatMAP generates for a model (the steady-state function and its Jacobian)
are run once with symbolic numbers that record each operation. Operations
that occur twice are kept once and terms that are zero are dropped. The
recorded list is then replayed by a small C library, numbers_solver.c, which
also does the Newton iterations. It uses MPFR, which rounds like mpmath, so
the results are the same to the last digit.

The library is the same for all models. It is compiled on first use with the
C compiler (``CC``, default ``cc``) and kept in ``$CATMAP_CACHE_DIR``
(default ``~/.cache/catmap``). ``CFLAGS`` and ``LDFLAGS`` are passed on, in
case MPFR and GMP are in an unusual place.

Whatever the backend cannot do is left to the Python solver: solve_numbers()
returns None and the caller continues in Python.
"""
import ctypes
import hashlib
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import warnings
import weakref

import mpmath as mp
from mpmath.libmp import MPZ, from_man_exp

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'numbers_solver.c')

# instruction codes, in the order of the enum in numbers_solver.c
OPS = {op: i for i, op in enumerate(
    ['add', 'sub', 'mul', 'div', 'neg', 'exp', 'sqrt', 'mulsi', 'powsi',
     'le', 'lt', 'eq'])}

# return codes of cm_solve
CONVERGED, GUESS_CONVERGED, CANCELLED, MAXITER, SINGULAR, NOT_A_NUMBER = range(6)


# --- Recording the operations of the generated functions ----------------------

class Tape:
    """The recorded operations. A node is a tuple (operation, *arguments)
    where the arguments are numbers of earlier nodes."""

    def __init__(self):
        self.nodes = []
        self._index = {}
        self.decisions = None

    def node(self, *key):
        if key not in self._index:
            self._index[key] = len(self.nodes)
            self.nodes.append(key)
        return Sym(self, self._index[key])

    def ref(self, value):
        """Node number of a symbolic or a plain number."""
        if isinstance(value, Sym):
            return value.i
        return self.node('const', mp.mpf(value)._mpf_).i

    def commutative(self, op, a, b):
        return self.node(op, *sorted((self.ref(a), self.ref(b))))

    def select(self, cond, a, b):
        """a if cond else b, decided when the operations are replayed."""
        if isinstance(a, (list, tuple)):
            return [self.select(cond, x, y) for x, y in zip(a, b)]
        ra, rb = self.ref(a), self.ref(b)
        if ra == rb:
            return a
        return self.node('select', cond.op, cond.a, cond.b, ra, rb)

    def explore(self, fn, *args, **kwargs):
        """Call fn for both outcomes of each comparison it makes and combine
        the results. For small functions: the number of calls grows with
        the number of paths through fn."""
        def go(prefix):
            self.decisions = list(prefix)
            try:
                return fn(*args, **kwargs)
            except _Undecided as undecided:
                cond = undecided.args[0]
            finally:
                self.decisions = None
            return self.select(cond, go(prefix + [True]), go(prefix + [False]))
        return go([])

    # versions for symbolic numbers of functions the templates use

    def max(self, *values):
        values = list(values[0]) if len(values) == 1 else values
        if not any(isinstance(v, Sym) for v in values):
            return max(values)
        top = values[0]
        for v in values[1:]:
            top = self.select(Condition(self, 'lt', top, v), v, top)
        return top

    def row_of_max(self, values, rows, top):
        """catmap.functions.row_of_max. A row is None when its value is the
        largest of the others, which come first, so it is never picked."""
        pairs = [(v, r) for v, r in zip(values, rows) if r is not None]
        row = pairs[-1][1]
        for v, r in reversed(pairs[:-1]):
            row = self.select(Condition(self, 'eq', v, top), r, row)
        return row


class _Undecided(Exception):
    pass


class Condition:
    def __init__(self, tape, op, a, b):
        self.tape, self.op = tape, op
        self.a, self.b = tape.ref(a), tape.ref(b)

    def __bool__(self):
        decisions = self.tape.decisions
        if decisions is None:
            raise NotImplementedError(
                'the generated function branches on a coverage or energy')
        if decisions:
            return decisions.pop(0)
        raise _Undecided(self)


def _is(value, number):
    return not isinstance(value, Sym) and value == number


class Sym:
    """A number that records what is done with it. Only simplifications that
    are exact are made (x + 0, x*1, x*0, x*-1)."""
    __slots__ = ('tape', 'i')
    __hash__ = None

    def __init__(self, tape, i):
        self.tape, self.i = tape, i

    def __neg__(self):
        return self.tape.node('neg', self.i)

    def __add__(self, other):
        if _is(other, 0):
            return self
        return self.tape.commutative('add', self, other)
    __radd__ = __add__

    def __sub__(self, other):
        if _is(other, 0):
            return self
        return self.tape.node('sub', self.i, self.tape.ref(other))

    def __rsub__(self, other):
        if _is(other, 0):
            return -self
        return self.tape.node('sub', self.tape.ref(other), self.i)

    def __mul__(self, other):
        if _is(other, 0):
            return 0
        if _is(other, 1):
            return self
        if _is(other, -1):
            return -self
        if isinstance(other, int) and abs(other) < 2**31:
            return self.tape.node('mulsi', self.i, other)
        return self.tape.commutative('mul', self, other)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self.tape.node('div', self.i, self.tape.ref(other))

    def __rtruediv__(self, other):
        if _is(other, 0):
            return 0
        return self.tape.node('div', self.tape.ref(other), self.i)

    def __pow__(self, n):
        if not isinstance(n, int) or abs(n) >= 2**31:
            raise NotImplementedError('power {!r}'.format(n))
        if n == 2:
            return self*self
        return self.tape.node('powsi', self.i, n)

    def __le__(self, other): return Condition(self.tape, 'le', self, other)
    def __lt__(self, other): return Condition(self.tape, 'lt', self, other)
    def __ge__(self, other): return Condition(self.tape, 'le', other, self)
    def __gt__(self, other): return Condition(self.tape, 'lt', other, self)
    def __eq__(self, other): return Condition(self.tape, 'eq', self, other)


class _Matrix(list):
    """What the generated functions need of self._matrix."""
    rows = property(len)


def _function_sources(solver, kind):
    return [solver._function_strings['{}_mean_field_{}'.format(kind, f)]
            for f in ('steady_state', 'jacobian')]


def record(solver, kind, n_params):
    """Record the steady-state function and the Jacobian of a model on one
    tape, so that the Jacobian reuses the rate constants and rates of the
    steady-state function. kind is 'ideal' or 'interacting'.

    Returns (nodes, number of input nodes, nodes of dtheta/dt, nodes of the
    Jacobian by row with -1 for zero, number of species). The coverages are
    the last inputs."""
    tape = Tape()
    n = len(solver.adsorbate_names) + len(solver.site_names) - 1

    def inputs(name, count):
        return [tape.node('input', name, i) for i in range(count)]

    functions = []
    for source in _function_sources(solver, kind):
        env = {'max': tape.max, 'row_of_max': tape.row_of_max}
        locs = {}
        exec(source, env, locs)
        functions.append(next(iter(locs.values())))

    # same order as _input_values()
    if kind == 'ideal':
        n_rxns = len(solver.elementary_rxns)
        kf, kr = inputs('kf', n_rxns), inputs('kr', n_rxns)
        p = inputs('p', len(solver.gas_names))
        theta = inputs('theta', n)
        args = (kf, kr, theta, p, mp.mpf, _Matrix)
    else:
        params = inputs('rxn_parameters', n_params)
        p = inputs('p', len(solver.gas_names))
        gas_energies = inputs('gas_energies', len(solver._gas_energies))
        site_energies = inputs('site_energies', len(solver._site_energies))
        T = inputs('T', 1)[0]
        theta = inputs('theta', n)
        response = solver.interaction_response_function

        def F(*a, **kw):
            return tape.explore(response, *a, **kw)

        args = (params, theta, p, gas_energies, site_energies, T, F,
                mp.mpf, _Matrix,
                lambda x: tape.node('exp', tape.ref(x)),
                lambda x: tape.node('sqrt', tape.ref(x)))
    n_inputs = len(tape.nodes)
    dtheta_dt = [tape.ref(v) for v in functions[0](*args)]
    jacobian = [-1 if _is(v, 0) else tape.ref(v)
                for row in functions[1](*args) for v in row]
    if len(dtheta_dt) != n or len(jacobian) != n*n:
        raise NotImplementedError('unexpected size of the rate functions')
    return tape.nodes, n_inputs, dtheta_dt, jacobian, n


def _arguments(node):
    """The nodes a node is computed from."""
    if node[0] in ('const', 'input'):
        return ()
    if node[0] == 'select':
        return node[2:]
    if node[0] in ('mulsi', 'powsi'):
        return node[1:2]
    return node[1:]


def assemble(nodes, n_inputs, dtheta_dt, jacobian):
    """Turn recorded nodes into instructions, leaving out unused ones.
    Registers are numbered inputs first, then constants, then results.

    Returns (constants, instructions of dtheta/dt, further instructions of
    the Jacobian, registers of dtheta/dt, registers of the Jacobian, number
    of registers)."""
    def needed_for(roots):
        seen, todo = set(), [r for r in roots if r >= 0]
        while todo:
            r = todo.pop()
            if r not in seen:
                seen.add(r)
                todo.extend(_arguments(nodes[r]))
        return seen

    first = needed_for(dtheta_dt)
    used = sorted(first | needed_for(jacobian))
    constants = [i for i in used if nodes[i][0] == 'const']
    results = [i for i in used if nodes[i][0] not in ('const', 'input')]
    parts = [[i for i in results if i in first],
             [i for i in results if i not in first]]
    register = {i: i for i in range(n_inputs)}
    for i in constants + parts[0] + parts[1]:
        register[i] = len(register)

    def instruction(i):
        node = nodes[i]
        if node[0] == 'select':
            args = [register[a] for a in node[2:]]
            return [OPS[node[1]], register[i]] + args
        args = [register[a] for a in _arguments(node)]
        if node[0] in ('mulsi', 'powsi'):
            args.append(node[2])
        return [OPS[node[0]], register[i]] + args + [0]*(4 - len(args))

    return ([nodes[i][1] for i in constants],
            [instruction(i) for i in parts[0]],
            [instruction(i) for i in parts[1]],
            [register[i] for i in dtheta_dt],
            [-1 if i < 0 else register[i] for i in jacobian],
            len(register))


# --- The C library ------------------------------------------------------------

def _cache_dir():
    path = os.environ.get('CATMAP_CACHE_DIR') or os.path.join(
        os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'),
        'catmap')
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        if os.access(path, os.W_OK):
            return path
    except OSError:
        pass
    return tempfile.mkdtemp(prefix='catmap-')


def _compile_command():
    cmd = shlex.split(os.environ.get('CC', 'cc')) + ['-O2', '-shared', '-fPIC']
    cmd += shlex.split(os.environ.get('CFLAGS', ''))
    libs = shlex.split(os.environ.get('LDFLAGS', ''))
    if os.path.exists(os.path.join(sys.prefix, 'include', 'mpfr.h')):  # conda
        lib = os.path.join(sys.prefix, 'lib')
        cmd.append('-I' + os.path.join(sys.prefix, 'include'))
        libs += ['-L' + lib, '-Wl,-rpath,' + lib]
    return cmd, libs + ['-lmpfr', '-lgmp']


def build_library():
    """Compile numbers_solver.c, or reuse the compiled one, and load it."""
    with open(SOURCE, 'rb') as f:
        source = f.read()
    cmd, libs = _compile_command()
    tag = hashlib.sha256(source + repr(
        (cmd, libs, platform.platform(), platform.machine())).encode())
    cache = _cache_dir()
    path = os.path.join(cache, 'numbers_solver_{}.so'.format(
        tag.hexdigest()[:16]))
    if not os.path.exists(path):
        # compile to a private name first: other processes may do the same
        fd, tmp = tempfile.mkstemp(suffix='.so', dir=cache)
        os.close(fd)
        try:
            run = subprocess.run(cmd + ['-o', tmp, SOURCE] + libs,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            if run.returncode:
                raise OSError('compiling {} failed:\n{}'.format(
                    SOURCE, run.stdout.strip()))
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    lib = ctypes.CDLL(path)
    p, i, s = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
    pi = ctypes.POINTER(i)
    lib.cm_new.restype = p
    lib.cm_new.argtypes = [i, i, i, i, s, i, i, i, pi, pi, pi, s, i, i,
                           pi, i, pi, i]
    lib.cm_solve.restype = s
    lib.cm_solve.argtypes = [p, s, s, s, i, pi, pi]
    lib.cm_fj.restype = p
    lib.cm_fj.argtypes = [p, s, s]
    lib.cm_free.restype = lib.cm_free_text.restype = None
    lib.cm_free.argtypes = lib.cm_free_text.argtypes = [p]
    return lib


_library = None
_library_error = None


def library():
    """The C library, or None (with one warning) if it cannot be built."""
    global _library, _library_error
    if _library is None and _library_error is None:
        try:
            _library = build_library()
        except OSError as error:
            _library_error = str(error)
            warnings.warn(
                "solver_backend = 'c' needs a C compiler and the MPFR and GMP "
                'headers (e.g. the package libmpfr-dev or mpfr); using the '
                'Python solver instead. ' + _library_error)
    return _library


# --- Numbers to and from C, exactly -------------------------------------------

def _encode(values):
    """Hexadecimal mantissas and binary exponents, as read by mpfr_strtofr."""
    out = []
    for v in values:
        sign, man, exp, _ = (v if hasattr(v, '_mpf_') else mp.mpf(v))._mpf_
        if not man and exp:
            raise OverflowError('infinite or not a number')
        out.append('{}0x{:x}p{}'.format('-' if sign else '', int(man), exp))
    return ' '.join(out).encode()


def _decode(text):
    items = text.split()
    return [mp.mp.make_mpf(from_man_exp(MPZ(int(man, 16)), int(exp)))
            for man, exp in zip(items[::2], items[1::2])]


def _ints(values):
    return (ctypes.c_int*max(len(values), 1))(*values)


# --- Solver -------------------------------------------------------------------

class CModel:
    """The recorded functions of one model, loaded in the C library."""

    def __init__(self, solver, kind, n_params, lib):
        nodes, n_inputs, dtheta_dt, jacobian, n = record(solver, kind, n_params)
        constants, f_ops, j_ops, f_reg, j_reg, n_reg = assemble(
            nodes, n_inputs, dtheta_dt, jacobian)
        sites, site_index, totals = _sites(solver)
        flat = [_ints([v for ins in ops for v in ins]) for ops in (f_ops, j_ops)]
        self.n = n
        self.lib = lib
        self.pointer = lib.cm_new(
            mp.mp.prec, n_reg, n_inputs, len(constants),
            _encode([mp.mp.make_mpf(c) for c in constants]), n_inputs - n,
            n, len(sites), _ints(f_reg), _ints(j_reg), _ints(site_index),
            _encode(totals), int(solver.numbers_type == 'exponential'),
            solver.max_damping_iterations,
            flat[0], len(f_ops), flat[1], len(j_ops))
        weakref.finalize(self, lib.cm_free, self.pointer)

    def solve(self, inputs, x0, tolerance, maxiter):
        """Returns (return code, iterations, coverages, numbers, residual)."""
        status, n_iter = ctypes.c_int(), ctypes.c_int(1)
        text = self.lib.cm_solve(
            self.pointer, _encode(inputs), _encode(x0), _encode([tolerance]),
            maxiter, ctypes.byref(status), ctypes.byref(n_iter))
        if status.value in (SINGULAR, NOT_A_NUMBER):
            return status.value, n_iter.value, None, None, None
        values = _decode(text.decode())
        n = self.n
        return (status.value, n_iter.value, values[:n], values[n:2*n],
                values[2*n])

    def evaluate(self, inputs, x):
        """(coverages, dtheta/dt, Jacobian by row) at the numbers x."""
        pointer = self.lib.cm_fj(self.pointer, _encode(inputs), _encode(x))
        try:
            values = _decode(ctypes.string_at(pointer).decode())
        finally:
            self.lib.cm_free_text(pointer)
        n = self.n
        return values[:n], values[n:2*n], values[2*n:]


def _sites(solver):
    """Sites, the site index of each species and free site, site totals."""
    sites = [s for s in solver.site_names if s != 'g']
    species = list(solver.adsorbate_names) + sites
    definitions = solver.species_definitions
    return (sites, [sites.index(definitions[s]['site']) for s in species],
            [definitions[s].get('total', 1) for s in sites])


def _kind(steady_state_fn):
    return {'ideal_steady_state_function': 'ideal',
            'interacting_steady_state_function': 'interacting',
            }.get(getattr(steady_state_fn, '__name__', None))


def _input_values(solver, kind):
    """Values of the inputs of record(), without the coverages."""
    if kind == 'ideal':
        return (list(solver._kf) + list(solver._kr)
                + solver._template_pressures())
    params, p, gas_energies, site_energies, T = solver._template_inputs()
    return params + p + gas_energies + site_energies + [T]


def get_model(solver, kind, n_params):
    """The CModel for the current settings of solver, or None if the model
    cannot be recorded or the C library is not available."""
    lib = library()
    if lib is None:
        return None
    models = solver.__dict__.setdefault('_c_models', {})
    key = (kind, n_params, mp.mp.prec, solver.numbers_type,
           solver.max_damping_iterations, repr(_sites(solver)),
           solver.interaction_response_function,
           tuple(_function_sources(solver, kind)))
    if key not in models:
        try:
            models[key] = CModel(solver, kind, n_params, lib)
        except (NotImplementedError, TypeError, AttributeError) as error:
            warnings.warn('This model cannot use the C backend ({}: {}); '
                          'using the Python solver instead.'.format(
                              type(error).__name__, error))
            models[key] = None
    return models[key]


def solve_numbers(solver, rxn_parameters, steady_state_fn, c0):
    """get_steady_state_numbers() in C: same results, attributes, log entries
    and errors. Returns None if the Python solver has to be used."""
    kind = _kind(steady_state_fn)
    if (kind is None or solver.DEBUG or solver.fix_x_star
            or solver.numerical_representation != 'mpmath'):
        return None
    solver._rxn_parameters = rxn_parameters
    solver.steady_state_function = steady_state_fn
    model = get_model(solver, kind, len(rxn_parameters))
    if model is None:
        return None
    try:
        status, n_iter, theta, x, resid = model.solve(
            _input_values(solver, kind), c0, solver.tolerance,
            solver.max_rootfinding_iterations)
    except OverflowError:  # an input is infinite or not a number
        return None
    if status in (SINGULAR, NOT_A_NUMBER):
        # the Python solver takes the step from the pseudo-inverse (SVD)
        return None
    if status == GUESS_CONVERGED:
        solver._coverage, solver._numbers = theta, c0
        return theta
    if status == CONVERGED:
        solver.log('rootfinding_success', n_iter=n_iter, priority=1)
        solver._error = resid
        solver._coverage, solver._numbers = list(theta), x
        return theta
    if status == MAXITER:
        solver.log('rootfinding_maxiter', n_iter=n_iter, resid=float(resid))
        raise ValueError('Out of iterations (resid=' + str(float(resid)) + ')')
    solver.log('rootfinding_cancel', n_iter=n_iter, resid=float(resid))
    raise ValueError('Solver cancellation. (resid=' + str(float(resid)) + ')')
