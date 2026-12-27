"""Optional C backend of the numbers solver (``solver_backend = 'c'``).

The rate equations are not written again in C. The Python functions that
CatMAP generates for a model (the steady-state function and its Jacobian)
are run once with symbolic numbers that record each operation. Operations
that occur twice are kept once and terms that are zero are dropped. The
recorded list is then replayed by a small C library, numbers_solver.c, which
also does the Newton iterations. It uses MPFR, which rounds like mpmath, so
the results are the same to the last digit.

The same is done for the functions that are called outside the Newton
iterations (rate constants, elementary rates and the steady-state function),
see call().

Some inputs of those are Python floats, and what Python computes from floats
alone is rounded to 53 bits. The recording keeps track of that ("kind").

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
     'le', 'lt', 'eq', 'mpf'])}

FLOAT_BITS = 53

# return codes of cm_solve
CONVERGED, GUESS_CONVERGED, CANCELLED, MAXITER, SINGULAR, NOT_A_NUMBER = range(6)


# --- Recording the operations of the generated functions ----------------------

class Tape:
    """The recorded operations. A node is a tuple (operation, *arguments)
    where the arguments are numbers of earlier nodes.

    kinds has the type each node has in Python: 'm' for mpf, 'f' for a
    float, 'x' if that is only known when the operations are replayed (a
    choice between an mpf and a float)."""

    def __init__(self):
        self.nodes = []
        self.kinds = []
        self._index = {}
        self.decisions = None

    def node(self, *key):
        if key not in self._index:
            self._index[key] = len(self.nodes)
            self.nodes.append(key)
            self.kinds.append(self._kind(key))
        return Sym(self, self._index[key])

    def _kind(self, key):
        op = key[0]
        if op == 'const':
            return key[2]
        if op == 'input':
            return key[3] if len(key) > 3 else 'm'
        if op in ('exp', 'sqrt', 'mpf', 'unsupported'):
            return 'm'
        if op == 'select':
            a, b = self.kinds[key[4]], self.kinds[key[5]]
            return a if a == b else 'x'
        kinds = [self.kinds[i] for i in _arguments(key)]
        return 'm' if 'm' in kinds else kinds[0]

    def kind(self, value):
        if isinstance(value, Sym):
            return self.kinds[value.i]
        return 'm' if isinstance(value, mp.mpf) else 'f'

    def ref(self, value):
        """Node number of a symbolic or a plain number."""
        if isinstance(value, Sym):
            return value.i
        return self.node('const', mp.mpf(value)._mpf_, self.kind(value)).i

    def commutative(self, op, a, b):
        return self.node(op, *sorted((self.ref(a), self.ref(b))))

    def same_value(self, x, other):
        """x, as an mpf if other is one (for x + 0 and x*1)."""
        if self.kind(other) == 'm' and self.kind(x) != 'm':
            return self.node('mpf', self.ref(x))
        return x

    def apply(self, fn, a, b):
        """fn(a, b), where the rounding depends on the kinds. If the kind of
        one is not known yet, choose between the results instead."""
        kinds = self.kind(a), self.kind(b)
        if 'm' in kinds or 'x' not in kinds:
            return fn(a, b)
        return self.branch(lambda values: self.apply(fn, *values), [a, b])

    def branch(self, fn, values):
        """fn(values) for both outcomes of the first choice in values."""
        choice = next(self.nodes[v.i][1:4] for v in values
                      if self.kind(v) == 'x')

        def decided(value, outcome):
            while self.kind(value) == 'x' and (
                    self.nodes[value.i][1:4] == choice):
                value = self.plain(self.nodes[value.i][4 if outcome else 5])
            return value
        op, a, b = choice
        return self.select(
            Condition(self, op, Sym(self, a), Sym(self, b)),
            fn([decided(v, True) for v in values]),
            fn([decided(v, False) for v in values]))

    def plain(self, i):
        """Node i as a number of the right type if it is a constant."""
        node = self.nodes[i]
        if node[0] != 'const':
            return Sym(self, i)
        value = mp.mp.make_mpf(node[1])
        return value if node[2] == 'm' else float(value)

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

    def sum(self, values, start=0):
        values = list(values)
        kinds = [self.kind(v) for v in values]
        leading = kinds[:kinds.index('m')] if 'm' in kinds else kinds
        if 'x' in leading:
            return self.branch(lambda values: self.sum(values, start), values)
        floats = [v for v in values[:len(leading)] if not _is(v, 0)]
        if len(floats) > 2 and any(isinstance(v, Sym) for v in floats):
            # Python 3.12 and later correct the rounding errors of such sums
            return self.node('unsupported', 'sum of floats')
        return sum(values, start)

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
        return self.tape.apply(_neg, self, 0)

    def __add__(self, other):
        return self.tape.apply(_add, self, other)
    __radd__ = __add__

    def __sub__(self, other):
        return self.tape.apply(_sub, self, other)

    def __rsub__(self, other):
        return self.tape.apply(_sub, other, self)

    def __mul__(self, other):
        return self.tape.apply(_mul, self, other)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self.tape.apply(_div, self, other)

    def __rtruediv__(self, other):
        return self.tape.apply(_div, other, self)

    def __pow__(self, n):
        if not isinstance(n, int) or abs(n) >= 2**31:
            raise NotImplementedError('power {!r}'.format(n))
        return self.tape.apply(lambda a, _: _pow(a, n), self, 0)

    def __le__(self, other): return Condition(self.tape, 'le', self, other)
    def __lt__(self, other): return Condition(self.tape, 'lt', self, other)
    def __ge__(self, other): return Condition(self.tape, 'le', other, self)
    def __gt__(self, other): return Condition(self.tape, 'lt', other, self)
    def __eq__(self, other): return Condition(self.tape, 'eq', self, other)


# The kinds of a and b are known, except that one may be 'x' if the other is an
# mpf. Both can be plain numbers after a choice between constants.

def _add(a, b):
    if not isinstance(a, Sym) and not isinstance(b, Sym):
        return a + b
    if not isinstance(a, Sym):
        a, b = b, a
    if _is(b, 0):
        return a.tape.same_value(a, b)
    return a.tape.commutative('add', a, b)


def _neg(a, _):
    return a.tape.node('neg', a.i) if isinstance(a, Sym) else -a


def _sub(a, b):
    if not isinstance(a, Sym) and not isinstance(b, Sym):
        return a - b
    tape = a.tape if isinstance(a, Sym) else b.tape
    if _is(b, 0):
        return tape.same_value(a, b)
    if _is(a, 0):
        return -tape.same_value(b, a)
    return tape.node('sub', tape.ref(a), tape.ref(b))


def _mul(a, b):
    if not isinstance(a, Sym) and not isinstance(b, Sym):
        return a*b
    if not isinstance(a, Sym):
        a, b = b, a
    tape = a.tape
    if _is(b, 0):
        return mp.mpf(0) if 'm' in (tape.kind(a), tape.kind(b)) else 0
    if _is(b, 1):
        return tape.same_value(a, b)
    if _is(b, -1):
        return -tape.same_value(a, b)
    if isinstance(b, int) and abs(b) < 2**31:
        return tape.node('mulsi', a.i, b)
    return tape.commutative('mul', a, b)


def _pow(a, n):
    if not isinstance(a, Sym):
        return a**n
    tape = a.tape
    if tape.kind(a) == 'f':
        node = tape.nodes[a.i]
        if node[0] == 'const':
            return float(mp.mp.make_mpf(node[1]))**n
        # the C library's pow() is not always rounded correctly
        return tape.node('unsupported', 'power of a float')
    if n == 2:
        return a*a
    return tape.node('powsi', a.i, n)


def _div(a, b):
    if not isinstance(a, Sym) and not isinstance(b, Sym):
        return a/b
    tape = a.tape if isinstance(a, Sym) else b.tape
    if _is(a, 0):
        return mp.mpf(0) if 'm' in (tape.kind(a), tape.kind(b)) else 0
    return tape.node('div', tape.ref(a), tape.ref(b))


class _Matrix(list):
    """What the generated functions need of self._matrix."""
    rows = property(len)


def _symbolic(tape, source):
    """The function defined by source, for symbolic numbers."""
    env = {'max': tape.max, 'sum': tape.sum, 'row_of_max': tape.row_of_max}
    locs = {}
    exec(source, env, locs)
    return next(iter(locs.values()))


def _energy_args(tape, solver):
    """The last arguments of the functions that compute rate constants."""
    response = solver.interaction_response_function

    def F(*args, **kwargs):
        return tape.explore(response, *args, **kwargs)

    return (F, mp.mpf, _Matrix,
            lambda x: tape.node('exp', tape.ref(x)),
            lambda x: tape.node('sqrt', tape.ref(x)))


def _function_sources(solver, kind):
    return [solver._function_strings['{}_mean_field_{}'.format(kind, f)]
            for f in ('steady_state', 'jacobian')]


def _signature(value):
    """What a recording depends on: the kind of a number, and the value of an
    integer, which is treated as part of the function."""
    if isinstance(value, mp.mpf):
        return 'm'
    if isinstance(value, float):  # also numpy.float64
        return 'f'
    if type(value) is int:
        return value
    raise NotImplementedError('input of type ' + type(value).__name__)


def _inputs(tape, signatures):
    """Symbolic numbers for groups of inputs, and the positions (group, index)
    of those that get a value. Integers are used as they are."""
    groups = [[v if isinstance(v, int) else tape.node('input', g, i, v)
               for i, v in enumerate(group)]
              for g, group in enumerate(signatures)]
    positions = [(g, i) for g, group in enumerate(signatures)
                 for i, v in enumerate(group) if not isinstance(v, int)]
    return groups, positions


def record(solver, kind, signatures):
    """Record the steady-state function and the Jacobian of a model on one
    tape, so that the Jacobian reuses the rate constants and rates of the
    steady-state function. kind is 'ideal' or 'interacting', signatures those
    of _input_groups().

    Returns (tape, positions of the inputs, nodes of dtheta/dt, nodes of the
    Jacobian by row with -1 for zero, number of species). The first nodes are
    these inputs and then the coverages."""
    tape = Tape()
    n = len(solver.adsorbate_names) + len(solver.site_names) - 1

    functions = [_symbolic(tape, source)
                 for source in _function_sources(solver, kind)]
    groups, positions = _inputs(tape, signatures)
    theta = [tape.node('input', 'theta', i) for i in range(n)]
    if kind == 'ideal':
        kf, kr, p = groups
        args = (kf, kr, theta, p, mp.mpf, _Matrix)
    else:
        params, p, gas_energies, site_energies, (T,) = groups
        args = (params, theta, p, gas_energies, site_energies, T,
                *_energy_args(tape, solver))
    dtheta_dt = [tape.ref(v) for v in functions[0](*args)]
    jacobian = [-1 if _is(v, 0) else tape.ref(v)
                for row in functions[1](*args) for v in row]
    if len(dtheta_dt) != n or len(jacobian) != n*n:
        raise NotImplementedError('unexpected size of the rate functions')
    return tape, positions, dtheta_dt, jacobian, n


def _arguments(node):
    """The nodes a node is computed from."""
    if node[0] in ('const', 'input', 'unsupported'):
        return ()
    if node[0] == 'select':
        return node[2:]
    if node[0] in ('mulsi', 'powsi'):
        return node[1:2]
    return node[1:]


def _needed_for(nodes, roots):
    """All nodes that the nodes in roots are computed from, and these."""
    seen, todo = set(), [r for r in roots if r >= 0]
    while todo:
        r = todo.pop()
        if r not in seen:
            seen.add(r)
            todo.extend(_arguments(nodes[r]))
    return seen


def assemble(tape, inputs, dtheta_dt, jacobian=()):
    """Turn recorded nodes into instructions, leaving out unused ones.
    inputs are the input nodes whose values will be supplied.
    Registers are numbered inputs first, then constants, then results.

    Returns (constants, instructions of dtheta/dt, further instructions of
    the Jacobian, registers of dtheta/dt, registers of the Jacobian, bits of
    each register)."""
    nodes = tape.nodes

    first = _needed_for(nodes, dtheta_dt)
    used = sorted(first | _needed_for(nodes, jacobian))
    for i in used:
        if nodes[i][0] == 'unsupported':
            raise NotImplementedError(nodes[i][1])
    constants = [i for i in used if nodes[i][0] == 'const']
    results = [i for i in used if nodes[i][0] not in ('const', 'input')]
    parts = [[i for i in results if i in first],
             [i for i in results if i not in first]]
    register = {node: i for i, node in enumerate(inputs)}
    for i in constants + parts[0] + parts[1]:
        register[i] = len(register)

    computed = set(results)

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
            [FLOAT_BITS if tape.kinds[i] == 'f' and i in computed
             else mp.mp.prec for i in register])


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
    lib.cm_new.argtypes = [i, pi, i, i, i, s, i, i, i, pi, pi, pi, s, i, i,
                           pi, i, pi, i]
    lib.cm_solve.restype = s
    lib.cm_solve.argtypes = [p, s, s, s, i, pi, pi]
    lib.cm_fj.restype = p
    lib.cm_fj.argtypes = [p, s, s]
    lib.cm_function_new.restype = p
    lib.cm_function_new.argtypes = [i, pi, i, i, i, s, i, pi, pi, i]
    lib.cm_function_call.restype = s
    lib.cm_function_call.argtypes = [p, s]
    for free in (lib.cm_free, lib.cm_free_text, lib.cm_function_free):
        free.restype = None
        free.argtypes = [p]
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

    def __init__(self, solver, kind, signatures, lib):
        tape, self.positions, dtheta_dt, jacobian, n = record(
            solver, kind, signatures)
        n_inputs = len(self.positions) + n
        constants, f_ops, j_ops, f_reg, j_reg, bits = assemble(
            tape, range(n_inputs), dtheta_dt, jacobian)
        sites, site_index, totals = _sites(solver)
        flat = [_ints([v for ins in ops for v in ins]) for ops in (f_ops, j_ops)]
        self.n = n
        self.lib = lib
        self.pointer = lib.cm_new(
            mp.mp.prec, _ints(bits), len(bits), n_inputs, len(constants),
            _encode([mp.mp.make_mpf(c) for c in constants]), n_inputs - n,
            n, len(sites), _ints(f_reg), _ints(j_reg), _ints(site_index),
            _encode(totals), int(solver.numbers_type == 'exponential'),
            solver.max_damping_iterations,
            flat[0], len(f_ops), flat[1], len(j_ops))
        weakref.finalize(self, lib.cm_free, self.pointer)

    def _encode_inputs(self, groups):
        return _encode([groups[g][i] for g, i in self.positions])

    def solve(self, groups, x0, tolerance, maxiter):
        """Returns (return code, iterations, coverages, numbers, residual)."""
        status, n_iter = ctypes.c_int(), ctypes.c_int(1)
        text = self.lib.cm_solve(
            self.pointer, self._encode_inputs(groups), _encode(x0),
            _encode([tolerance]),
            maxiter, ctypes.byref(status), ctypes.byref(n_iter))
        if status.value in (SINGULAR, NOT_A_NUMBER):
            return status.value, n_iter.value, None, None, None
        values = _decode(text.decode())
        n = self.n
        return (status.value, n_iter.value, values[:n], values[n:2*n],
                values[2*n])

    def evaluate(self, groups, x):
        """(coverages, dtheta/dt, Jacobian by row) at the numbers x."""
        pointer = self.lib.cm_fj(
            self.pointer, self._encode_inputs(groups), _encode(x))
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


def _input_groups(solver, kind):
    """The inputs of the steady-state function, without the coverages."""
    if kind == 'ideal':
        return solver._kf, solver._kr, solver._template_pressures()
    params, p, gas_energies, site_energies, T = solver._template_inputs()
    return params, p, gas_energies, site_energies, [T]


MAX_VARIANTS = 50  # recordings of one function for different signatures


def _warn_not_recorded(what, error):
    warnings.warn('{} cannot use the C backend ({}: {}); using Python '
                  'instead.'.format(what, type(error).__name__, error))


def get_model(solver, kind, groups):
    """The CModel for the current settings of solver, or None if the model
    cannot be recorded or the C library is not available."""
    lib = library()
    if lib is None:
        return None
    models = solver.__dict__.setdefault('_c_models', {})
    try:
        signatures = tuple(tuple(map(_signature, group)) for group in groups)
    except NotImplementedError as error:
        _warn_not_recorded('This model', error)
        return None
    key = (kind, signatures, mp.mp.prec, solver.numbers_type,
           solver.max_damping_iterations, repr(_sites(solver)),
           solver.interaction_response_function,
           tuple(_function_sources(solver, kind)))
    if key not in models:
        if len(models) >= MAX_VARIANTS:
            return None
        models[key] = None  # stays if this fails
        try:
            models[key] = CModel(solver, kind, signatures, lib)
        except (NotImplementedError, TypeError, AttributeError) as error:
            _warn_not_recorded('This model', error)
    return models[key]


def _usable(solver):
    return (not solver.DEBUG and solver.numerical_representation == 'mpmath'
            and mp.mp.prec >= FLOAT_BITS)


def solve_numbers(solver, rxn_parameters, steady_state_fn, c0):
    """get_steady_state_numbers() in C: same results, attributes, log entries
    and errors. Returns None if the Python solver has to be used."""
    kind = _kind(steady_state_fn)
    if kind is None or solver.fix_x_star or not _usable(solver):
        return None
    solver._rxn_parameters = rxn_parameters
    solver.steady_state_function = steady_state_fn
    groups = _input_groups(solver, kind)
    model = get_model(solver, kind, groups)
    if model is None:
        return None
    try:
        status, n_iter, theta, x, resid = model.solve(
            groups, c0, solver.tolerance,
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


# --- Single functions -----------------------------------------------------------

class CFunction:
    """One of the generated functions, loaded in the C library.

    inputs: lists of numbers; only their signatures matter."""

    def __init__(self, solver, name, signatures, lib):
        tape = Tape()
        args, positions = _inputs(tape, signatures)
        function = _symbolic(tape, solver._function_strings[name])
        if name in ('rate_constants', 'interacting_mean_field_steady_state'):
            args[-1] = args[-1][0]  # temperature
            args += _energy_args(tape, solver)
        else:
            args += [mp.mpf, _Matrix]
        results = function(*args)
        if name == 'rate_constants':
            results = results[0] + results[1]
        results = [tape.ref(v) for v in results]
        used = _needed_for(tape.nodes, results)
        inputs = [i for i in range(len(positions)) if i in used]
        self.positions = [positions[i] for i in inputs]
        constants, ops, _, registers, _, bits = assemble(tape, inputs, results)
        self.lib = lib
        self.pointer = lib.cm_function_new(
            mp.mp.prec, _ints(bits), len(bits), len(inputs), len(constants),
            _encode([mp.mp.make_mpf(c) for c in constants]), len(results),
            _ints(registers), _ints([v for ins in ops for v in ins]), len(ops))
        weakref.finalize(self, lib.cm_function_free, self.pointer)

    def __call__(self, *inputs):
        """The results as mpf numbers, or None if one is not finite."""
        text = self.lib.cm_function_call(
            self.pointer, _encode([inputs[g][i] for g, i in self.positions]))
        return None if text is None else _decode(text.decode())


def call(solver, name, *inputs):
    """Result of the generated function name as a list of mpf numbers, equal to
    that of the Python function. Returns None if Python has to be used.

    inputs are the arguments up to the temperature (as a list) or the
    pressures. rate_constants returns the forward and reverse constants."""
    if (solver.solver_backend != 'c' or not solver.use_numbers_solver
            or not _usable(solver)):
        return None
    lib = library()
    if lib is None:
        return None
    cache = solver.__dict__.setdefault('_c_functions', {})
    variants = cache.setdefault(
        (name, mp.mp.prec, solver.interaction_response_function,
         solver._function_strings[name]), {})
    try:
        signatures = tuple(tuple(map(_signature, group)) for group in inputs)
        if signatures not in variants:
            if len(variants) >= MAX_VARIANTS:
                return None
            variants[signatures] = None  # stays if this fails
            variants[signatures] = CFunction(solver, name, signatures, lib)
    except (NotImplementedError, TypeError, AttributeError) as error:
        _warn_not_recorded(name, error)
        return None
    function = variants[signatures]
    if function is None:
        return None
    try:
        return function(*inputs)
    except OverflowError:  # an input is infinite or not a number
        return None
