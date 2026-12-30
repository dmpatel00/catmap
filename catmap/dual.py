"""Numbers for automatic differentiation in 64-bit floats."""
import math

import numpy as np


class Dual:
    """A number `v` with its derivatives `d` (array) to some inputs.

    float() of it is an error on purpose: that would silently drop the
    derivatives."""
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

    def __repr__(self):
        return 'Dual({!r}, {!r})'.format(self.v, self.d)

    def __eq__(self, other):
        # Numbers with other derivatives are not the same, for example when a
        # cache compares the temperature.
        if isinstance(other, Dual):
            return bool(self.v == other.v and np.all(self.d == other.d))
        return bool(self.v == other and not np.any(self.d))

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
