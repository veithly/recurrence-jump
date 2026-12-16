"""Random access to constant-coefficient linear recurrences over Z or Z/mZ.

For coefficients (c0, ..., c[d-1]), the convention is
    a[n+d] = c0*a[n] + ... + c[d-1]*a[n+d-1].
There is no implicit reversal of either the coefficients or the initial data.
"""

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


def _integer(x: int) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError("expected an integer")
    return int(x)


@dataclass(frozen=True, init=False)
class Recurrence:
    """Immutable recurrence rule; reuse one instance across initial vectors."""

    coefficients: Tuple[int, ...]
    modulus: Optional[int]

    def __init__(self, coefficients: Iterable[int], modulus: Optional[int] = None):
        if modulus is not None:
            modulus = _integer(modulus)
            if modulus < 2:
                raise ValueError("modulus must be at least two")
        object.__setattr__(self, "modulus", modulus)
        c = tuple(self._reduce(_integer(a)) for a in coefficients)
        if not c:
            raise ValueError("expected at least one coefficient")
        object.__setattr__(self, "coefficients", c)

    def _reduce(self, x):
        return x if self.modulus is None else x % self.modulus

    def _seed(self, initial):
        seed = tuple(self._reduce(_integer(a)) for a in initial)
        if len(seed) != len(self.coefficients):
            raise ValueError("expected one initial value per coefficient")
        return seed

    def _advance(self, w):
        # Multiply the coefficient row by X and fold its last term down.
        return tuple(self._reduce(v + w[-1] * c)
                     for v, c in zip((0,) + w[:-1], self.coefficients))

    def _inverse(self):
        # X^{-1} = (X^{d-1} - c1 - c2 X - ... - c[d-1] X^{d-2})/c0.
        first = self.coefficients[0]
        if self.modulus is None:
            if abs(first) != 1:
                raise ValueError("backward access over the integers requires c0 = ±1")
            unit = first
        else:
            try:
                unit = pow(first, -1, self.modulus)
            except ValueError:
                raise ValueError("backward access needs c0 coprime to modulus") from None
        return tuple(self._reduce(-unit * c) for c in self.coefficients[1:]) + (unit,)

    def _product(self, a, b):
        d = len(a)
        tmp = [0] * (2*d - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    tmp[i+j] += x*y
        for k in range(2*d - 2, d - 1, -1):
            top = self._reduce(tmp[k])
            if top:
                for j, c in enumerate(self.coefficients):
                    tmp[k-d+j] += top * c
        return tuple(self._reduce(x) for x in tmp[:d])

    def weights(self, index: int) -> Tuple[int, ...]:
        """Return the linear combination of initial values at the given index."""
        index = _integer(index)
        w = (1,) + (0,) * (len(self.coefficients)-1)
        if not index:
            return w
        base = self._inverse() if index < 0 else self._advance(w)
        n = abs(index)
        while n:
            if n & 1:
                w = self._product(w, base)
            n >>= 1
            if n:
                base = self._product(base, base)
        return w

    def _dot(self, w, seed):
        return self._reduce(sum(a*b for a, b in zip(w, seed)))

    def at(self, initial: Iterable[int], index: int) -> int:
        """Return a[index], starting with a[0], ..., a[d-1]."""
        return self._dot(self.weights(index), self._seed(initial))

    def window(self, initial: Iterable[int], start: int, count: int) -> Tuple[int, ...]:
        """Return count consecutive values starting at start. A count of zero is empty."""
        start = _integer(start)
        count = _integer(count)
        if count < 0:
            raise ValueError("count must be nonnegative")
        seed = self._seed(initial)
        if count == 0:
            return ()
        w = self.weights(start)
        out = []
        for _ in range(count):
            out.append(self._dot(w, seed))
            w = self._advance(w)
        return tuple(out)
