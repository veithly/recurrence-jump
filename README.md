# recurrence-jump

Jump to a term of a linear recurrence without computing its entire history.
One dependency-free module for Python 3.9+. Copy `recurrence_jump.py` next to
your program. All arithmetic is exact, either over the integers or modulo an
integer at least 2. Composite moduli are fine.

For a rule `(c0, c1, ..., c[d-1])`, the **oldest** term comes first:
`a[n+d] = c0*a[n] + ... + c[d-1]*a[n+d-1]`. Supply the initial values
`a[0], ..., a[d-1]` in that order.

```python
>>> from recurrence_jump import Recurrence
>>> fib = Recurrence([1, 1])
>>> fib.at([0, 1], 100)
354224848179261915075
>>> fib.window([0, 1], -4, 10)
(-3, 2, -1, 1, 0, 1, 1, 2, 3, 5)
>>> fib.weights(6)  # a[6] = 5*a[0] + 8*a[1]
(5, 8)
>>> clock = Recurrence([3, 0, -7, 12], modulus=1024)
>>> seed = (7, 0, 55, 6)
>>> distance = 10**180 + 973
>>> shifted = clock.window(seed, distance, 4)
>>> clock.window(shifted, -distance, 4) == seed
True

```

## Why it works

Reduce powers of X by the relation
`X^d = c0 + c1 X + ... + c[d-1] X^(d-1)`. The remainder of `X^n` is
the vector of weights that expresses term n in terms of the initial vector.
For negative indices, X must be invertible. The rule requires `c0 = ±1`
over the integers, or `gcd(c0, modulus) = 1` in modular mode. It rejects
backward queries on other rules, even if one particular seed admits a
backward extension. Forward queries still work.

Binary powering takes O(d² log(2 + |n|)) arithmetic operations with O(d)
working storage. Each further entry of a window costs O(d) operations.
These bounds count integer operations, not bits. For large indices use a
modulus if the full integers would grow too large to store.

## Verify

Run `python -B -m unittest -q` and `python -B -m doctest README.md`.
The tests compare 2,500 seeded cases to direct forward and backward
iteration, check basis weights, and reverse a 181-digit jump.

MIT licensed.
