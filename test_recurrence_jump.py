import math
import random
import unittest

from recurrence_jump import Recurrence


def reference(c, seed, m, start, count):
    """Compute sequentially by the defining equations, without polynomials."""
    def reduce(x):
        return x if m is None else x % m

    d = len(c)
    a = {i: reduce(x) for i, x in enumerate(seed)}
    for i in range(d, start + count):
        a[i] = reduce(sum(c[k]*a[i-d+k] for k in range(d)))
    if start < 0:
        inv = c[0] if m is None else pow(c[0], -1, m)
        for i in range(-1, start-1, -1):
            a[i] = reduce(inv * (a[i+d] - sum(c[k]*a[i+k] for k in range(1, d))))
    return tuple(a[i] for i in range(start, start + count))


class TestJump(unittest.TestCase):
    def test_signed_windows(self):
        rng = random.Random(42197)
        for _ in range(2500):
            d = rng.randrange(1, 10)
            m = rng.choice([None, 2, 9, 16, 35, 97, 2**31-1, 10**30+1])
            c = [rng.randint(-8, 8) for _ in range(d)]
            seed = [rng.randint(-200, 200) for _ in range(d)]
            start = rng.randint(-90, 100)
            if start < 0:
                c[0] = rng.choice([-1, 1]) if m is None else rng.choice(
                    [i for i in range(-12, 13) if math.gcd(i, m) == 1])
            rule = Recurrence(c, m)
            count = rng.randrange(1, 25)
            expected = reference(c, seed, m, start, count)
            self.assertEqual(rule.window(seed, start, count), expected)
            self.assertEqual(rule.at(seed, start), expected[0])
            self.assertEqual(rule.at(seed, start+count-1), expected[-1])

    def test_basis_weights(self):
        c = (5, -4, 7, 9, -3)
        r = Recurrence(c, 27)
        for n in (-117, -3, 0, 1, 4, 5, 9, 43):
            for i, weight in enumerate(r.weights(n)):
                basis = [int(j == i) for j in range(len(c))]
                self.assertEqual(weight, reference(c, basis, 27, n, 1)[0])

    def test_far_round_trip(self):
        r = Recurrence((3, 0, -7, 12), 1024)
        n = 10**180+973
        a = (7, 0, 55, 6)
        shifted = r.window(a, n, 4)
        self.assertEqual(r.window(shifted, -n, 4), a)
        self.assertEqual(r.window(r.window(a, -n, 4), n, 4), a)

    def test_exact(self):
        f = Recurrence((1, 1))
        self.assertEqual(f.at((0, 1), 100), 354224848179261915075)
        self.assertEqual(f.at((0, 1), -100), -354224848179261915075)
        self.assertEqual(Recurrence((-1,)).at((12,), -9), -12)
        self.assertEqual(Recurrence((0,)).window((9,), 0, 4), (9, 0, 0, 0))
        self.assertEqual(Recurrence((1,)).window((9,), 13, 0), ())

    def test_nonunits(self):
        for rule in (Recurrence((0, 4)), Recurrence((-2, 1)), Recurrence((6, 7), 12)):
            self.assertEqual(rule.at((2, 3), 1), 3)
            with self.assertRaises(ValueError):
                rule.weights(-1)
        self.assertEqual(Recurrence((2,), 15).at((1,), -3), 2)

    def test_validation(self):
        for bad in ([], ()):
            with self.assertRaises(ValueError):
                Recurrence(bad)
        for m in (0, 1, -6):
            with self.assertRaises(ValueError):
                Recurrence([1], m)
        for x in (True, 1.0, "3"):
            with self.assertRaises(TypeError):
                Recurrence([x])
            with self.assertRaises(TypeError):
                Recurrence([1]).weights(x)
        rule = Recurrence([1, 2])
        with self.assertRaises(ValueError):
            rule.window([1, 2], 0, -1)
        with self.assertRaises(ValueError):
            rule.at([1], 0)
        self.assertEqual(rule.at(iter([7, -1]), 2), 5)


if __name__ == "__main__":
    unittest.main()
