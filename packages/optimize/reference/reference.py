#!/usr/bin/env python3
"""What optimize's compare.co is held to: scipy.optimize's answer for each
case and method — the point, its value, the iterations, the calls and
whether it converged (1) or not (0) — written to expected/reference.csv
beside this script, a row each.

    ~/.venvs/pysr/bin/python packages/optimize/reference/reference.py

Needs: Python with scipy (1.18.1 wrote the file checked in) and numpy.
scipy is given its derivatives written out, where compare.co takes them
from `grad`. A bracket's row holds its three points in x0, x1 and x2, the
calls in x3 and the middle point's value in fun. Floats are written as
Python prints them, the shortest text that reads back to the same double.
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import optimize as so

HERE = Path(__file__).resolve().parent


# the functions of one number, and the slopes of those solved for a root
def f1(x):
    return (x - 1.3) ** 2 + 0.7 * math.sin(3.0 * x)


def f2(x):
    return x**3 - 2.0 * x - 5.0


def f3(x):
    return math.cos(x) - x


def f4(x):
    return math.exp(x) - 3.0 * x


def d2(x):
    return 3.0 * x**2 - 2.0


def d3(x):
    return -math.sin(x) - 1.0


def d4(x):
    return math.exp(x) - 3.0


# the functions of a vector and their gradients (Rosenbrock's are scipy's)
def sphere(x):
    return np.sum(x**2)


def sphere_der(x):
    return 2.0 * x


def beale(x):
    a, b = x
    return (1.5 - a + a * b) ** 2 + (2.25 - a + a * b**2) ** 2 + (2.625 - a + a * b**3) ** 2


def beale_der(x):
    a, b = x
    r1, r2, r3 = 1.5 - a + a * b, 2.25 - a + a * b**2, 2.625 - a + a * b**3
    return np.array(
        [
            2.0 * r1 * (b - 1.0) + 2.0 * r2 * (b**2 - 1.0) + 2.0 * r3 * (b**3 - 1.0),
            2.0 * r1 * a + 2.0 * r2 * 2.0 * a * b + 2.0 * r3 * 3.0 * a * b**2,
        ]
    )


def booth(x):
    a, b = x
    return (a + 2.0 * b - 7.0) ** 2 + (2.0 * a + b - 5.0) ** 2


def booth_der(x):
    a, b = x
    r1, r2 = a + 2.0 * b - 7.0, 2.0 * a + b - 5.0
    return np.array([2.0 * r1 + 4.0 * r2, 4.0 * r1 + 2.0 * r2])


def himmelblau(x):
    a, b = x
    return (a**2 + b - 11.0) ** 2 + (a + b**2 - 7.0) ** 2


def himmelblau_der(x):
    a, b = x
    r1, r2 = a**2 + b - 11.0, a + b**2 - 7.0
    return np.array([4.0 * r1 * a + 2.0 * r2, 2.0 * r1 + 4.0 * r2 * b])


rows = []


def row(case, method, nit, nfev, success, fun, xs):
    xs = [float(x) for x in xs] + [0.0] * (4 - len(xs))
    rows.append([case, method, int(nit), int(nfev), int(success), repr(float(fun))] + [repr(x) for x in xs])


for case, f, a, b in [("f1", f1, 0.0, 1.0), ("f4", f4, 0.0, 2.0), ("f1b", f1, 2.0, 3.0)]:
    xa, xb, xc, fa, fb, fc, calls = so.bracket(f, a, b)
    row(case, "bracket", 0, calls, True, fb, [xa, xb, xc, calls])
    for method in ("brent", "golden"):
        r = so.minimize_scalar(f, (a, b), method=method)
        row(case, method, r.nit, r.nfev, r.success, r.fun, [r.x])

for case, f, lo, hi in [("f1", f1, -1.0, 3.0), ("f4", f4, -2.0, 4.0)]:
    r = so.minimize_scalar(f, bounds=(lo, hi), method="bounded")
    row(case, "bounded", r.nit, r.nfev, r.success, r.fun, [r.x])

for case, f, df, a, b, x0 in [
    ("f2", f2, d2, 2.0, 3.0, 2.5),
    ("f3", f3, d3, 0.0, 1.0, 1.0),
    ("f4", f4, d4, 1.0, 2.0, 1.8),
    ("f4a", f4, d4, 0.0, 1.0, 0.3),
]:
    for method, (x, r) in [
        ("bisect", so.bisect(f, a, b, full_output=True)),
        ("brentq", so.brentq(f, a, b, full_output=True)),
        ("newton", so.newton(f, x0, fprime=df, full_output=True)),
        ("secant", so.newton(f, x0, full_output=True)),
    ]:
        row(case, method, r.iterations, r.function_calls, r.converged, f(x), [x])

for case, f, df, x0 in [
    ("rosen2", so.rosen, so.rosen_der, [-1.2, 1.0]),
    ("rosen4", so.rosen, so.rosen_der, [-1.2, 1.0, -1.2, 1.0]),
    ("sphere3", sphere, sphere_der, [3.0, -4.0, 5.0]),
    ("beale", beale, beale_der, [1.0, 1.0]),
    ("booth", booth, booth_der, [0.0, 0.0]),
    ("himmelblau", himmelblau, himmelblau_der, [0.0, 0.0]),
]:
    r = so.minimize(f, x0, method="Nelder-Mead")
    row(case, "nelder_mead", r.nit, r.nfev, r.success, r.fun, r.x)
    r = so.minimize(f, x0, jac=df, method="BFGS")
    row(case, "bfgs", r.nit, r.nfev, r.success, r.fun, r.x)

(HERE / "expected").mkdir(exist_ok=True)
with open(HERE / "expected" / "reference.csv", "w", newline="") as out:
    csv.writer(out, lineterminator="\n").writerows(
        [["case", "method", "nit", "nfev", "success", "fun", "x0", "x1", "x2", "x3"]] + rows
    )
