#!/usr/bin/env python3
"""What symbolic's compare.co is held to: PySR on four known formulas, at
the budget compare.co gives Crow's search.

    ~/.venvs/pysr/bin/python packages/symbolic/reference/reference.py

Needs: Python with numpy and pysr (2.6.2 wrote the files checked in, over
SymbolicRegression.jl 2.6.0; it brings its own Julia). data/ gets sixty
samples of each formula, drawn once from a fixed seed: 2.5 x0^2 - sin(x1)
on [-3, 3], and Nguyen's 1, 5 and 7 on their ranges, [-1, 1], [-1, 1] and
[0, 2]. expected/pysr.csv gets a row a run, eight seeds a formula: the
lowest loss on the front, its complexity and equation, and the seconds of
processor time the fit took, garbage collection and all (the program's
first run compiles, and is made twice).
With `data` as its argument the script writes the data alone.
"""
import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = 8


def formulas():
    r = np.random.default_rng(20261226)
    a, b = r.uniform(-3, 3, 60), r.uniform(-3, 3, 60)
    yield "quad_sin", [a, b], 2.5 * a**2 - np.sin(b)
    x = r.uniform(-1, 1, 60)
    yield "nguyen1", [x], x**3 + x**2 + x
    x = r.uniform(-1, 1, 60)
    yield "nguyen5", [x], np.sin(x**2) * np.cos(x) - 1
    x = r.uniform(0, 2, 60)
    yield "nguyen7", [x], np.log(x + 1) + np.log(x**2 + 1)


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def data():
    for name, xs, y in formulas():
        rows = [[repr(float(v)) for v in row] for row in zip(*xs, y)]
        write(HERE / "data" / f"{name}.csv", [f"x{i}" for i in range(len(xs))] + ["y"], rows)


def fitted(xs, y, seed, folder):
    from pysr import PySRRegressor

    model = PySRRegressor(
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos", "exp", "log", "square"],
        niterations=40,
        populations=8,
        population_size=33,
        ncycles_per_iteration=100,
        maxsize=14,
        precision=64,
        parallelism="serial",
        deterministic=True,
        random_state=seed,
        progress=False,
        verbosity=0,
        output_directory=folder,
    )
    start = time.process_time()
    model.fit(np.stack(xs, axis=1), y)
    took = time.process_time() - start
    last = model.equations_.iloc[-1]
    return [repr(float(last["loss"])), int(last["complexity"]), last["equation"], round(took, 2)]


def pysr():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for name, xs, y in formulas():
            for seed in range(SEEDS):
                if not rows:
                    fitted(xs, y, seed, folder)
                rows.append([name, seed] + fitted(xs, y, seed, folder))
    write(HERE / "expected" / "pysr.csv", ["formula", "seed", "loss", "complexity", "equation", "seconds"], rows)


if __name__ == "__main__":
    data()
    if sys.argv[1:] != ["data"]:
        pysr()
