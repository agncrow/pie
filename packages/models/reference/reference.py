#!/usr/bin/env python3
"""What models' compare.co is held to: scikit-learn's gradient boosting on
data drawn from a seed, written to expected/ beside this script.

    ~/.venvs/pysr/bin/python packages/models/reference/reference.py

Needs: Python with scikit-learn (1.9.1 wrote the files checked in). Six
fits, each on 150 rows drawn from a normal and rounded to two decimals:

  reg_1    a number of five features, 30 trees of depth 3
  reg_2    the same rows, 25 trees of depth 4, five samples a leaf
  bin_1    two classes of the same features, 30 trees of depth 3
  bin_2    the same rows, 25 trees of depth 2, three samples a leaf
  multi_1  three classes of four features, 20 trees of depth 3
  multi_2  the same rows, 15 trees of depth 2, four samples a leaf

A fit's own file holds a row a sample: the features, the target `y` and
scikit-learn's answer on those rows, `sk` the prediction or the second
class's probability, `sk0` to `sk2` the three classes'. Its _extra file
holds one row: the settings, the training loss after each stage (the mean
squared error, or the mean log loss) and each feature's importance.
Floats are written as Python prints them, the shortest text that reads
back to the same double.
With a seed and a folder as its arguments the script writes there the fits
of data drawn from that seed, as README's table was measured over.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import log_loss, mean_squared_error

HERE = Path(__file__).resolve().parent
ROWS = 150


def drawn(seed):
    """each kind's features and targets"""
    r = np.random.default_rng(seed)
    x = np.round(r.normal(0.0, 1.0, (ROWS, 5)), 2)
    noise = r.normal(0.0, 0.3, ROWS)
    number = np.round(np.sin(2.0 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.5 * x[:, 3] + noise, 4)
    two = (x[:, 0] + x[:, 1] * x[:, 2] + noise > 0.0).astype(int)
    z = np.round(r.normal(0.0, 1.0, (ROWS, 4)), 2)
    level = z[:, 0] + z[:, 1] * z[:, 2] + r.normal(0.0, 0.3, ROWS)
    three = np.digitize(level, [-0.6, 0.6])
    return {'reg': (x, number), 'bin': (x, two), 'multi': (z, three)}


def text(v):
    return repr(float(v)) if isinstance(v, float) else str(int(v))


def write(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows([[text(v) for v in row] for row in rows])


def fitted(folder, name, x, y, trees, depth, min_leaf, rate):
    kind = GradientBoostingRegressor if name.startswith('reg') else GradientBoostingClassifier
    m = kind(n_estimators=trees, max_depth=depth, min_samples_leaf=min_leaf, learning_rate=rate, random_state=0)
    m.fit(x, y)
    if name.startswith('reg'):
        said, names = m.predict(x)[:, None], ['sk']
        losses = [mean_squared_error(y, p) for p in m.staged_predict(x)]
    else:
        p = m.predict_proba(x)
        said, names = (p, ['sk0', 'sk1', 'sk2']) if name.startswith('multi') else (p[:, 1:], ['sk'])
        losses = [log_loss(y, p) for p in m.staged_predict_proba(x)]
    feats = ['x%d' % j for j in range(x.shape[1])]
    rows = [[*map(float, x[i]), y[i].item(), *map(float, said[i])] for i in range(ROWS)]
    write(folder / (name + '.csv'), feats + ['y'] + names, rows)
    header = ['trees', 'depth', 'rate', 'min_leaf']
    header += ['loss_%d' % t for t in range(trees)] + ['imp_%d' % j for j in range(len(feats))]
    write(folder / (name + '_extra.csv'), header, [[trees, depth, rate, min_leaf, *map(float, losses), *map(float, m.feature_importances_)]])


def main(seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    data = drawn(seed)
    for name, trees, depth, min_leaf, rate in [
        ('reg_1', 30, 3, 1, 0.1), ('reg_2', 25, 4, 5, 0.2),
        ('bin_1', 30, 3, 1, 0.1), ('bin_2', 25, 2, 3, 0.2),
        ('multi_1', 20, 3, 1, 0.1), ('multi_2', 15, 2, 4, 0.2),
    ]:
        fitted(folder, name, *data[name.split('_')[0]], trees, depth, min_leaf, rate)


if len(sys.argv) > 1:
    main(int(sys.argv[1]), Path(sys.argv[2]))
else:
    main(20261226, HERE / 'expected')
