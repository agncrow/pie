"""nn.functional at its edges, held to PyTorch (torch 2.8, float64): what
reference.py's, spatial_reference.py's and attention_reference.py's cases
leave out. The script writes:

  data/fn_inputs.csv        every input: its name, its sizes and its
                            numbers (rounded to four decimals, so the same
                            double in both), joined by spaces
  expected/fn_dropout.csv   layers trained with dropout: each case's name,
                            its inputs (two, `none` past them), its seed
                            and its row: the numbers of its value, then
                            the gradient of sum(value * c) with respect to
                            its parameters and to each input — c whole
                            eighths, as reference.py's. The parameters and
                            the dropouts are drawn from the generator the
                            seed starts, as PyTorch draws them

held_dropout.co computes the layers' rows with pie and compares.

Run from pie's root: ~/.venvs/gpt/bin/python -I packages/nn/reference/functional_reference.py
"""
import csv
import os

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261226)
inputs = {}


def given(name, *dims):
    inputs[name] = torch.tensor(np.round(rng.normal(0.0, 1.0, dims), 4))


def weights(n):
    return torch.tensor([float((k * 7) % 11 - 5) / 4.0 + 0.125 for k in range(n)])


def joined(xs):
    return ' '.join(repr(float(v)) for v in xs)


def written(path, header, rows):
    with open(os.path.join(HERE, path), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(header)
        for r in rows:
            out.writerow(r)


def row_of(value, wrt):
    """the value's numbers, then the gradient with respect to each of wrt"""
    value = value.reshape(-1)
    row = value.tolist()
    gs = torch.autograd.grad((value * weights(value.numel())).sum(), wrt, allow_unused=True)
    for g, w in zip(gs, wrt):
        row += (torch.zeros(w.numel()) if g is None else g.reshape(-1)).tolist()
    return joined(row)


given('src', 2, 5, 8)
given('tgt', 2, 4, 8)

# layers trained with dropout, each made and run from its seed
layers = [
    ('encoder_layer', lambda: nn.TransformerEncoderLayer(8, 2, dim_feedforward=12, dropout=0.2, batch_first=True), lambda m, x: m(x), ['src'], 31),
    ('decoder_layer', lambda: nn.TransformerDecoderLayer(8, 2, dim_feedforward=12, dropout=0.3, batch_first=True), lambda m, x, y: m(x, y), ['tgt', 'src'], 32),
    ('transformer', lambda: nn.Transformer(8, 2, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=12, dropout=0.1, batch_first=True), lambda m, x, y: m(x, y), ['src', 'tgt'], 33),
]
rows = []
for name, make, run, names, seed in layers:
    torch.manual_seed(seed)
    module = make()
    leaves = [inputs[n].clone().requires_grad_(True) for n in names]
    rows.append([name, ' '.join(names + ['none'] * (2 - len(names))), seed, row_of(run(module, *leaves), list(module.parameters()) + leaves)])
written('expected/fn_dropout.csv', ['case', 'inputs', 'seed', 'row'], rows)

written('data/fn_inputs.csv', ['name', 'dims', 'values'], [[name, str(list(t.shape)), joined(t.reshape(-1).tolist())] for name, t in inputs.items()])
print('torch %s: %d layers, %d inputs' % (torch.__version__, len(layers), len(inputs)))
