"""nn.data's edges held to torch.utils.data (torch 2.8, float64).

    ~/.venvs/gpt/bin/python -I packages/nn/reference/training_reference.py

held_data.co compares pie's answers with:

  data/data_weights.csv    weights as a frame's column
  expected/data_ints.csv   the positions a loader and samplers hand out
                           where the seed is negative, and those drawn by
                           the weights
  expected/data_rows.csv   the items of tensors of one to six axes at a
                           batch's positions: from the end, repeated, none
"""
import os

import torch
from torch.utils.data import (DataLoader, RandomSampler, SubsetRandomSampler, TensorDataset, WeightedRandomSampler,
                              default_collate)

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))


def gen(seed):
    return torch.Generator().manual_seed(seed)


def text(values):
    """the numbers, or - where there are none"""
    return ' '.join(str(v) for v in values) or '-'


def write(name, header, lines):
    with open(os.path.join(HERE, name), 'w') as f:
        f.write('\n'.join([header] + lines) + '\n')


def order(loader, epochs):
    return [int(i) for _ in range(epochs) for batch in loader for i in batch]


weights = [0.5, 1.0, 0.25]
write('data/data_weights.csv', 'item,weight', ['%d,%r' % (i, w) for i, w in enumerate(weights)])

ten = range(10)
ints = [
    ('loader_seed_-5', order(DataLoader(ten, batch_size=4, shuffle=True, generator=gen(-5)), 2)),
    ('random_seed_-7', order(DataLoader(ten, batch_size=4, sampler=RandomSampler(ten, generator=gen(-7))), 2)),
    ('subset_seed_-2', order(DataLoader(ten, batch_size=4, sampler=SubsetRandomSampler([5, 7, 9, 2], generator=gen(-2))), 2)),
    ('weighted_seed_3', list(WeightedRandomSampler(weights, 5, generator=gen(3)))),
]
write('expected/data_ints.csv', 'case,values', ['%s,%s' % (name, text(v)) for name, v in ints])

lines = []
for shape in [(5,), (5, 1), (5, 3), (5, 2, 2), (5, 1, 2, 2), (5, 2, 1, 2, 2), (5, 1, 2, 1, 2, 2), (5, 0)]:
    count = torch.Size(shape).numel()
    t = torch.arange(count, dtype=torch.float64).reshape(shape)
    for at in [[4, 1], [-1, 0], [2, 2, -5], [3], []]:
        got = t[torch.tensor(at, dtype=torch.int64)]
        if at:
            assert torch.equal(default_collate([TensorDataset(t)[i] for i in at])[0], got)
        lines.append('%s,%s,%s,%s' % (text(shape), text(at), text(got.shape), text(int(v) for v in got.flatten())))
write('expected/data_rows.csv', 'dims,positions,laid,items', lines)
