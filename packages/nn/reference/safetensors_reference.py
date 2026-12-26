"""nn.safetensors held to Hugging Face's safetensors library (0.7, through
safetensors.torch, torch 2.8).

The script writes, with the library itself:

  data/st_state.csv           the numbers of a state of four tensors and
                              their shapes, row by row
  data/st_<dtype>.safetensors that state saved in F64 (with metadata), F32,
                              F16 and BF16, as torch's .to(dtype) rounds
                              each number; and a state of whole numbers
                              saved in I64
  data/st_all.safetensors     a tensor of each dtype the format has
  expected/st_<dtype>.csv     the numbers each file holds, as float64
  expected/st_all.csv         each tensor of st_all: its name, its shape
                              and its numbers as float64, joined by spaces
  data/st_edges.safetensors   the edges of the whole numbers: unsigned ones
                              from 2^63 up and halfway between two
                              float64s, int64's least and largest, a truth
                              written as the byte 2; expected/st_edges.csv
                              holds what torch reads
  data/st_least.safetensors   int64's least number and the largest float64
                              below 2^63, saved from float64
  data/st_odd.safetensors     tensors whose names need escaping, are not
                              ASCII or are empty, of no numbers and of six
                              axes, with metadata that needs escaping
  expected/st_headers.csv     headers whole and broken, the bytes held
                              after each, and whether the library reads it
  data/st_model.safetensors   the state_dict of a model torch made: a
                              linear layer, a tanh, a linear layer
  data/st_model_x.csv, expected/st_model_y.csv
                              an input and what that model makes of it

held_safetensors.co saves the same states and compares the bytes with the
library's, loads every file and compares the numbers with torch's, and
reads or refuses every header as the library does.

Run from pie's root: ~/.venvs/gpt/bin/python -I packages/nn/reference/safetensors_reference.py
"""
import csv
import json
import os
import struct

import numpy as np
import torch
from safetensors import SafetensorError, deserialize, serialize_file
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261108)


def path(name):
    p = os.path.join(HERE, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# the edges of the narrow formats: signed zeros, half's largest number and
# its overflow's midpoint, half's smallest subnormal and the midpoints
# around it, a number just past half's and bfloat16's midpoints (one
# rounding and two part there), infinities and a NaN
edges = [0.0, -0.0, 65504.0, 65519.99, 65520.0, -65520.0, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -26, 1e-8,
         1 + 2.0 ** -11 + 2.0 ** -40, 1 + 2.0 ** -11, 1 + 3 * 2.0 ** -11, 1 + 2.0 ** -8 + 2.0 ** -40,
         -3.75, 6.1e-05, 1e30, -1e-30, 3.4e38, 3.5e38, float('inf'), float('-inf'), float('nan')]
state = {
    'weight': torch.tensor(rng.normal(0.0, 1.0, (3, 4)) * np.array([1e-6, 1.0, 300.0, 1e5])),
    'bias': torch.tensor(rng.uniform(-1.0, 1.0, 4)),
    'emb.weight': torch.tensor(rng.normal(0.0, 0.02, (2, 3, 2))),
    'edges': torch.tensor(edges, dtype=torch.float64),
}
with open(path('data/st_state.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['name', 'dims', 'values'])
    for name, t in state.items():
        out.writerow([name, str(list(t.shape)), ' '.join(repr(float(x)) for x in t.flatten().tolist())])

dtypes = {'F64': torch.float64, 'F32': torch.float32, 'F16': torch.float16, 'BF16': torch.bfloat16}
for word, dtype in dtypes.items():
    held = {k: v.to(dtype) for k, v in state.items()}
    save_file(held, path('data/st_%s.safetensors' % word.lower()), metadata={'format': 'pt'} if word == 'F64' else None)
    back = load_file(path('data/st_%s.safetensors' % word.lower()))
    with open(path('expected/st_%s.csv' % word.lower()), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['name', 'values'])
        for name in sorted(back):
            out.writerow([name, ' '.join(repr(float(x)) for x in back[name].double().flatten().tolist())])
ints = {'counts': torch.tensor([0, -1, 2 ** 40, -2 ** 53, 7], dtype=torch.int64), 'steps': torch.tensor([[3], [4]], dtype=torch.int64)}
save_file(ints, path('data/st_i64.safetensors'))

least = torch.tensor([-2.0 ** 63, 2.0 ** 63 - 1024], dtype=torch.float64).to(torch.int64)
save_file({'least': least}, path('data/st_least.safetensors'))
odd = {'': torch.tensor([1.0]), 'tab\tquote"back\\slash': torch.tensor([[2.0, 3.0]]), '\x01\x1f\n': torch.zeros(0, 3),
       'é中😀': torch.tensor([4.0, 5.0]), 'six': torch.arange(2.0).reshape(1, 1, 1, 1, 1, 2), 'Z/z': torch.zeros(2, 0, 2)}
save_file({k: v.double() for k, v in odd.items()}, path('data/st_odd.safetensors'), metadata={'a "b"': 'c\\d\té'})

every = {
    'f64': torch.tensor([1.5, -2.25, 1e300], dtype=torch.float64),
    'f32': torch.tensor([0.1, -3.0e38, 1e-40], dtype=torch.float32),
    'f16': torch.tensor([[0.1, -65504.0], [6e-8, 1.0]], dtype=torch.float16),
    'bf16': torch.tensor([0.1, -3.0e38, 9.2e-41, float('inf')], dtype=torch.bfloat16),
    'i64': torch.tensor([-(2 ** 62), 5], dtype=torch.int64),
    'i32': torch.tensor([-(2 ** 31), 2 ** 31 - 1], dtype=torch.int32),
    'i16': torch.tensor([-32768, 32767], dtype=torch.int16),
    'i8': torch.tensor([-128, 127], dtype=torch.int8),
    'u64': torch.tensor([2 ** 62, 0], dtype=torch.uint64),
    'u32': torch.tensor([2 ** 32 - 1], dtype=torch.uint32),
    'u16': torch.tensor([65535, 1], dtype=torch.uint16),
    'u8': torch.tensor([255, 0, 9], dtype=torch.uint8),
    'flag': torch.tensor([True, False, True]),
    'one': torch.tensor(2.5, dtype=torch.float64),
}
save_file(every, path('data/st_all.safetensors'), metadata={'note': 'a tensor of each dtype'})
U = [2 ** 63, 2 ** 64 - 1, 2 ** 63 + 1024, 2 ** 63 + 1025, 2 ** 63 + 3072, 2 ** 53 + 1, 7]
I = [-2 ** 63, 2 ** 63 - 1, 2 ** 53 + 1, 2 ** 53 + 3, -2 ** 53 - 1]
serialize_file({'top': {'dtype': 'uint64', 'shape': [len(U)], 'data': struct.pack('<%dQ' % len(U), *U)},
                'ends': {'dtype': 'int64', 'shape': [len(I)], 'data': struct.pack('<%dq' % len(I), *I)},
                'truth': {'dtype': 'bool', 'shape': [3], 'data': bytes([0, 1, 2])}}, path('data/st_edges.safetensors'), None)
for word in ('all', 'edges'):
    back = load_file(path('data/st_%s.safetensors' % word))
    with open(path('expected/st_%s.csv' % word), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['name', 'dims', 'values'])
        for name in sorted(back):
            t = back[name]
            out.writerow([name, str(list(t.shape)), ' '.join(repr(float(x)) for x in t.double().flatten().tolist())])


def entry(first, last, shape=None, dtype='F64', **more):
    return dict(dtype=dtype, shape=[(last - first) // 8] if shape is None else shape, data_offsets=[first, last], **more)


# headers and how many bytes follow each: the library reads or refuses it
headers = [
    ('one tensor', {'a': entry(0, 16)}, 16),
    ('no tensor', {}, 0),
    ('metadata alone', {'__metadata__': {'k': 'v'}}, 0),
    ('two in another order', {'b': entry(8, 16), 'a': entry(0, 8)}, 16),
    ('a number of no axes', {'a': entry(0, 8, [])}, 8),
    ('tensors of no bytes between', {'a': entry(0, 8), 'b': entry(8, 8, [0, 3]), 'c': entry(8, 16), 'd': entry(16, 16, [0])}, 16),
    ('a field more', {'a': entry(0, 16, more=1)}, 16),
    ('half bytes', {'a': entry(0, 1, [2], 'F4')}, 1),
    ('three halves of a byte', {'a': entry(0, 2, [3], 'F4')}, 2),
    ('complex numbers', {'a': entry(0, 16, dtype='C64')}, 16),
    ('metadata null', {'__metadata__': None, 'a': entry(0, 16)}, 16),
    ('cut short', {'a': entry(0, 16)}, 12),
    ('bytes left over', {'a': entry(0, 16)}, 17),
    ('bytes and no tensor', {}, 8),
    ('past the end', {'a': entry(0, 8), 'b': entry(8, 24)}, 16),
    ('overlapping', {'a': entry(0, 16), 'b': entry(8, 24)}, 24),
    ('the same bytes', {'a': entry(0, 16), 'b': entry(0, 16)}, 16),
    ('a hole', {'a': entry(0, 8), 'b': entry(16, 24)}, 24),
    ('a hole first', {'a': entry(8, 16)}, 16),
    ('no bytes inside another', {'a': entry(0, 16), 'b': entry(8, 8, [0])}, 16),
    ('from before the start', {'a': dict(dtype='F64', shape=[2], data_offsets=[-8, 8])}, 8),
    ('before the start', {'a': dict(dtype='F64', shape=[1], data_offsets=[-16, -8])}, 0),
    ('backwards', {'a': dict(dtype='F64', shape=[1], data_offsets=[8, 0])}, 8),
    ('backwards with no numbers', {'a': dict(dtype='F64', shape=[0], data_offsets=[8, 0])}, 8),
    ('more numbers than bytes', {'a': entry(0, 16, [3])}, 16),
    ('fewer numbers than bytes', {'a': entry(0, 16, [1])}, 16),
    ('two numbers of no axes', {'a': entry(0, 16, [])}, 16),
    ('a shape of -2 by -1', {'a': entry(0, 16, [-2, -1])}, 16),
    ('a shape of 2.0', {'a': entry(0, 16, [2.0])}, 16),
    ('a shape of 2.7', {'a': entry(0, 16, [2.7])}, 16),
    ('a shape of text', {'a': entry(0, 16, ['2'])}, 16),
    ('a shape of null', {'a': entry(0, 16, [None])}, 16),
    ('a shape that is a number', {'a': entry(0, 16, 2)}, 16),
    ('a shape past 64 bits', {'a': entry(0, 0, [2 ** 32, 2 ** 32, 0])}, 0),
    ('one offset', {'a': dict(dtype='F64', shape=[2], data_offsets=[0])}, 16),
    ('three offsets', {'a': dict(dtype='F64', shape=[2], data_offsets=[0, 16, 16])}, 16),
    ('offsets of floats', {'a': dict(dtype='F64', shape=[2], data_offsets=[0.0, 16.0])}, 16),
    ('offsets of text', {'a': dict(dtype='F64', shape=[2], data_offsets=['0', '16'])}, 16),
    ('an offset of null', {'a': dict(dtype='F64', shape=[2], data_offsets=[0, None])}, 16),
    ('no offsets', {'a': dict(dtype='F64', shape=[2])}, 16),
    ('no shape', {'a': dict(dtype='F64', data_offsets=[0, 16])}, 16),
    ('no dtype', {'a': dict(shape=[2], data_offsets=[0, 16])}, 16),
    ('a dtype there is none of', {'a': entry(0, 16, dtype='F128')}, 16),
    ('a dtype in lower case', {'a': entry(0, 16, dtype='f64')}, 16),
    ('a dtype that is a number', {'a': entry(0, 16, dtype=64)}, 16),
    ('a tensor that is a number', {'a': 1}, 0),
    ('a tensor that is null', {'a': None}, 0),
    ('metadata of numbers', {'__metadata__': {'k': 1}, 'a': entry(0, 16)}, 16),
    ('metadata that is a list', {'__metadata__': ['k'], 'a': entry(0, 16)}, 16),
    ('metadata that is a tensor', {'__metadata__': entry(0, 16)}, 16),
    ('a list', [], 0),
    ('a number', 3, 0),
    ('null', None, 0),
    ('a name twice in one place', '{"a":%s,"a":%s}' % ((json.dumps(entry(0, 16)),) * 2), 16),
    ('a name twice in two places', '{"a":%s,"a":%s}' % (json.dumps(entry(0, 8)), json.dumps(entry(8, 16))), 16),
    ('no JSON', '{a:1}', 0),
    ('JSON cut short', '{"a":', 0),
    ('more after the JSON', '{}x', 0),
]
read = 0
with open(path('expected/st_headers.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['case', 'held', 'head', 'library'])
    for name, head, held in headers:
        text = head if isinstance(head, str) and name != 'null' else json.dumps(head)
        try:
            deserialize(struct.pack('<Q', len(text)) + text.encode() + bytes(held))
            verdict = 'reads'
        except SafetensorError:
            verdict = 'refuses'
        read += verdict == 'reads'
        out.writerow([name, held, text, verdict])

# a model PyTorch made and saved: pie loads its state into the same model
# and runs it on the same input
torch.manual_seed(3)
model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2)).double()
save_file(model.state_dict(), path('data/st_model.safetensors'))
x = torch.tensor(rng.normal(0.0, 1.0, (5, 3)))
with open(path('data/st_model_x.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['c%d' % i for i in range(3)])
    for r in x.tolist():
        out.writerow([repr(v) for v in r])
with open(path('expected/st_model_y.csv'), 'w', newline='') as f:
    out = csv.writer(f)
    y = model(x).detach().flatten().tolist()
    out.writerow(['c%d' % i for i in range(len(y))])
    out.writerow([repr(v) for v in y])
print('safetensors %s: %d files written, %d of %d headers read'
      % (__import__('safetensors').__version__, len(dtypes) + 5, read, len(headers)))
