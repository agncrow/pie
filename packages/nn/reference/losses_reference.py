"""the losses at their edges, held to PyTorch (torch 2.8, float64): what
reference.py's cases leave out. The script writes:

  data/loss_inputs.csv         every input: its name, its sizes and its
                               numbers, joined by spaces
  expected/loss_cases.csv      each case: its name, its inputs (up to
                               four, `none` past them), how many of them,
                               from the first, its gradient is taken with
                               respect to, the distance its row may be from
                               pie's and its row: the numbers of its value,
                               then the gradient of sum(value * c) with
                               respect to each of those inputs — c whole
                               eighths, as functional_reference.py's
  expected/loss_models.csv     the losses of a model's own answer: each
                               loss by the call a pie program writes, and
                               its row: the loss, then its gradient with
                               respect to the model's parameters
  expected/loss_refusals.csv   each call PyTorch refuses that pie must
                               refuse: its name, the call, the words pie
                               stops with and PyTorch's reason (the script
                               stops if PyTorch answers one)

held_losses.co computes the cases' rows with pie and compares, and runs the
models and the refusals, each as a program of its own.

Run from pie's root: ~/.venvs/gpt/bin/python -I packages/nn/reference/losses_reference.py
"""
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
inf = float('inf')
inputs = {}


def given(name, *dims):
    """a normal input, drawn by its name, so another input moves none"""
    inputs[name] = torch.tensor(np.round(np.random.default_rng(list(name.encode())).normal(0.0, 1.0, dims), 4))


def held(name, numbers):
    inputs[name] = torch.tensor(numbers, dtype=torch.float64)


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
    if not wrt:
        return joined(row)
    gs = torch.autograd.grad((value * weights(value.numel())).sum(), wrt, allow_unused=True)
    for g, w in zip(gs, wrt):
        row += (torch.zeros(w.numel()) if g is None else g.reshape(-1)).tolist()
    return joined(row)


cases = []
refusals = []


def case(name, fn, names, wrt=1, within=1e-12):
    cases.append((name, fn, names, wrt, within))


def refusal(name, call, says, fn):
    refusals.append((name, call, says, fn))


given('x45', 4, 5)
given('x34', 3, 4)
given('t34', 3, 4)
given('x5', 5)
held('w5', [0.5, 1.0, 2.0, 0.25, 1.5])

# classes: rows ignored, all of them or some, whatever they hold; one item
# with its class
held('none_counted', [-100, -100, -100, -100])
held('two_counted', [1, -100, 4, -100])
held('hollow', [[1.0, 2.0, 0.0], [-inf, 2.0, 0.0]])
held('second_ignored', [1, -100])


def classes(f):
    return lambda x, t, *w, **k: f(x, t.long(), *w, **k)


ce = classes(F.cross_entropy)
nll = classes(F.nll_loss)
case('ce_none_counted', lambda x, t: ce(x, t), ['x45', 'none_counted'])
case('ce_none_counted_smoothed', lambda x, t, w: ce(x, t, w, label_smoothing=0.1), ['x45', 'none_counted', 'w5'])
case('nll_none_counted', lambda x, t: nll(x, t), ['x45', 'none_counted'])
case('ce_two_counted_smoothed', lambda x, t, w: ce(x, t, w, label_smoothing=0.1), ['x45', 'two_counted', 'w5'])
case('ce_ignored_hollow', lambda x, t: ce(x, t), ['hollow', 'second_ignored'])
case('nll_ignored_hollow', lambda x, t: nll(x, t), ['hollow', 'second_ignored'])
case('ce_one_item', lambda x: F.cross_entropy(x, torch.tensor(2)), ['x5'])
case('ce_one_item_smoothed', lambda x, w: F.cross_entropy(x, torch.tensor(2), w, label_smoothing=0.1), ['x5', 'w5'])
case('nll_one_item', lambda x: F.nll_loss(x, torch.tensor(2)), ['x5'])
case('multi_margin_one_item', lambda x: F.multi_margin_loss(x, torch.tensor(2)), ['x5'])

# a margin met exactly passes the gradient on, as clamp(min = 0) does
held('left', [1.0, 1.0, 2.0, 3.0])
held('right', [1.0, 1.0, 2.0, 4.0])
held('sides', [1.0, -1.0, -1.0, 1.0])
held('distances', [1.0, 2.0, 1.0, 0.5, inf])
held('signs', [-1.0, -1.0, 1.0, 1.0, -1.0])
held('along', [[1.0, 0.0], [0.0, 2.0]])
held('across', [[0.0, 3.0], [1.0, 0.0]])
held('apart', [-1.0, -1.0])
held('same', [[0.5, -1.0, 0.25], [2.0, 0.0, 1.0]])
held('moved', [[1.5, -1.0, 0.25], [2.0, 1.0, 1.0]])
case('margin_ranking_met', lambda a, b, y: F.margin_ranking_loss(a, b, y, reduction='none'), ['left', 'right', 'sides'], 2)
case('hinge_embedding_met', lambda x, y: F.hinge_embedding_loss(x, y, reduction='none'), ['distances', 'signs'])
case('cosine_embedding_met', lambda a, b, y: F.cosine_embedding_loss(a, b, y, reduction='none'), ['along', 'across', 'apart'], 2)
case('triplet_met', lambda a, b: F.triplet_margin_loss(a, b, b, margin=1.0, eps=0.0, reduction='none'), ['same', 'moved'])

# probabilities at 0 and 1, and next to them: x still gets a gradient
held('at_the_ends', [0.0, 1.0, 0.0, 1.0, 1e-13, 1e-60, 1.0 - 1e-13, 0.3])
held('wanted', [1.0, 0.0, 0.25, 0.75, 0.5, 1.0, 0.0, 0.9])
case('bce_at_the_ends', lambda x, t: F.binary_cross_entropy(x, t, reduction='none'), ['at_the_ends', 'wanted'])

# a row of zeros: its norm is the epsilon, which PyTorch writes in single
held('one_empty', [[0.0, 0.0], [0.5, -1.0]])
case('cosine_embedding_of_an_empty_row', lambda a, b, y: F.cosine_embedding_loss(a, b, y, reduction='none'), ['one_empty', 'across', 'apart'], 2)

# variances: one for each row, one for all, and one below eps, which learns
held('v3', [0.5, 2.0, 0.25])
held('v31', [[0.5], [2.0], [0.25]])
held('v4', [0.5, 2.0, 0.25, 1.5])
given('square', 4, 4)
given('square_t', 4, 4)
held('v_low', [[0.0, 1.0, 1e-9, 1e-6], [2.0, 1e-7, 1e-5, 0.5], [0.0, 0.0, 1.0, 1e-300]])
case('gaussian_of_rows', lambda x, t, v: F.gaussian_nll_loss(x, t, v, reduction='none'), ['x34', 't34', 'v3'], 3)
case('gaussian_of_rows_kept', lambda x, t, v: F.gaussian_nll_loss(x, t, v, reduction='none'), ['x34', 't34', 'v31'], 3)
case('gaussian_of_rows_square', lambda x, t, v: F.gaussian_nll_loss(x, t, v), ['square', 'square_t', 'v4'], 3)
case('gaussian_of_one', lambda x, t: F.gaussian_nll_loss(x, t, 0.5, full=True), ['x34', 't34'], 2)
case('gaussian_below_eps', lambda x, t, v: F.gaussian_nll_loss(x, t, v, reduction='none'), ['x34', 't34', 'v_low'], 3)

# rows of more axes than two, and vectors
given('x235', 2, 3, 5)
held('y235', (inputs['x235'].numpy() > 0.2).astype(float))
given('a3', 3)
given('p3', 3)
given('n3', 3)
case('multilabel_of_three_axes', lambda x, y, w: F.multilabel_soft_margin_loss(x, y, w, reduction='none'), ['x235', 'y235', 'w5'])
case('triplet_of_vectors', lambda a, p, n: F.triplet_margin_loss(a, p, n), ['a3', 'p3', 'n3'], 3)
case('cosine_embedding_of_vectors', lambda a, b: F.cosine_embedding_loss(a, b, torch.tensor(-1.0), margin=-0.9), ['a3', 'p3'], 2)

# no rows at all
nothing = torch.zeros(0, 3)
case('bce_of_nothing', lambda: F.binary_cross_entropy(nothing, nothing), [], 0)
case('gaussian_of_nothing', lambda: F.gaussian_nll_loss(nothing, nothing, nothing), [], 0)

rows = []
for name, fn, names, wrt, within in cases:
    leaves = [inputs[n].clone().requires_grad_(k < wrt) for k, n in enumerate(names)]
    rows.append([name, ' '.join(names + ['none'] * (4 - len(names))), wrt, repr(within), row_of(fn(*leaves), leaves[:wrt])])
written('expected/loss_cases.csv', ['case', 'inputs', 'wrt', 'within', 'row'], rows)
written('data/loss_inputs.csv', ['name', 'dims', 'values'], [[n, str(list(t.shape)), joined(t.reshape(-1).tolist())] for n, t in inputs.items()])

# the losses of a model's own answer, whose axes a program knows only as it
# runs: linear[4, 3] of two rows, its parameters whole eighths
x = torch.tensor([[0.5, -1.0, 2.0, 0.25], [1.5, 0.75, -0.5, 1.0]])
other = torch.tensor([[1.0, 0.5, -0.5, 0.25], [0.0, -0.75, 1.5, 1.0]])
shares = torch.tensor([[0.2, 0.7, 0.1], [0.5, 0.25, 0.25]])
signs = torch.tensor([[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
kinds = torch.tensor([2, 0])


def model(theta, rows):
    return rows @ theta[:12].reshape(3, 4).T + theta[12:]


models = [
    ('cross_entropy', 'F.cross_entropy[out, kinds]', lambda o, a: F.cross_entropy(o, kinds)),
    ('cross_entropy_smoothed', 'F.cross_entropy[out, kinds, label_smoothing = 0.1]', lambda o, a: F.cross_entropy(o, kinds, label_smoothing=0.1)),
    ('cross_entropy_of_shares', 'F.cross_entropy[out, shares]', lambda o, a: F.cross_entropy(o, shares)),
    ('nll_loss', 'F.nll_loss[out, kinds]', lambda o, a: F.nll_loss(o, kinds)),
    ('binary_cross_entropy_with_logits', 'F.binary_cross_entropy_with_logits[out, shares]', lambda o, a: F.binary_cross_entropy_with_logits(o, shares)),
    ('binary_cross_entropy', 'F.binary_cross_entropy[1.0 / (1.0 + exp[-out]), shares]', lambda o, a: F.binary_cross_entropy(1.0 / (1.0 + torch.exp(-o)), shares)),
    ('smooth_l1_loss', 'F.smooth_l1_loss[out, shares]', lambda o, a: F.smooth_l1_loss(o, shares)),
    ('huber_loss', 'F.huber_loss[out, shares]', lambda o, a: F.huber_loss(o, shares)),
    ('gaussian_nll_loss', 'F.gaussian_nll_loss[out, shares, exp[again]]', lambda o, a: F.gaussian_nll_loss(o, shares, torch.exp(a))),
    ('poisson_nll_loss', 'F.poisson_nll_loss[out, shares, complete = true]', lambda o, a: F.poisson_nll_loss(o, shares, full=True)),
    ('margin_ranking_loss', 'F.margin_ranking_loss[out, again, signs]', lambda o, a: F.margin_ranking_loss(o, a, signs)),
    ('hinge_embedding_loss', 'F.hinge_embedding_loss[out, signs]', lambda o, a: F.hinge_embedding_loss(o, signs)),
    ('cosine_embedding_loss', 'F.cosine_embedding_loss[out, again, tensor[[1.0, -1.0]]]', lambda o, a: F.cosine_embedding_loss(o, a, torch.tensor([1.0, -1.0]))),
    ('triplet_margin_loss', 'F.triplet_margin_loss[out, again, shares, margin = 4.0]', lambda o, a: F.triplet_margin_loss(o, a, shares, margin=4.0)),
    ('multi_margin_loss', 'F.multi_margin_loss[out, kinds]', lambda o, a: F.multi_margin_loss(o, kinds)),
    ('multilabel_soft_margin_loss', 'F.multilabel_soft_margin_loss[out, shares]', lambda o, a: F.multilabel_soft_margin_loss(o, shares)),
    ('kl_div', "F.kl_div[out, shares, 'batchmean']", lambda o, a: F.kl_div(o, shares, reduction='batchmean')),
]
rows = []
for name, call, fn in models:
    theta = weights(15).requires_grad_(True)
    loss = fn(model(theta, x), model(theta, other))
    rows.append([name, call, joined([loss.item()] + torch.autograd.grad(loss, theta)[0].tolist())])
written('expected/loss_models.csv', ['case', 'call', 'row'], rows)

ones = torch.ones
half = torch.full((3,), 0.5)
refusal('bce_sizes', 'F.binary_cross_entropy[math.zeros[3, 1], math.zeros[3]]', 'binary_cross_entropy: x is [3, 1] and the target [3]: one target for each number of x', lambda: F.binary_cross_entropy(torch.zeros(3, 1), torch.zeros(3)))
refusal('bce_logits_sizes', 'F.binary_cross_entropy_with_logits[math.zeros[3, 4], math.zeros[4]]', 'binary_cross_entropy_with_logits: x is [3, 4] and the target [4]: one target for each number of x', lambda: F.binary_cross_entropy_with_logits(torch.zeros(3, 4), torch.zeros(4)))
refusal('bce_nan', 'F.binary_cross_entropy[[0.5, nan], [1.0, 0.0]]', 'binary_cross_entropy: x holds probabilities, from 0 to 1', lambda: F.binary_cross_entropy(torch.tensor([0.5, float('nan')]), torch.tensor([1.0, 0.0])))
refusal('bce_target', 'F.binary_cross_entropy[[0.5, 0.5], [2.0, 0.0]]', 'binary_cross_entropy: the target holds probabilities, from 0 to 1', lambda: F.binary_cross_entropy(half[:2], torch.tensor([2.0, 0.0])))
refusal('smooth_l1_beta', 'F.smooth_l1_loss[[0.5, 0.5], [2.0, 0.0], beta = -1.0]', 'smooth_l1_loss: beta is -1, not 0 or above', lambda: F.smooth_l1_loss(half[:2], half[:2], beta=-1.0))
refusal('huber_delta', 'F.huber_loss[[0.5, 0.5], [2.0, 0.0], delta = 0.0]', 'huber_loss: delta is 0, not above 0', lambda: F.huber_loss(half[:2], half[:2], delta=0.0))
refusal('ce_smoothing', 'F.cross_entropy[[[1.0, 2.0]], [0.0], label_smoothing = 1.5]', 'cross_entropy: label_smoothing is a share from 0 to 1, got 1.5', lambda: F.cross_entropy(torch.tensor([[1.0, 2.0]]), torch.tensor([0]), label_smoothing=1.5))
refusal('gaussian_variances', 'F.gaussian_nll_loss[math.zeros[3, 4], math.zeros[3, 4], math.ones[4]]', 'gaussian_nll_loss: x is [3, 4] and the variances [4]: one for each number of x, one for each row, or one for all', lambda: F.gaussian_nll_loss(torch.zeros(3, 4), torch.zeros(3, 4), ones(4)))
refusal('margin_ranking_axes', 'F.margin_ranking_loss[math.zeros[3, 1], math.zeros[3], 1.0]', 'margin_ranking_loss: x1 is [3, 1] and x2 [3]: as many axes in each', lambda: F.margin_ranking_loss(torch.zeros(3, 1), torch.zeros(3), ones(1)))
refusal('triplet_axes', 'F.triplet_margin_loss[math.zeros[3, 4], math.zeros[3, 4], math.zeros[4]]', 'triplet_margin_loss: the anchor is [3, 4], the positive [3, 4] and the negative [4]: as many axes in each', lambda: F.triplet_margin_loss(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(4)))
refusal('triplet_margin', 'F.triplet_margin_loss[math.zeros[3, 4], math.zeros[3, 4], math.zeros[3, 4], margin = 0.0]', 'triplet_margin_loss: margin is 0, not above 0', lambda: F.triplet_margin_loss(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(3, 4), margin=0.0))
refusal('multi_margin_power', 'F.multi_margin_loss[math.zeros[2, 3], [0.0, 1.0], 3]', 'multi_margin_loss: p is 1 or 2, got 3', lambda: F.multi_margin_loss(torch.zeros(2, 3), torch.tensor([0, 1]), p=3))
refusal('multi_margin_ignored', 'F.multi_margin_loss[math.zeros[2, 3], [0.0, -100.0]]', 'a target is a class of 3, a whole number from 0 to 2', lambda: F.multi_margin_loss(torch.zeros(2, 3), torch.tensor([0, -100])))
refusal('cosine_embedding_signs', 'F.cosine_embedding_loss[math.ones[3, 2], math.ones[3, 2], [1.0, -1.0]]', 'cosine_embedding_loss: a y for each of 3 rows, got 2', lambda: F.cosine_embedding_loss(ones(3, 2), ones(3, 2), torch.tensor([1.0, -1.0])))
rows = []
for name, call, says, fn in refusals:
    try:
        answered = fn()
    except Exception as e:
        rows.append([name, call, says, ('%s: %s' % (type(e).__name__, e)).split('\n')[0]])
        continue
    raise SystemExit('%s: PyTorch answers %s' % (name, answered))
written('expected/loss_refusals.csv', ['case', 'call', 'says', 'pytorch'], rows)
