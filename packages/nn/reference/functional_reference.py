"""nn.functional at its edges, held to PyTorch (torch 2.8, float64): what
reference.py's, spatial_reference.py's and attention_reference.py's cases
leave out. The script writes:

  data/fn_inputs.csv        every input: its name, its sizes and its
                            numbers (rounded to four decimals, so the same
                            double in both), joined by spaces
  expected/fn_cases.csv     each case: its name, its inputs (up to four,
                            `none` past them), how many of them, from the
                            first, its gradient is taken with respect to,
                            the distance its row may be from pie's (1e-12
                            unless the case says why) and its row: the
                            numbers of its value, then the gradient of
                            sum(value * c) with respect to each of those
                            inputs — c whole eighths, as reference.py's
  expected/fn_refusals.csv  each call PyTorch refuses that pie must refuse:
                            its name, the call as a pie program writes it,
                            the words pie stops with and PyTorch's reason
                            (the script stops if PyTorch answers one)
  expected/fn_dropout.csv   layers trained with dropout: each case's name,
                            its inputs (two, `none` past them), its seed
                            and its row: the numbers of its value, then
                            the gradient of sum(value * c) with respect to
                            its parameters and to each input. The
                            parameters and the dropouts are drawn from the
                            generator the seed starts, as PyTorch draws
                            them

held_functional.co computes the cases' rows with pie and compares, and runs
the refusals; held_dropout.co does so for the layers trained with dropout.

Run from pie's root: ~/.venvs/gpt/bin/python -I packages/nn/reference/functional_reference.py
"""
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
inputs = {}


def given(name, *dims):
    """a normal input, drawn by its name, so another input moves none"""
    inputs[name] = torch.tensor(np.round(np.random.default_rng(list(name.encode())).normal(0.0, 1.0, dims), 4))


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


def case(name, fn, names, wrt=None, within=1e-12):
    cases.append((name, fn, names, len(names) if wrt is None else wrt, within))


def refusal(name, call, says, fn):
    refusals.append((name, call, says, fn))


# attention: a mask holding L * S numbers is the [L, S] of every item only
# where it is laid so
inf = float('inf')
given('q333', 3, 3, 3)
given('q2222', 2, 2, 2, 2)
inputs['mask_items'] = torch.tensor([[[0.0, 0.0, -inf]], [[0.0, 0.0, 0.0]], [[-inf, 0.0, 0.0]]])
inputs['mask_heads'] = torch.tensor([[[[0.0, -inf]]], [[[0.0, 0.5]]]])
case('sdpa_mask_of_items', lambda q, m: F.scaled_dot_product_attention(q, q, q, m), ['q333', 'mask_items'], 1)
case('sdpa_mask_of_heads', lambda q, m: F.scaled_dot_product_attention(q, q, q, m), ['q2222', 'mask_heads'], 1)
# a query masked from every key answers zeros, and passes no gradient on;
# multi_head_attention_forward's rows are NaN where it is asked for the
# weights
inputs['row_masked'] = torch.tensor([[0.0, -inf, 0.0], [-inf, -inf, -inf], [0.0, 0.5, -inf]])
inputs['items_masked'] = torch.tensor([[[[0.0, 0.0]]], [[[-inf, -inf]]]])
case('sdpa_row_masked', lambda q, m: F.scaled_dot_product_attention(q, q, q, m), ['q333', 'row_masked'], 1)
case('sdpa_item_masked', lambda q, m: F.scaled_dot_product_attention(q, q, q, m), ['q2222', 'items_masked'], 1)
given('mha_x', 3, 2, 4)
given('mha_in', 12, 4)
given('mha_out', 4, 4)
inputs['mha_padding'] = torch.tensor([[0.0, 0.0, -inf], [-inf, -inf, -inf]])


def attended(x, w, o, padding, asked):
    out, ws = F.multi_head_attention_forward(x, x, x, 4, 2, w, None, None, None, False, 0.0, o, None, key_padding_mask=padding, need_weights=asked)
    return out if ws is None else torch.cat([out.reshape(-1), ws.reshape(-1)])


case('mha_item_masked', lambda x, w, o, p: attended(x, w, o, p, False), ['mha_x', 'mha_in', 'mha_out', 'mha_padding'], 3)
case('mha_item_masked_weights', lambda x, w, o, p: attended(x, w, o, p, True), ['mha_x', 'mha_in', 'mha_out', 'mha_padding'], 3)
# a mask of one number masks the one key there is: beside the zero attention
# its query attends to that alone
given('mha_one', 1, 1, 4)
inputs['one_masked'] = torch.tensor([[-inf]])
inputs['one_weighed'] = torch.tensor([[-1.5]])


def beside_zero(x, w, o, mask, padding):
    return F.multi_head_attention_forward(x, x, x, 4, 2, w, None, None, None, True, 0.0, o, None, attn_mask=mask, key_padding_mask=padding, need_weights=False)[0]


case('mha_one_key_masked', lambda x, w, o, p: beside_zero(x, w, o, None, p), ['mha_one', 'mha_in', 'mha_out', 'one_masked'], 3)
case('mha_one_key_weighed', lambda x, w, o, m: beside_zero(x, w, o, m, None), ['mha_one', 'mha_in', 'mha_out', 'one_weighed'], 3)


def padded(padding):
    x = torch.ones(3, 2, 4)
    return F.multi_head_attention_forward(x, x, x, 4, 2, torch.ones(12, 4), None, None, None, False, 0.0, torch.ones(4, 4), None, key_padding_mask=padding)[0]


for name, dims, laid in (('mha_padding_turned', (3, 2), '[3, 2]'), ('mha_padding_flat', (6,), '[6]')):
    refusal(name, 'F.multi_head_attention_forward[math.ones[3, 2, 4], math.ones[3, 2, 4], math.ones[3, 2, 4], 4, 2, math.ones[12, 4], 0.0, 0.0, 0.0, false, 0.0, math.ones[4, 4], 0.0, key_padding_mask = math.zeros%s].output' % laid, 'expecting key_padding_mask shape of [2, 3], but it is %s' % laid, lambda dims=dims: padded(torch.zeros(dims)))
refusal('sdpa_mask_turned', 'F.scaled_dot_product_attention[math.ones[2, 3, 4], math.ones[2, 5, 4], math.ones[2, 5, 4], attn_mask = math.zeros[5, 3]]', 'the mask [5, 3] does not broadcast to [2, 3, 5]',
        lambda: F.scaled_dot_product_attention(torch.ones(2, 3, 4), torch.ones(2, 5, 4), torch.ones(2, 5, 4), torch.zeros(5, 3)))
refusal('sdpa_mask_flat', 'F.scaled_dot_product_attention[math.ones[2, 3, 4], math.ones[2, 5, 4], math.ones[2, 5, 4], attn_mask = math.zeros[15]]', 'the mask [15] does not broadcast to [2, 3, 5]',
        lambda: F.scaled_dot_product_attention(torch.ones(2, 3, 4), torch.ones(2, 5, 4), torch.ones(2, 5, 4), torch.zeros(15)))

# normalizations of a shape that is not the input's last axes, and of one
# number by itself
refusal('layer_norm_shape', 'F.layer_norm[math.ones[3, 4], [3]]', 'the normalized shape [3] is not the last axes of x [3, 4]', lambda: F.layer_norm(torch.ones(3, 4), [3]))
refusal('layer_norm_shape_of_two', 'F.layer_norm[math.ones[3, 3, 4], [2, 6]]', 'the normalized shape [2, 6] is not the last axes of x [3, 3, 4]', lambda: F.layer_norm(torch.ones(3, 3, 4), [2, 6]))
refusal('layer_norm_no_shape', 'F.layer_norm[math.ones[3, 4], []]', 'the normalized shape [] is not the last axes of x [3, 4]', lambda: F.layer_norm(torch.ones(3, 4), []))
refusal('rms_norm_shape', 'F.rms_norm[math.ones[3, 4], [3]]', 'the normalized shape [3] is not the last axes of x [3, 4]', lambda: F.rms_norm(torch.ones(3, 4), [3]))
refusal('batch_norm_one_value', 'F.batch_norm[math.ones[1, 3], math.zeros[3], math.ones[3], training = true]', 'batch_norm: expected more than 1 value per channel when training, got input size [1, 3]', lambda: F.batch_norm(torch.ones(1, 3), torch.zeros(3), torch.ones(3), training=True))
refusal('group_norm_one_value', 'F.group_norm[math.ones[1, 6], 6]', 'group_norm: expected more than 1 value per channel when training, got input size [1, 6]', lambda: F.group_norm(torch.ones(1, 6), 6))
refusal('batch_norm_statistics', 'F.batch_norm[math.ones[2, 3], math.zeros[2], math.ones[2]]', 'batch_norm: running_mean and running_var hold a number for each of the 3 channels of x [2, 3]', lambda: F.batch_norm(torch.ones(2, 3), torch.zeros(2), torch.ones(2)))
refusal('group_norm_below', 'F.group_norm[math.ones[2, 6], -1]', 'group_norm: 6 channels do not split into -1 groups', lambda: F.group_norm(torch.ones(2, 6), -1))
refusal('adaptive_below', 'F.adaptive_avg_pool1d[math.ones[1, 1, 6], -1]', 'adaptive pooling: output_size is 1 or more along each axis, and it is [-1]', lambda: F.adaptive_avg_pool1d(torch.ones(1, 1, 6), -1))
refusal('instance_norm_one_value', 'F.instance_norm[math.ones[2, 3, 1]]', 'instance_norm: expected more than 1 value per channel when training, got input size [2, 3, 1]', lambda: F.instance_norm(torch.ones(2, 3, 1)))

# a cell's step of another width than its weights', or of fewer states than
# rows
for name, outs in [('rnn_tanh_cell', 3), ('rnn_relu_cell', 3), ('gru_cell', 9)]:
    step = getattr(torch, name)
    refusal(name + '_input', 'F.%s[math.ones[2, 6], math.ones[3, 3], math.ones[%d, 4], math.ones[%d, 3]]' % (name, outs, outs), name + ': the input is [2, 6], and its weight takes rows of 4', lambda step=step, outs=outs: step(torch.ones(2, 6), torch.ones(3, 3), torch.ones(outs, 4), torch.ones(outs, 3)))
    refusal(name + '_state', 'F.%s[math.ones[2, 4], math.ones[3, 2], math.ones[%d, 4], math.ones[%d, 3]]' % (name, outs, outs), name + ': the state is [3, 2], and its weight takes rows of 3', lambda step=step, outs=outs: step(torch.ones(2, 4), torch.ones(3, 2), torch.ones(outs, 4), torch.ones(outs, 3)))
    refusal(name + '_batch', 'F.%s[math.ones[2, 4], math.ones[1, 3], math.ones[%d, 4], math.ones[%d, 3]]' % (name, outs, outs), name + ': the input is [2, 4] and the state [1, 3]', lambda step=step, outs=outs: step(torch.ones(2, 4), torch.ones(1, 3), torch.ones(outs, 4), torch.ones(outs, 3)))
refusal('lstm_cell_batch', 'F.lstm_cell[math.ones[2, 4], math.ones[2, 3], math.ones[1, 3], math.ones[12, 4], math.ones[12, 3]].h', 'lstm_cell: the input is [2, 4] and the state [1, 3]', lambda: torch.lstm_cell(torch.ones(2, 4), (torch.ones(2, 3), torch.ones(1, 3)), torch.ones(12, 4), torch.ones(12, 3)))
refusal('lstm_cell_input', 'F.lstm_cell[math.ones[2, 6], math.ones[3, 3], math.ones[3, 3], math.ones[12, 4], math.ones[12, 3]].h', 'lstm_cell: the input is [2, 6], and its weight takes rows of 4', lambda: torch.lstm_cell(torch.ones(2, 6), (torch.ones(3, 3), torch.ones(3, 3)), torch.ones(12, 4), torch.ones(12, 3)))

# nearest resampling at sizes and scales where PyTorch's two kernels read
# other numbers: the one for planes of two axes that add to no more than 128
# rounds the scale to single first and takes a size kept or doubled step by
# step, and the other does neither. PyTorch's own backward always does both,
# so past the small planes its gradient is not its value's: held there is
# the value alone
given('line2', 1, 1, 2)
given('line6', 1, 2, 6)
given('plane2', 1, 1, 1, 2)
given('plane3', 1, 1, 1, 3)
given('volume2', 1, 1, 2, 1, 2)
case('nearest_line_by_size', lambda x: F.interpolate(x, 82), ['line2'], 0)
case('nearest_line_doubled', lambda x: F.interpolate(x, scale_factor=2.16), ['line6'], 0)
case('nearest_line_kept', lambda x: F.interpolate(x, scale_factor=1.05), ['line6'], 0)
case('nearest_exact_line_by_size', lambda x: F.interpolate(x, 41, mode='nearest-exact'), ['line2'], 0)
case('nearest_plane_by_size', lambda x: F.interpolate(x, (1, 82)), ['plane2'])
case('nearest_plane_kept', lambda x: F.interpolate(x, scale_factor=(1.0, 1.05)), ['plane2'])
case('nearest_exact_plane_by_size', lambda x: F.interpolate(x, (1, 41), mode='nearest-exact'), ['plane2'])
case('nearest_large_plane_by_size', lambda x: F.interpolate(x, (1, 141)), ['plane3'], 0)
case('nearest_exact_large_plane_by_size', lambda x: F.interpolate(x, (1, 141), mode='nearest-exact'), ['plane2'], 0)
case('nearest_volume_kept', lambda x: F.interpolate(x, scale_factor=1.05), ['volume2'], 0)
# the linear modes copy an axis whose size a scale factor keeps, whatever the
# factor, forwards and backwards alike
given('line3kept', 1, 2, 3)
given('plane34', 1, 2, 3, 4)
given('volume323', 1, 1, 3, 2, 3)
case('linear_line_kept', lambda x: F.interpolate(x, scale_factor=1.3, mode='linear'), ['line3kept'])
case('bilinear_plane_kept', lambda x: F.interpolate(x, scale_factor=(1.3, 1.7), mode='bilinear'), ['plane34'])
case('trilinear_volume_kept', lambda x: F.interpolate(x, scale_factor=(1.3, 2.5, 1.1), mode='trilinear'), ['volume323'])

# power-average pooling where a window's powers sum to 0: no gradient
inputs['holes'] = torch.tensor([[[0.0, 0.0, 1.5, -0.5, 0.0, 0.25, 1.0, -1.0]]])
inputs['plane_of_holes'] = torch.tensor([[[[0.0, 0.0, 2.0, 0.5], [0.0, 0.0, 0.0, 1.0]]]])
for name, p in [('2', 2.0), ('3', 3.0), ('1', 1.0), ('inf', inf)]:
    case('lp_pool_of_zeros_' + name, lambda x, p=p: F.lp_pool1d(x, p, 2), ['holes'])
case('lp_pool2d_of_zeros', lambda x: F.lp_pool2d(x, 2.0, 2), ['plane_of_holes'])

# norms: the largest of |x|, its gradient shared among ties; the count of
# nonzeros; a power below 1 of an item of 0; vectors; a NaN, which passes; and
# inputs broadcast to one another before their norms are taken
inputs['tied'] = torch.tensor([[2.0, -2.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-1.0, 0.5, 0.75, 0.0]])
inputs['tied_nan'] = torch.tensor([[2.0, -2.0, 1.0, 2.0], [0.0, float('nan'), 1.0, 0.0], [-1.0, 0.5, 0.75, 0.0]])
given('row34', 3, 4)
given('vec4', 4)
given('other4', 4)
given('column3', 3, 1)
for name, p in [('inf', inf), ('least', -inf), ('count', 0.0), ('half', 0.5), ('inverse', -1.0)]:
    case('normalize_' + name, lambda x, p=p: F.normalize(x, p), ['tied'])
    case('pairwise_distance_' + name, lambda x, y, p=p: F.pairwise_distance(x, y, p, 0.0 if p == 0.5 else 1e-6), ['tied', 'row34'])
case('normalize_nan', lambda x: F.normalize(x), ['tied_nan'])
case('normalize_nan_inf', lambda x: F.normalize(x, inf), ['tied_nan'], 0)
case('pairwise_distance_nan', lambda x, y: F.pairwise_distance(x, y), ['tied_nan', 'row34'])
case('normalize_vector', lambda x: F.normalize(x, dim=0), ['vec4'])
case('normalize_vector_3', lambda x: F.normalize(x, 3.0, 0), ['vec4'])
case('pairwise_distance_vectors', lambda x, y: F.pairwise_distance(x, y), ['vec4', 'other4'])
case('cosine_similarity_vectors', lambda x, y: F.cosine_similarity(x, y, 0), ['vec4', 'other4'])
case('cosine_similarity_of_one', lambda x, y: F.cosine_similarity(x, y), ['row34', 'other4'])
case('cosine_similarity_of_a_column', lambda x, y: F.cosine_similarity(x, y), ['row34', 'column3'])
# norms below eps: held at it, their gradient passed on as if they were not
inputs['small34'] = inputs['row34'] * 1e-3
case('cosine_similarity_below_eps', lambda x, y: F.cosine_similarity(x, y, eps=0.01), ['small34', 'row34'], 2)

# a slope for each channel of three axes and more, and one for all
given('x234', 2, 3, 4)
given('x2322', 2, 3, 2, 2)
given('slope3', 3)
given('slope1', 1)
case('prelu_channels_of_three_axes', lambda x, w: F.prelu(x, w), ['x234', 'slope3'])
case('prelu_channels_of_four_axes', lambda x, w: F.prelu(x, w), ['x2322', 'slope3'])
case('prelu_one_slope', lambda x, w: F.prelu(x, w), ['x234', 'slope1'])

# activations at the ends of the line, whose slopes there are numbers
inputs['ends'] = torch.tensor([-inf, -3.0, 0.5, 3.0, inf])
case('elu_ends', F.elu, ['ends'])
case('selu_ends', F.selu, ['ends'])
case('celu_ends', F.celu, ['ends'])
case('softplus_ends', F.softplus, ['ends'])
case('logsigmoid_ends', F.logsigmoid, ['ends'])
case('threshold_ends', lambda x: F.threshold(x, 0.1, 20.0), ['ends'])
case('hardswish_ends', F.hardswish, ['ends'])
# where the item is infinite the slopes, and the losses' square, are not
# what it is answered by, and leave its gradient a number
inputs['ends_up'] = torch.tensor([-3.0, -0.5, 0.5, 3.0, inf])
inputs['zeros5'] = torch.zeros(5)
case('prelu_ends', lambda x, w: F.prelu(x, w), ['ends_up', 'slope1'], 2)
case('smooth_l1_ends', lambda x, y: F.smooth_l1_loss(x, y, reduction='none', beta=2.0), ['ends', 'zeros5'], 2)
case('huber_ends', lambda x, y: F.huber_loss(x, y, reduction='none', delta=2.0), ['ends', 'zeros5'], 2)
# a NaN stays one, so a network that has broken shows it (its gradient is
# 0 or 1 in torch 2.8 by its place in the tensor, so the value is held)
inputs['holed'] = torch.tensor([-2.0, -0.5, float('nan'), 0.5, 2.0])
case('softshrink_nan', F.softshrink, ['holed'], 0)
case('hardshrink_nan', F.hardshrink, ['holed'], 0)
case('threshold_nan', lambda x: F.threshold(x, 0.1, 20.0), ['holed'], 0)
refusal('prelu_vector', 'F.prelu[math.ones[4], math.ones[4]]', 'prelu: 4 weights, and x [4] has 1 channels', lambda: F.prelu(torch.ones(4), torch.ones(4)))
refusal('prelu_channels', 'F.prelu[math.ones[2, 3, 4], math.ones[4]]', 'prelu: 4 weights, and x [2, 3, 4] has 3 channels', lambda: F.prelu(torch.ones(2, 3, 4), torch.ones(4)))
refusal('hardtanh_turned', 'F.hardtanh[math.ones[4], 1.0, -1.0]', 'hardtanh: min_val cannot be greater than max_val, and they are 1 and -1', lambda: F.hardtanh(torch.ones(4), 1.0, -1.0))
refusal('hardtanh_layer_of_one_value', 'nn.hardtanh[1.0, 1.0]', 'hardtanh: max_val is above min_val, and they are 1 and 1', lambda: nn.Hardtanh(1.0, 1.0))
refusal('celu_of_zero', 'F.celu[math.ones[4], 0.0]', 'celu: alpha cannot be 0', lambda: F.celu(torch.ones(4), 0.0))
refusal('softshrink_below', 'F.softshrink[math.ones[4], -1.0]', 'softshrink: lambda must be greater or equal to 0, but found to be -1', lambda: F.softshrink(torch.ones(4), -1.0))

# ids that are no row, and bilinear's rows of another batch or width
refusal('embedding_below', 'F.embedding[tensor[[1.0, -1.0]], math.ones[4, 2]]', 'embedding: an id is a whole number from 0 to 3, a row of the weight, and these run from -1 to 1', lambda: F.embedding(torch.tensor([1, -1]), torch.ones(4, 2)))
refusal('embedding_past', 'F.embedding[tensor[[1.0, 4.0]], math.ones[4, 2]]', 'embedding: an id is a whole number from 0 to 3', lambda: F.embedding(torch.tensor([1, 4]), torch.ones(4, 2)))
refusal('embedding_between', 'F.embedding[tensor[[1.5]], math.ones[4, 2]]', 'embedding: an id is a whole number from 0 to 3', lambda: F.embedding(torch.tensor([1.5]), torch.ones(4, 2)))
refusal('bilinear_batch', 'F.bilinear[math.ones[2, 3], math.ones[3, 4], math.ones[5, 3, 4]]', 'bilinear: x1 [2, 3] and x2 [3, 4] are not rows of 3 and of 4', lambda: F.bilinear(torch.ones(2, 3), torch.ones(3, 4), torch.ones(5, 3, 4)))
refusal('bilinear_width', 'F.bilinear[math.ones[4, 3], math.ones[2, 8], math.ones[5, 3, 4]]', 'bilinear: x1 [4, 3] and x2 [2, 8] are not rows of 3 and of 4', lambda: F.bilinear(torch.ones(4, 3), torch.ones(2, 8), torch.ones(5, 3, 4)))
given('x1_232', 2, 3, 2)
given('x2_233', 2, 3, 3)
given('wbil423', 4, 2, 3)
given('bbil4', 4)
case('bilinear_keeps_axes', lambda x1, x2, w, b: F.bilinear(x1, x2, w, b).sum(1), ['x1_232', 'x2_233', 'wbil423', 'bbil4'], 4)

# a vector that holds a number for each channel out, class or row of a
# weight, of another length: it would be spread over the answer
ones = torch.ones
refusal('conv1d_bias', 'F.conv1d[math.ones[1, 2, 4], math.ones[1, 2, 3], math.ones[3]]', 'conv1d: the bias is [3]: a number for each of 1 channels out, or one for all', lambda: F.conv1d(ones(1, 2, 4), ones(1, 2, 3), ones(3)))
refusal('conv2d_bias_same', "F.conv2d[math.ones[1, 1, 5, 3], math.ones[1, 1, 3, 2], math.ones[2], padding = 'same']", 'conv2d: the bias is [2]: a number for each of 1 channels out, or one for all', lambda: F.conv2d(ones(1, 1, 5, 3), ones(1, 1, 3, 2), ones(2), padding='same'))
refusal('conv3d_bias_axes', 'F.conv3d[math.ones[1, 1, 2, 2, 2], math.ones[2, 1, 1, 1, 1], math.ones[1, 2]]', 'conv3d: the bias is [1, 2]: a number for each of 2 channels out, or one for all', lambda: F.conv3d(ones(1, 1, 2, 2, 2), ones(2, 1, 1, 1, 1), ones(1, 2)))
refusal('conv_transpose1d_bias', 'F.conv_transpose1d[math.ones[1, 1, 2], math.ones[1, 1, 3], math.ones[3]]', 'conv_transpose1d: the bias is [3]: a number for each of 1 channels out, or one for all', lambda: F.conv_transpose1d(ones(1, 1, 2), ones(1, 1, 3), ones(3)))
refusal('conv1d_no_channels', 'F.conv1d[math.ones[1, 2, 6], math.ones[0, 2, 3]]', 'conv1d: 2 channels in and 0 out must each be 1 or more, and a multiple of groups=1', lambda: F.conv1d(ones(1, 2, 6), ones(0, 2, 3)))
refusal('conv_transpose1d_no_channels', 'F.conv_transpose1d[math.ones[1, 2, 6], math.ones[2, 0, 3]]', 'conv_transpose1d: 2 channels in and 0 out must each be 1 or more, and a multiple of groups=1', lambda: F.conv_transpose1d(ones(1, 2, 6), ones(2, 0, 3)))
refusal('bilinear_bias', 'F.bilinear[math.ones[2, 1], math.ones[2, 4], math.ones[1, 1, 4], math.ones[3]]', 'bilinear: the bias is [3]: a number for each of 1 outputs, or one for all', lambda: F.bilinear(ones(2, 1), ones(2, 4), ones(1, 1, 4), ones(3)))
refusal('layer_norm_bias', 'F.layer_norm[math.ones[5, 2, 5], [2, 5], math.ones[2, 5], math.ones[1, 5]]', 'layer_norm: the bias is [1, 5]: laid as the normalized shape [2, 5], or one number for all', lambda: F.layer_norm(ones(5, 2, 5), (2, 5), ones(2, 5), ones(1, 5)))
refusal('layer_norm_weight', 'F.layer_norm[math.ones[5, 2, 5], [2, 5], math.ones[5]]', 'layer_norm: the weight is [5]: laid as the normalized shape [2, 5], or one number for all', lambda: F.layer_norm(ones(5, 2, 5), (2, 5), ones(5)))
refusal('rms_norm_weight', 'F.rms_norm[math.ones[5, 2, 5], [2, 5], math.ones[2, 1]]', 'rms_norm: the weight is [2, 1]: laid as the normalized shape [2, 5], or one number for all', lambda: F.rms_norm(ones(5, 2, 5), (2, 5), ones(2, 1)))
refusal('nll_weight', 'F.nll_loss[math.ones[3, 1], math.zeros[3], math.ones[2]]', 'the weight is [2]: a number for each of 1 classes, or one for all', lambda: F.nll_loss(ones(3, 1), torch.zeros(3).long(), ones(2)))
refusal('cross_entropy_weight', 'F.cross_entropy[math.ones[3, 1], math.zeros[3], math.ones[3]]', 'the weight is [3]: a number for each of 1 classes, or one for all', lambda: F.cross_entropy(ones(3, 1), torch.zeros(3).long(), ones(3)))
refusal('multi_margin_weight', 'F.multi_margin_loss[math.ones[1, 1], math.zeros[1], weight = math.ones[2]]', 'the weight is [2]: a number for each of 1 classes, or one for all', lambda: F.multi_margin_loss(ones(1, 1), torch.zeros(1).long(), weight=ones(2)))
fits = 'and a state of %d takes %d rows in each'
refusal('rnn_tanh_cell_weights', 'F.rnn_tanh_cell[math.ones[2, 1], math.ones[2, 1], math.ones[2, 1], math.ones[1, 1]]', 'rnn_tanh_cell: the weights are [2, 1] and [1, 1], ' + fits % (1, 1), lambda: torch.rnn_tanh_cell(ones(2, 1), ones(2, 1), ones(2, 1), ones(1, 1)))
refusal('rnn_relu_cell_weights', 'F.rnn_relu_cell[math.ones[1, 1], math.ones[1, 2], math.ones[2, 1], math.ones[1, 2]]', 'rnn_relu_cell: the weights are [2, 1] and [1, 2], ' + fits % (2, 2), lambda: torch.rnn_relu_cell(ones(1, 1), ones(1, 2), ones(2, 1), ones(1, 2)))
refusal('gru_cell_weights', 'F.gru_cell[math.ones[3, 1], math.ones[3, 2], math.ones[8, 1], math.ones[6, 2]]', 'gru_cell: the weights are [8, 1] and [6, 2], ' + fits % (2, 6), lambda: torch.gru_cell(ones(3, 1), ones(3, 2), ones(8, 1), ones(6, 2)))
refusal('lstm_cell_weights', 'F.lstm_cell[math.ones[3, 1], math.ones[3, 1], math.ones[3, 1], math.ones[8, 1], math.ones[4, 1]]', 'lstm_cell: the weights are [8, 1] and [4, 1], ' + fits % (1, 4), lambda: torch.lstm_cell(ones(3, 1), (ones(3, 1), ones(3, 1)), ones(8, 1), ones(4, 1)))
refusal('rnn_tanh_cell_bias', 'F.rnn_tanh_cell[math.ones[1, 1], math.ones[1, 1], math.ones[1, 1], math.ones[1, 1], math.ones[2]]', 'rnn_tanh_cell: a bias is [2]: a number for each of 1 rows of its weight, or one for all', lambda: torch.rnn_tanh_cell(ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(2), ones(1)))
refusal('soft_margin_sizes', 'F.soft_margin_loss[math.ones[5, 1, 2], math.ones[5, 2, 2]]', 'soft_margin_loss: x is [5, 1, 2] and the target [5, 2, 2]', lambda: F.soft_margin_loss(ones(5, 1, 2), ones(5, 2, 2)))
refusal('smooth_l1_beta_nan', 'F.smooth_l1_loss[math.ones[2], math.zeros[2], beta = math.nan]', 'smooth_l1_loss: beta is NaN, not 0 or above', lambda: F.smooth_l1_loss(ones(2), torch.zeros(2), beta=float('nan')))
refusal('huber_delta_nan', 'F.huber_loss[math.ones[2], math.zeros[2], delta = math.nan]', 'huber_loss: delta is NaN, not above 0', lambda: F.huber_loss(ones(2), torch.zeros(2), delta=float('nan')))

# with ceil_mode, a last part window where the input is shorter than the
# window; without a stride's room for one, none
given('line3', 1, 2, 3)
given('plane23', 1, 1, 2, 3)
case('max_pool_part_window', lambda x: F.max_pool1d(x, 5, 3, ceil_mode=True), ['line3'])
case('avg_pool_part_window', lambda x: F.avg_pool1d(x, 5, 3, ceil_mode=True), ['line3'])
case('avg_pool2d_part_window', lambda x: F.avg_pool2d(x, (3, 4), 2, (1, 0), ceil_mode=True), ['plane23'])
case('lp_pool_part_window', lambda x: F.lp_pool1d(x, 2.0, 5, 3, True), ['line3'])
refusal('avg_pool3d_smaller', 'F.avg_pool3d[math.ones[1, 1, 3, 5, 3], [4, 1, 1], [3, 4, 3], ceil_mode = true]', 'avg_pool3d: the input [3, 5, 3] is smaller than the window [4, 1, 1]', lambda: F.avg_pool3d(torch.ones(1, 1, 3, 5, 3), (4, 1, 1), (3, 4, 3), ceil_mode=True))
refusal('avg_pool3d_smaller_padded', 'F.avg_pool3d[math.ones[1, 1, 3, 5, 2], 3, 2, 1]', 'avg_pool3d: the input [3, 5, 2] is smaller than the window [3, 3, 3]', lambda: F.avg_pool3d(torch.ones(1, 1, 3, 5, 2), 3, 2, 1))
refusal('lp_pool3d_smaller', 'F.lp_pool3d[math.ones[1, 1, 3, 5, 2], 2.0, 3, 2, true]', 'lp_pool3d: the input [3, 5, 2] is smaller than the window [3, 3, 3]', lambda: F.lp_pool3d(torch.ones(1, 1, 3, 5, 2), 2.0, 3, 2, True))
refusal('max_pool_no_window', 'F.max_pool1d[math.ones[1, 2, 3], 5, 2, ceil_mode = true]', 'max_pool1d: the window (5 taps, dilated 1) is larger than the input padded (3) along axis 0', lambda: F.max_pool1d(torch.ones(1, 2, 3), 5, 2, ceil_mode=True))

# a mean divided by a number below 0, a norm of no root, and a window padded
# by more than half its taps, which its dilation does not widen
given('plane44', 1, 1, 4, 4)
case('avg_pool2d_divided_below_zero', lambda x: F.avg_pool2d(x, 2, divisor_override=-3), ['plane44'])
refusal('lp_pool_of_zero', 'F.lp_pool1d[math.ones[1, 1, 6], 0, 2]', 'lp_pool1d: there is no 0-norm of a window: norm_type divides 1', lambda: F.lp_pool1d(torch.ones(1, 1, 6), 0, 2))
for d, laid, make in ((1, '1, 1, 9', lambda: F.max_pool1d(torch.ones(1, 1, 9), 3, 1, 2, 2)), (2, '1, 1, 9, 9', lambda: F.max_pool2d(torch.ones(1, 1, 9, 9), 3, 1, 2, 2))):
    refusal('max_pool%dd_padding_dilated' % d, 'F.max_pool%dd[math.ones[%s], 3, 1, 2, 2]' % (d, laid), 'max_pool%dd: pad should be from 0 to half of the kernel size, however it is dilated, but got pad=2 and kernel_size=3' % d, make)

# resamplings told two sizes, or none, or to align corners they do not read
row, shown = torch.ones(1, 2, 6), 'math.ones[1, 2, 6]'
refusal('interpolate_twice', 'F.interpolate[%s, 3, 2.0]' % shown, 'interpolate: only one of size or scale_factor should be defined', lambda: F.interpolate(row, 3, 2.0))
for mode in ('nearest', 'nearest-exact', 'area'):
    refusal('interpolate_corners_' + mode, "F.interpolate[%s, 3, mode = '%s', align_corners = true]" % (shown, mode), 'interpolate: align_corners goes with the modes linear, bilinear and trilinear, and the mode is ' + mode, lambda mode=mode: F.interpolate(row, 3, mode=mode, align_corners=True))
for mode in ('nearest', 'linear'):
    refusal('interpolate_to_nothing_' + mode, "F.interpolate[%s, scale_factor = 0.1, mode = '%s']" % (shown, mode), 'interpolate: input and output sizes should be greater than 0, but got input [6] and output [0]', lambda mode=mode: F.interpolate(row, scale_factor=0.1, mode=mode))

# windows of options that make none
line, taps, plane = torch.ones(1, 1, 6), torch.ones(1, 1, 3), torch.ones(1, 1, 5, 5)
got = ': kernel_size, stride and dilation are 1 or more, and got '
refusal('conv1d_stride', 'F.conv1d[math.ones[1, 1, 6], math.ones[1, 1, 3], stride = 0]', 'conv1d' + got + '3, 0 and 1', lambda: F.conv1d(line, taps, stride=0))
refusal('conv1d_dilation', 'F.conv1d[math.ones[1, 1, 6], math.ones[1, 1, 3], dilation = 0]', 'conv1d' + got + '3, 1 and 0', lambda: F.conv1d(line, taps, dilation=0))
refusal('conv2d_dilation_back', 'F.conv2d[math.ones[1, 1, 5, 5], math.ones[1, 1, 3, 3], dilation = [1, -1]]', 'conv2d' + got + '3, 1 and -1', lambda: F.conv2d(plane, torch.ones(1, 1, 3, 3), dilation=(1, -1)))
refusal('conv_transpose1d_stride', 'F.conv_transpose1d[math.ones[1, 1, 6], math.ones[1, 1, 3], stride = 0]', 'conv_transpose1d' + got + '3, 0 and 1', lambda: F.conv_transpose1d(line, taps, stride=0))
refusal('conv_transpose1d_dilation', 'F.conv_transpose1d[math.ones[1, 1, 6], math.ones[1, 1, 3], dilation = 0]', 'conv_transpose1d' + got + '3, 1 and 0', lambda: F.conv_transpose1d(line, taps, dilation=0))
refusal('conv_transpose1d_padding', 'F.conv_transpose1d[math.ones[1, 1, 6], math.ones[1, 1, 3], padding = -1]', 'conv_transpose1d: negative padding and output_padding are not supported', lambda: F.conv_transpose1d(line, taps, padding=-1))
refusal('conv_transpose2d_output_padding', 'F.conv_transpose2d[math.ones[1, 1, 5, 5], math.ones[1, 1, 3, 3], stride = 2, output_padding = -1]', 'conv_transpose2d: negative padding and output_padding are not supported', lambda: F.conv_transpose2d(plane, torch.ones(1, 1, 3, 3), stride=2, output_padding=-1))
refusal('unfold_stride', 'F.unfold[math.ones[1, 1, 5, 5], 2, stride = -1]', 'unfold' + got + '2, -1 and 1', lambda: F.unfold(plane, 2, stride=-1))
refusal('unfold_dilation', 'F.unfold[math.ones[1, 1, 5, 5], 2, dilation = 0]', 'unfold' + got + '2, 1 and 0', lambda: F.unfold(plane, 2, dilation=0))
refusal('unfold_padding', 'F.unfold[math.ones[1, 1, 5, 5], 2, padding = -1]', 'unfold: negative padding is not supported', lambda: F.unfold(plane, 2, padding=-1))
refusal('unfold_kernel', 'F.unfold[math.ones[1, 1, 5, 5], 0]', 'unfold' + got + '0, 1 and 1', lambda: F.unfold(plane, 0))
refusal('fold_padding', 'F.fold[math.ones[1, 4, 4], 5, 2, padding = -1]', 'fold: negative padding is not supported', lambda: F.fold(torch.ones(1, 4, 4), 5, 2, padding=-1))

rows = []
for name, fn, names, wrt, within in cases:
    leaves = [inputs[n].clone().requires_grad_(k < wrt) for k, n in enumerate(names)]
    rows.append([name, ' '.join(names + ['none'] * (4 - len(names))), wrt, repr(within), row_of(fn(*leaves), leaves[:wrt])])
written('expected/fn_cases.csv', ['case', 'inputs', 'wrt', 'within', 'row'], rows)
rows = []
for name, call, says, fn in refusals:
    try:
        answered = fn()
    except Exception as e:
        rows.append([name, call, says, ('%s: %s' % (type(e).__name__, e)).split('\n')[0]])
        continue
    raise SystemExit('%s: PyTorch answers %s' % (name, answered))
written('expected/fn_refusals.csv', ['case', 'call', 'says', 'pytorch'], rows)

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
print('torch %s: %d cases, %d refusals, %d layers, %d inputs' % (torch.__version__, len(cases), len(refusals), len(layers), len(inputs)))
