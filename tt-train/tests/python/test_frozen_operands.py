# SPDX-License-Identifier: Apache-2.0

"""An operand that does not keep its gradient costs no backward computation, and the other gradients stay the same."""

import itertools

import numpy as np
import pytest

import ttnn
import ttml

OPS = {
    "linear": (lambda x, w, b: ttml.ops.linear.linear(x, w, b), [(2, 1, 64, 96), (1, 1, 128, 96), (1, 1, 1, 128)]),
    "matmul": (lambda a, b: ttml.ops.matmul.matmul_op(a, b), [(2, 1, 64, 96), (1, 1, 96, 32)]),
    "matmul transposed": (
        lambda a, b: ttml.ops.matmul.matmul_op(a, b, transpose_a=True, transpose_b=True),
        [(1, 1, 96, 96), (1, 1, 32, 96)],
    ),
    "mul": (lambda a, b: ttml.ops.binary.mul(a, b), [(2, 1, 64, 96), (2, 1, 64, 96)]),
    "mul broadcast": (lambda a, b: ttml.ops.binary.mul(a, b), [(2, 1, 64, 96), (1, 1, 1, 96)]),
    "swiglu": (
        lambda x, w1, w2, w3: ttml.ops.swiglu.swiglu(x, w1, w2, w3),
        [(2, 1, 64, 96), (1, 1, 128, 96), (1, 1, 96, 128), (1, 1, 128, 96)],
    ),
}


def gradients(op, values, needed):
    tensors = [
        ttml.autograd.Tensor.from_numpy(v, layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16) for v in values
    ]
    for tensor, need in zip(tensors, needed):
        tensor.set_requires_grad(need)
    out = op(*tensors)
    ttml.ops.unary.mean(ttml.ops.binary.mul(out, out)).backward(False)
    result = [
        ttml.autograd.Tensor(t.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32) if t.is_grad_initialized() else None
        for t in tensors
    ]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


@pytest.mark.parametrize("name", list(OPS))
def test_frozen_operands(name):
    op, shapes = OPS[name]
    rng = np.random.default_rng(0)
    values = [rng.standard_normal(shape).astype(np.float32) for shape in shapes]
    everything = gradients(op, values, [True] * len(shapes))
    assert all(g is not None and np.abs(g).max() > 0 for g in everything)
    for needed in itertools.product([True, False], repeat=len(shapes)):
        if not any(needed):
            continue
        for need, got, want in zip(needed, gradients(op, values, needed), everything):
            if need:
                np.testing.assert_array_equal(got, want)
            else:
                assert got is None
