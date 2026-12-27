# SPDX-License-Identifier: Apache-2.0

"""A causal mask built on the host is known as such, and attention computes it in its causal mode."""

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml
from ttml.common.utils import build_causal_mask

S = 256


def tensor(a):
    return ttml.autograd.Tensor.from_numpy(a, layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16)


def other_masks():
    tril = build_causal_mask(S)
    one_off = tril.copy()
    one_off[0, 0, 5, 9] = 1
    return {
        "one element": one_off,
        "ones": np.ones_like(tril),
        "transposed": np.ascontiguousarray(np.swapaxes(tril, 2, 3)),
        "every second column": np.tril(np.ones((1, 1, S, 2 * S), np.float32))[..., ::2],
        "bfloat16": tril.astype(ml_dtypes.bfloat16),
        "two heads": np.tile(tril, (1, 2, 1, 1)),
        "not square": np.tril(np.ones((1, 1, S, S + 32), np.float32)),
    }


def test_causal_mask_is_known():
    assert tensor(build_causal_mask(S)).is_causal_mask()
    # The same values in a view with other strides
    assert tensor(np.swapaxes(np.triu(np.ones((1, 1, S, S), np.float32)), 2, 3)).is_causal_mask()


@pytest.mark.parametrize("name", list(other_masks()))
def test_other_masks_are_not(name):
    assert not tensor(other_masks()[name]).is_causal_mask()


def test_new_value_clears_the_mark():
    mask = tensor(build_causal_mask(S))
    mask.set_value(mask.get_value())
    assert not mask.is_causal_mask()


def attention(mask, inputs, is_causal=True):
    q, k, v, weights = (tensor(a) for a in inputs)
    for t in (q, k, v):
        t.set_requires_grad(True)
    out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, mask, is_causal=is_causal)
    ttml.ops.unary.mean(ttml.ops.binary.mul(out, weights)).backward(False)
    result = [out.to_numpy(ttnn.DataType.FLOAT32)]
    result += [ttml.autograd.Tensor(t.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32) for t in (q, k, v)]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


def test_attention_with_a_known_causal_mask():
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal((2, 4, S, 64)).astype(np.float32) for _ in range(4)]
    known = tensor(build_causal_mask(S))
    plain = tensor(build_causal_mask(S))
    plain.set_value(plain.get_value())
    fast, causal, masked = attention(known, inputs), attention(None, inputs), attention(plain, inputs)
    # The mask decides, not is_causal
    not_causal = attention(known, inputs, is_causal=False)
    for x, y, z, w in zip(fast, causal, masked, not_causal):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, w)
        assert np.linalg.norm(x - z) < 2e-2 * np.linalg.norm(z)
