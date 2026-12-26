# SPDX-License-Identifier: Apache-2.0

"""The fused attention stays as precise over long sequences as over short ones: its running sums are rescaled after
every K chunk, and an error made there adds up over the chunks."""

import numpy as np
import pytest

import ttnn
import ttml


def tensor(a):
    return ttml.autograd.Tensor.from_numpy(a, layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16)


def attention(q, k, v):
    out = ttml.ops.attention.scaled_dot_product_attention(tensor(q), tensor(k), tensor(v), None, is_causal=False)
    result = out.to_numpy(ttnn.DataType.FLOAT32)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


@pytest.mark.parametrize("seq_len", [1024, 4096, 9216])
def test_uniform_values(seq_len):
    """With every value 1 the output is 1 exactly: the sum of P V and the sum of P must agree."""
    rng = np.random.default_rng(0)
    q, k = (rng.standard_normal((1, 2, seq_len, 128)).astype(np.float32) for _ in range(2))
    out = attention(q, k, np.ones_like(q))
    np.testing.assert_array_equal(out, np.ones_like(out))


@pytest.mark.parametrize("seq_len", [1024, 9216])
@pytest.mark.parametrize("query_scale", [1.0, 4.0])
def test_against_fp64(seq_len, query_scale):
    rng = np.random.default_rng(1)
    q, k, v = (rng.standard_normal((1, 2, seq_len, 128)).astype(np.float32) for _ in range(3))
    q *= query_scale
    q, k, v = (tensor(x).to_numpy(ttnn.DataType.FLOAT32).astype(np.float64) for x in (q, k, v))  # as the card has them
    rows = np.r_[0:64, seq_len - 64 : seq_len]
    scores = q[:, :, rows] @ np.swapaxes(k, -1, -2) / np.sqrt(128)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    want = (weights / weights.sum(-1, keepdims=True)) @ v
    got = attention(q.astype(np.float32), k.astype(np.float32), v.astype(np.float32))[:, :, rows]
    assert np.linalg.norm(got - want) < 4e-3 * np.linalg.norm(want)
