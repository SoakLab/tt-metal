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


@pytest.mark.parametrize("seq_len", [1024, 9216])
def test_gradients_against_fp64(seq_len):
    rng = np.random.default_rng(2)
    q, k, v, g = (tensor(rng.standard_normal((1, 1, seq_len, 128)).astype(np.float32)) for _ in range(4))
    for t in (q, k, v):
        t.set_requires_grad(True)
    out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, None, is_causal=False)
    out.set_grad(g.get_value())
    out.backward(False)
    got = [ttml.autograd.Tensor(t.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0] for t in (q, k, v)]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    q, k, v, g = (t.to_numpy(ttnn.DataType.FLOAT32).astype(np.float64)[0, 0] for t in (q, k, v, g))
    scale = 1 / np.sqrt(128)
    weights = np.exp(q @ k.T * scale - (q @ k.T * scale).max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    grad_scores = weights * (g @ v.T - (g * (weights @ v)).sum(-1, keepdims=True))
    for name, a, b in zip("qkv", got, (grad_scores @ k * scale, grad_scores.T @ q * scale, weights.T @ g)):
        assert np.linalg.norm(a - b) < 4e-3 * np.linalg.norm(b), name


@pytest.mark.parametrize("pattern", ["padding", "random"])
def test_mask_against_fp64(pattern):
    """Four heads of 4096 tokens: the kernel that takes several rows of Q per pass over K and V"""
    rng = np.random.default_rng(3)
    seq_len = 4096
    q, k, v = (tensor(rng.standard_normal((1, 4, seq_len, 128)).astype(np.float32)) for _ in range(3))
    mask = np.ones((1, 1, seq_len, seq_len), np.float32)
    if pattern == "padding":
        mask[..., seq_len - 160 :] = 0
    else:
        mask = (rng.random(mask.shape) < 0.7).astype(np.float32)
        mask[..., 0] = 1
    out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, tensor(mask)).to_numpy(ttnn.DataType.FLOAT32)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    q, k, v = (t.to_numpy(ttnn.DataType.FLOAT32).astype(np.float64) for t in (q, k, v))
    rows = np.r_[0:64, seq_len - 64 : seq_len]
    scores = np.where(mask[:, :, rows] > 0, q[:, :, rows] @ np.swapaxes(k, -1, -2) / np.sqrt(128), -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    want = (weights / weights.sum(-1, keepdims=True)) @ v
    assert np.linalg.norm(out[:, :, rows] - want) < 4e-3 * np.linalg.norm(want)


@pytest.mark.parametrize("heads, tokens", [(1, 32), (3, 100), (2, 290), (7, 1000), (56, 153)])
def test_masked_gradients_against_fp64(heads, tokens):
    """Numbers of tile rows that the backward kernels, which take several rows per pass over K and V, cannot divide"""
    rng = np.random.default_rng(4)
    seq_len = -(-tokens // 32) * 32
    q, k, v, g = (rng.standard_normal((1, heads, seq_len, 128)).astype(np.float32) for _ in range(4))
    g[:, :, tokens:] = 0
    mask = np.ones((1, 1, seq_len, seq_len), np.float32)
    mask[..., tokens:] = 0
    q, k, v, g = (tensor(x) for x in (q, k, v, g))
    for t in (q, k, v):
        t.set_requires_grad(True)
    out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, tensor(mask), is_causal=False)
    out.set_grad(g.get_value())
    out.backward(False)
    got = [ttml.autograd.Tensor(t.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32) for t in (q, k, v)]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    q, k, v, g = (t.to_numpy(ttnn.DataType.FLOAT32).astype(np.float64)[:, :, :tokens] for t in (q, k, v, g))
    scale = 1 / np.sqrt(128)
    scores = q @ np.swapaxes(k, -1, -2) * scale
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    grad_scores = weights * (g @ np.swapaxes(v, -1, -2) - (g * (weights @ v)).sum(-1, keepdims=True))
    want = (grad_scores @ k * scale, np.swapaxes(grad_scores, -1, -2) @ q * scale, np.swapaxes(weights, -1, -2) @ g)
    for name, a, b in zip("qkv", got, want):
        assert np.linalg.norm(a[:, :, :tokens] - b) < 1e-2 * np.linalg.norm(b), name
        if name != "q":
            assert not a[:, :, tokens:].any(), name
