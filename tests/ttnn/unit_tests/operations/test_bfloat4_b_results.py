# SPDX-FileCopyrightText: © 2026 SoakLab
#
# SPDX-License-Identifier: Apache-2.0

"""Results in BFLOAT4_B are rounded, not cut off: about as exact as the exact result that the host converts."""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import is_blackhole

BFP4 = ttnn.bfloat4_b


def tile(device, x, dtype=ttnn.bfloat16):
    return ttnn.from_torch(x, dtype, layout=ttnn.TILE_LAYOUT, device=device)


def exact(t):
    return ttnn.to_torch(t).double()


def check(out, expected):
    assert out.dtype == BFP4
    host = exact(ttnn.from_torch(expected.float(), BFP4, layout=ttnn.TILE_LAYOUT))
    out = exact(out)
    size, host_size = (x.abs().sum() / expected.abs().sum() for x in (out, host))
    error, host_error = ((x - expected).norm() / expected.norm() for x in (out, host))
    assert abs(size - host_size) < 0.01, f"{size:.3f} times as large as it should be"
    assert error < 1.25 * host_error + 1e-3, f"error {error:.3f}, on the host {host_error:.3f}"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.mark.skipif(not is_blackhole(), reason="the matmul kernels round on Blackhole only")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("activation", [None, "relu", "gelu", "silu"])
def test_linear(device, activation, bias):
    a, b, c = (tile(device, torch.randn(shape)) for shape in ((512, 256), (256, 1024), (1, 1024)))
    expected = exact(a) @ exact(b) + (exact(c) if bias else 0)
    if activation:
        expected = getattr(torch.nn.functional, activation)(expected)
    check(ttnn.linear(a, b, bias=c if bias else None, activation=activation, dtype=BFP4), expected)


@pytest.mark.skipif(not is_blackhole(), reason="the matmul kernels round on Blackhole only")
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        ((32, 32), (32, 32)),
        ((32, 1024), (1024, 4096)),
        ((2048, 1024), (1024, 64)),
        ((4, 64, 96), (4, 96, 64)),
    ],
)
def test_matmul(device, a_shape, b_shape):
    a, b = tile(device, torch.rand(a_shape)), tile(device, torch.rand(b_shape))
    check(ttnn.matmul(a, b, dtype=BFP4), exact(a) @ exact(b))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, BFP4])
@pytest.mark.parametrize("name", ["add", "subtract", "multiply"])
def test_binary(device, name, dtype):
    a, b = (tile(device, torch.randn(256, 512), dtype) for _ in range(2))
    expected = {"add": torch.add, "subtract": torch.subtract, "multiply": torch.multiply}[name](exact(a), exact(b))
    check(getattr(ttnn, name)(a, b, dtype=BFP4), expected)


@pytest.mark.parametrize("name", ["exp", "sigmoid", "relu", "neg"])
def test_unary(device, name):
    a = tile(device, torch.randn(256, 512), BFP4)
    check(getattr(ttnn, name)(a), getattr(torch, name)(exact(a)))
