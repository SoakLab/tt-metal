# SPDX-FileCopyrightText: © 2026 SoakLab
#
# SPDX-License-Identifier: Apache-2.0

"""Matmul configs ranked by the equation alone (ttnn.CONFIG.matmul_equation_config). Needs a Blackhole device."""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import assert_with_pcc

last_pick = ttnn.operations.matmul.matmul_model_last_pick
pytestmark = pytest.mark.skipif(not is_blackhole(), reason="the matmul config model covers Blackhole only")

SHAPES = [
    ((512, 512), (512, 512)),
    ((2048, 1024), (1024, 2048)),
    ((32, 4096), (4096, 1024)),
    ((4096, 64), (64, 4096)),
    ((64, 4096), (4096, 64)),
    ((1000, 330), (330, 777)),
    ((8, 4, 64, 256), (8, 4, 256, 96)),
    ((4, 256, 512), (512, 512)),
]


def error(out, expected):
    return ((ttnn.to_torch(out).double() - expected).abs().max() / expected.abs().max()).item()


def tensors(device, a_shape, b_shape, dtype):
    torch.manual_seed(0)
    a, b = torch.randn(a_shape), torch.randn(b_shape)
    ta, tb = (ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for x in (a, b))
    return ta, tb, ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double()


def test_on_by_default():
    assert ttnn.CONFIG.matmul_equation_config and not ttnn.CONFIG.matmul_model_config


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("a_shape, b_shape", SHAPES)
def test_as_exact_as_the_default(device, a_shape, b_shape, dtype):
    ta, tb, expected = tensors(device, a_shape, b_shape, dtype)
    with ttnn.manage_config("matmul_equation_config", False):
        default = error(ttnn.matmul(ta, tb), expected)
    chosen = error(ttnn.matmul(ta, tb), expected)
    assert last_pick().startswith(("model: ", "default: the model predicts")), last_pick()
    assert chosen <= 1.5 * default + 1e-3, f"{chosen} instead of {default}: {last_pick()}"


@pytest.mark.parametrize("activation", ["relu", "relu6", "gelu", "silu", "tanh", "sigmoid"])
@pytest.mark.parametrize("bias", [False, True])
def test_activation(device, activation, bias):
    ta, tb, expected = tensors(device, (512, 256), (256, 1024), ttnn.bfloat16)
    c = torch.randn(1, 1024).bfloat16()
    tc = ttnn.from_torch(c, layout=ttnn.TILE_LAYOUT, device=device) if bias else None
    with ttnn.manage_config("matmul_equation_config", False):
        default = ttnn.to_torch(ttnn.linear(ta, tb, bias=tc, activation=activation))
    chosen = ttnn.to_torch(ttnn.linear(ta, tb, bias=tc, activation=activation))
    assert_with_pcc(default.float(), chosen.float(), 0.9999)
    if bias:
        expected = expected + c.double()
    function = {"relu6": torch.nn.functional.relu6, "gelu": torch.nn.functional.gelu, "silu": torch.nn.functional.silu}
    assert_with_pcc(function.get(activation, getattr(torch, activation, None))(expected).float(), chosen.float(), 0.999)


def test_sharded_output_keeps_the_default(device):
    ta, tb, expected = tensors(device, (512, 512), (512, 512), ttnn.bfloat16)
    out = ttnn.matmul(ta, tb, memory_config=ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG)
    assert last_pick().startswith("default: "), last_pick()
    assert_with_pcc(expected.float(), ttnn.to_torch(out).float(), 0.999)
