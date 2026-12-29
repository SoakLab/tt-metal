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


def relative_error(out, expected):
    return ((ttnn.to_torch(out).double() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("dtype, fidelity, room", [(ttnn.bfloat16, "HiFi2", 1.0), (ttnn.bfloat8_b, "LoFi", 1.15)])
@pytest.mark.parametrize("a_shape, b_shape", SHAPES + [((1024, 4096), (4096, 1024)), ((256, 8192), (8192, 256))])
def test_not_less_exact_than_before(device, a_shape, b_shape, dtype, fidelity, room):
    """Against the config and the 16-bit sums that ttnn takes without this choice, and when the caller asks for them."""
    ta, tb, expected = tensors(device, a_shape, b_shape, dtype)
    sums_of_16_bits = ttnn.WormholeComputeKernelConfig(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity), fp32_dest_acc_en=False, packer_l1_acc=True
    )
    with ttnn.manage_config("matmul_equation_config", False):
        before = relative_error(ttnn.matmul(ta, tb, compute_kernel_config=sums_of_16_bits), expected)
    for asked_for in (None, sums_of_16_bits):
        now = relative_error(ttnn.matmul(ta, tb, compute_kernel_config=asked_for), expected)
        assert now <= room * before, f"{now} instead of {before}: {last_pick()}"


LOFI = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, packer_l1_acc=True
)


@pytest.mark.parametrize("m, k, n", [(32, 4096, 4096), (32, 8192, 2048), (128, 4096, 4096), (256, 2048, 2048)])
def test_bfloat8_b_is_more_exact_where_it_costs_no_time(device, m, k, n):
    """The cores wait for the memory: HiFi2 with 32-bit sums, unless the caller asks for something else."""
    ta, tb, expected = tensors(device, (m, k), (k, n), ttnn.bfloat8_b)
    chosen = relative_error(ttnn.matmul(ta, tb), expected)
    assert "HiFi2 and 32-bit sums" in last_pick(), last_pick()
    asked_for = relative_error(ttnn.matmul(ta, tb, compute_kernel_config=LOFI), expected)
    assert "32-bit sums" not in last_pick(), last_pick()
    assert chosen < 0.01 < asked_for, f"{chosen}, and {asked_for} with LoFi"
    again = relative_error(ttnn.matmul(ta, tb), expected)
    assert again == chosen and "HiFi2 and 32-bit sums" in last_pick(), last_pick()


@pytest.mark.parametrize("m, k, n, sums", [(2048, 2048, 2048, "with 32-bit sums"), (1536, 3072, 1536, "")])
def test_bfloat8_b_keeps_lofi_where_the_cores_are_busy(device, m, k, n, sums):
    ta, tb, expected = tensors(device, (m, k), (k, n), ttnn.bfloat8_b)
    chosen = relative_error(ttnn.matmul(ta, tb), expected)
    assert "HiFi2" not in last_pick() and ("32-bit sums" in last_pick()) == bool(sums), last_pick()
    assert chosen < 0.02


@pytest.mark.parametrize("m, k, n", [(256, 4096, 4096), (4096, 4096, 4096)])
def test_bfloat4_b_input_is_summed_in_32_bits(device, m, k, n):
    """LoFi leaves out no bits of a bfloat4_b second input, so the sums decide the error."""
    torch.manual_seed(0)
    ta = ttnn.from_torch(torch.randn(m, k), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(torch.randn(k, n), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.matmul(ta, tb, dtype=ttnn.bfloat8_b)
    assert "with 32-bit sums" in last_pick(), last_pick()
    assert relative_error(out, ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()) < 0.01


@pytest.mark.parametrize("b_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("activation", [None, "gelu"])
def test_bfloat8_b_sums_with_bias_and_activation(device, b_dtype, activation):
    torch.manual_seed(0)
    a, b, c = torch.randn(256, 2048), torch.randn(2048, 1024), 40 * torch.randn(1, 1024)
    ta, tc = (ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device) for x in (a, c))
    tb = ttnn.from_torch(b, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double() + ttnn.to_torch(tc).double()
    if activation:
        expected = torch.nn.functional.gelu(expected)
    with ttnn.manage_config("matmul_equation_config", False):
        before = relative_error(ttnn.linear(ta, tb, bias=tc, activation=activation), expected)
    now = relative_error(ttnn.linear(ta, tb, bias=tc, activation=activation), expected)
    assert now <= 1.15 * before, f"{now} instead of {before}: {last_pick()}"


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


@pytest.mark.parametrize("a_shape, n, by_batch", [((32, 64, 2048), 160, True), ((32, 32, 256), 2048, False)])
def test_wide_outputs_are_not_split_by_batch(device, a_shape, n, by_batch):
    ta, tb, expected = tensors(device, a_shape, (a_shape[0], a_shape[2], n), ttnn.bfloat16)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = ttnn.matmul(ta, tb)
    finally:
        captured = ttnn.graph.end_graph_capture()
    made = [n["params"].get("program_factory_type") for n in captured if n["node_type"] == "function_start"]
    assert ("ttnn::prim::MatmulMultiCoreReuseOptimizedProgramFactory" in made) == by_batch, made
    assert relative_error(out, expected) < 6e-3
