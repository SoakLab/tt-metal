# SPDX-FileCopyrightText: © 2026 SoakLab
#
# SPDX-License-Identifier: Apache-2.0

"""untilize, to_layout and reshape of tensors whose tiles are stored transposed (ttnn.Tile(..., transpose_tile=True))."""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal

pytestmark = pytest.mark.use_module_device

_DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.int32, ttnn.uint32, ttnn.uint16]


def _transposed(device, shape, dtype, padded=None):
    """A device tensor with transposed tiles, and the values it holds. With `padded` it has whole tiles of padding."""
    torch.manual_seed(0)
    full = padded or shape
    integer = dtype in (ttnn.int32, ttnn.uint32, ttnn.uint16)
    values = torch.randint(0, 60000, full, dtype=torch.int32) if integer else torch.randn(full)
    tile = ttnn.Tile((32, 32), transpose_tile=True)
    tensor = ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, tile=tile)
    if padded:
        tensor = ttnn.reshape(tensor, ttnn.Shape(shape), ttnn.Shape(padded))
    assert tensor.tile.transpose_of_faces
    return tensor, ttnn.to_torch(tensor)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [[64, 96], [2, 3, 50, 70], [2, 2, 1, 32, 64]])
@pytest.mark.parametrize("op", ["untilize", "to_layout"])
def test_untilize_transposed_tiles(device, dtype, shape, op):
    tensor, expected = _transposed(device, shape, dtype)
    device.clear_program_cache()
    out = ttnn.untilize(tensor) if op == "untilize" else ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)
    assert_equal(expected, ttnn.to_torch(out))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "shape, padded, new_shape",
    [
        ([64, 96], [64, 128], [64, 96]),
        ([64, 96], [96, 96], [64, 96]),
        ([64, 96], None, [32, 192]),
        ([2, 3, 64, 64], None, [6, 64, 64]),
        ([2, 3, 64, 64], None, [2, 192, 64]),
        ([50, 70], None, [70, 50]),
    ],
)
def test_reshape_transposed_tiles(device, dtype, shape, padded, new_shape):
    tensor, expected = _transposed(device, shape, dtype, padded)
    device.clear_program_cache()
    out = ttnn.to_torch(ttnn.reshape(tensor, ttnn.Shape(new_shape)))
    if dtype == ttnn.bfloat8_b:  # the shared exponents of normal tiles group other values
        assert torch.allclose(expected.reshape(new_shape), out, rtol=0, atol=2**-5)
    else:
        assert_equal(expected.reshape(new_shape), out)


def test_untilize_sharded_transposed_tiles_is_refused(device, expect_error):
    memory_config = ttnn.create_sharded_memory_config(
        (64, 64), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    tile = ttnn.Tile((32, 32), transpose_tile=True)
    tensor = ttnn.from_torch(
        torch.randn(64, 64), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=tile, memory_config=memory_config
    )
    with expect_error(RuntimeError, "transposed tiles"):
        ttnn.untilize(tensor)


_SHARDED = ttnn.create_sharded_memory_config(
    (32, 96), ttnn.CoreGrid(y=2, x=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
_SHARDED_WIDTH = ttnn.create_sharded_memory_config(
    (64, 32), ttnn.CoreGrid(y=1, x=3), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)


# These operations read every tile as a normal one: an error instead of wrong values.
@pytest.mark.parametrize(
    "op",
    [
        pytest.param(lambda t, n: ttnn.typecast(t, ttnn.float32), id="typecast"),
        pytest.param(lambda t, n: ttnn.clone(t), id="clone"),
        pytest.param(lambda t, n: ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG), id="copy"),
        pytest.param(lambda t, n: ttnn.to_memory_config(t, _SHARDED), id="interleaved_to_sharded"),
        pytest.param(lambda t, n: ttnn.concat([t, t], -1), id="concat"),
        pytest.param(lambda t, n: ttnn.concat([n, t], -1), id="concat_with_normal"),
        pytest.param(lambda t, n: ttnn.slice(t, [0, 0, 0, 0], [1, 1, 32, 64]), id="slice"),
        pytest.param(lambda t, n: ttnn.split(t, 32, -1), id="split"),
        pytest.param(lambda t, n: ttnn.transpose(t, -2, -1), id="transpose"),
        pytest.param(lambda t, n: ttnn.permute(t, (0, 2, 1, 3)), id="permute"),
        pytest.param(lambda t, n: ttnn.repeat(t, (1, 1, 2, 1)), id="repeat"),
        pytest.param(lambda t, n: ttnn.pad(t, [(0, 0), (0, 0), (0, 32), (0, 0)], 0.0), id="pad"),
        pytest.param(lambda t, n: ttnn.add(n, t), id="add"),
        pytest.param(lambda t, n: ttnn.multiply(t, 2.0), id="multiply_scalar"),
        pytest.param(lambda t, n: ttnn.relu(t), id="relu"),
        pytest.param(lambda t, n: ttnn.sum(t, -1), id="sum"),
        pytest.param(lambda t, n: ttnn.softmax(t, -1), id="softmax"),
        pytest.param(lambda t, n: ttnn.layer_norm(t), id="layer_norm"),
    ],
)
def test_operations_refuse_transposed_tiles(device, op, expect_error):
    tensor, _ = _transposed(device, [1, 1, 64, 96], ttnn.bfloat16)
    normal = ttnn.from_torch(torch.randn(1, 1, 64, 96), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    op(normal, normal)  # also with the program of normal tiles in the program cache
    with expect_error(RuntimeError, "transposed tiles"):
        op(tensor, normal)


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, _SHARDED_WIDTH], ids=["interleaved", "reshard"])
def test_moving_sharded_transposed_tiles_is_refused(device, memory_config, expect_error):
    tile = ttnn.Tile((32, 32), transpose_tile=True)
    values = torch.randn(1, 1, 64, 96)
    tensor = ttnn.from_torch(
        values, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=tile, memory_config=_SHARDED
    )
    assert_equal(values.bfloat16(), ttnn.to_torch(tensor).bfloat16())
    with expect_error(RuntimeError, "transposed tiles"):
        ttnn.to_memory_config(tensor, memory_config)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_host_round_trip_of_transposed_tiles(device, dtype):
    """Creating a tensor with transposed tiles and reading it back runs no operation that reads them as normal."""
    values = torch.randn(1, 1, 64, 96)
    tile = ttnn.Tile((32, 32), transpose_tile=True)
    tensor = ttnn.from_torch(values, dtype, layout=ttnn.TILE_LAYOUT, device=device, tile=tile)
    atol = {ttnn.bfloat16: 2**-6, ttnn.float32: 0, ttnn.bfloat8_b: 2**-5, ttnn.bfloat4_b: 0.6}[dtype]
    assert torch.allclose(values, ttnn.to_torch(tensor).float(), rtol=0, atol=atol)
