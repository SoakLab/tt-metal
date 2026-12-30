# SPDX-FileCopyrightText: © 2026 SoakLab

# SPDX-License-Identifier: Apache-2.0

"""Attention in one pass of the multipliers (LoFi), and the block-sparse ring attention on one device."""

import pytest
import torch

import ttnn

HEADS, DIM, BLOCK = 14, 128, 64
one_device = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


def inputs(rows, seed=1):
    """Q, K and V whose neighbouring rows resemble each other, as in a video."""
    torch.manual_seed(seed)
    group = torch.randint(0, 8, ((rows + 255) // 256,)).repeat_interleave(256)[:rows]
    keys, values = torch.randn(8, DIM), torch.randn(8, DIM)
    make = lambda base, noise: (base[group] + noise * torch.randn(HEADS, rows, DIM)).bfloat16()
    return make(keys, 0.75), make(keys, 0.75), make(values, 0.5)


def reference(q, k, v, keep=None):
    scores = q.double() @ k.double().transpose(1, 2) * DIM**-0.5
    if keep is not None:
        rows = q.shape[1]
        scores = scores.masked_fill(
            ~keep.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)[:, :rows, :rows], float("-inf")
        )
    return torch.softmax(scores, -1) @ v.double()


def error(out, want):
    out = ttnn.to_torch(out)[0, : want.shape[0]].double()
    return ((out - want).norm() / want.norm()).item()


def on_card(x, dtype, device):
    return ttnn.from_torch(x[None], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def compute(device, fidelity):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=False
    )


# 672 rows: with chunks of 512 the last one has 5 tiles. Q K^T then has subblocks 1 tile wide and P V 4 tiles, and LoFi
# needs different instructions for the two. The core waited forever when P V repeated those of Q K^T.
@one_device
@pytest.mark.parametrize("rows", [672, 1024, 2272], ids=["last_5_tiles", "whole", "last_7_tiles"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
def test_sdpa_lofi(mesh_device, rows, dtype):
    q, k, v = inputs(rows)
    out = ttnn.transformer.scaled_dot_product_attention(
        *(on_card(x, dtype, mesh_device) for x in (q, k, v)),
        is_causal=False,
        program_config=ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
            q_chunk_size=256,
            k_chunk_size=512,
            exp_approx_mode=False,
        ),
        compute_kernel_config=compute(mesh_device, ttnn.MathFidelity.LoFi),
    )
    assert error(out, reference(q, k, v)) < 0.05


@one_device
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi], ids=["hifi2", "lofi"])
@pytest.mark.parametrize("density", [1.0, 0.3], ids=["all_blocks", "some_blocks"])
@pytest.mark.parametrize("rows, k_chunk", [(1024, 256), (2272, 256), (8352, 64)], ids=["4", "9", "131_pieces"])
def test_sparse_ring_sdpa_one_device(mesh_device, rows, k_chunk, density, fidelity):
    if mesh_device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("written for Blackhole")
    grid = mesh_device.compute_with_storage_grid_size()
    dtype = ttnn.bfloat8_b if fidelity == ttnn.MathFidelity.LoFi else ttnn.bfloat16
    q, k, v = inputs(rows)
    blocks = -(-rows // BLOCK)
    keep = torch.rand(HEADS, blocks, blocks) < density
    keep |= torch.eye(blocks, dtype=torch.bool)
    width = -(-blocks // 32) * 32
    mask = torch.zeros(1, HEADS, width, width, dtype=torch.int32)
    mask[0, :, :blocks, :blocks] = keep
    every = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    tq, tk, tv = on_card(q, ttnn.bfloat16, mesh_device), on_card(k, dtype, mesh_device), on_card(v, dtype, mesh_device)
    tmask = ttnn.from_torch(mask, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device)
    semaphores = [ttnn.create_global_semaphore(mesh_device, every, 0) for _ in range(2)]
    heads = HEADS if rows < 4096 else 2  # compared with the host
    want = reference(q[:heads], k[:heads], v[:heads], keep[:heads])
    # One device gathers nothing: a tile row is enough for the gathered buffers. The second call reuses the program.
    for spare_rows in (32, 32, rows):
        spare = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, HEADS, spare_rows, DIM)), dtype, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(2)
        ]
        out = ttnn.transformer.sparse_ring_sdpa(
            tq,
            tk,
            tv,
            tmask,
            None,
            None,
            persistent_output_buffer_k=spare[0],
            persistent_output_buffer_v=spare[1],
            logical_n=rows,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=grid, q_chunk_size=BLOCK, k_chunk_size=k_chunk, exp_approx_mode=False
            ),
            compute_kernel_config=compute(mesh_device, fidelity),
            dim=2,
            multi_device_global_semaphore=semaphores,
            num_links=1,
            cluster_axis=0,
            mesh_device=mesh_device,
            topology=ttnn.Topology.Linear,
            ccl_core_grid_offset=(grid.x, 0),
            use_column_major_ccl=True,
            block_size=BLOCK,
        )
        assert error(out, want) < (0.06 if fidelity == ttnn.MathFidelity.LoFi else 0.03)
