// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader kernel (NCRISC / NOC0) of a rectangle of cores that shares its reads (see ozaki_grid_blocks.hpp): brings the
// slices of B into `weight_slices`, one K-block per turn. In its own turn a core multicasts the slices in `weight_cut`
// down its grid column. The compute kernel cuts them from `weight_raw` (INLINE_SLICE_B == 1), or this kernel reads them
// from DRAM. The reads for the next own turn run while the other cores have theirs.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ozaki_k_padding.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args_metal2.hpp"
#include "../ozaki_grid_blocks.hpp"

void kernel_main() {
    const uint32_t block_start = get_arg(args::block_start);
    const uint32_t num_blocks = get_arg(args::num_blocks);

    constexpr uint32_t k_tiles_total = get_arg(args::k_tiles_total);
    constexpr uint32_t n_tiles_total = get_arg(args::n_tiles_total);
    constexpr uint32_t k_block_max_tiles = get_arg(args::k_block_max_tiles);
    constexpr uint32_t n_block_max_tiles = get_arg(args::n_block_max_tiles);
    constexpr uint32_t num_slices_b = get_arg(args::num_slices_b);
    constexpr uint32_t n_blocks = get_arg(args::n_blocks);
    constexpr uint32_t blocks_per_batch = get_arg(args::m_blocks) * n_blocks;
    constexpr uint32_t grid_rows = get_arg(args::grid_rows);
    constexpr uint32_t k_tail = get_arg(args::k_tail);

    constexpr uint32_t kWeightSlotTiles = num_slices_b * k_block_max_tiles * n_block_max_tiles;
#if INLINE_SLICE_B
    constexpr uint32_t kReadSlotTiles = k_block_max_tiles * n_block_max_tiles;
    constexpr uint32_t kReadSlices = 1u;
#else
    constexpr uint32_t kReadSlotTiles = kWeightSlotTiles;
    constexpr uint32_t kReadSlices = num_slices_b;
    (void)k_tail;
#endif

    const auto weight_accessor = TensorAccessor(tensor::weight);
    Noc noc;
    DataflowBuffer weight_slices_cb(dfb::weight_slices);
    DataflowBuffer weight_cut_cb(dfb::weight_cut);
#if INLINE_SLICE_B
    DataflowBuffer read_cb(dfb::weight_raw);
#else
    DataflowBuffer& read_cb = weight_cut_cb;
#endif
    const uint32_t read_tile_bytes = read_cb.get_entry_size();
    const uint32_t slice_tile_bytes = weight_slices_cb.get_entry_size();

    constexpr auto weight_mcast = MCAST_ARGS(weight_mcast);
    auto weight_sender = weight_mcast.sender(noc);
    auto weight_receiver = weight_mcast.receiver(noc);

    const uint32_t grid_row = block_start / n_blocks;
    for (uint32_t step = 0; step < num_blocks; ++step) {
        const uint32_t block_idx = grid_block_idx(block_start, step);
        const uint32_t batch_idx = block_idx / blocks_per_batch;
        const uint32_t n_block_idx = (block_idx - batch_idx * blocks_per_batch) % n_blocks;

        constexpr uint32_t n_base = n_tiles_total / n_blocks;
        constexpr uint32_t n_extra = n_tiles_total % n_blocks;
        const uint32_t block_n_tiles = n_base + (n_block_idx < n_extra ? 1u : 0u);
        const uint32_t n_tile_start = n_block_idx * n_base + (n_block_idx < n_extra ? n_block_idx : n_extra);

        // Decompose the flattened output `batch_idx` into 4D coordinates to apply the broadcast strides of B.
        constexpr uint32_t out_batch_dim_1 = get_arg(args::out_batch_dim_1);
        constexpr uint32_t out_batch_dim_2 = get_arg(args::out_batch_dim_2);
        constexpr uint32_t out_batch_dim_3 = get_arg(args::out_batch_dim_3);
        uint32_t rem_batch = batch_idx;
        const uint32_t batch_coord_3 = rem_batch % out_batch_dim_3;
        rem_batch /= out_batch_dim_3;
        const uint32_t batch_coord_2 = rem_batch % out_batch_dim_2;
        rem_batch /= out_batch_dim_2;
        const uint32_t weight_batch_idx = (rem_batch / out_batch_dim_1) * get_arg(args::b_batch_stride_0) +
                                          (rem_batch % out_batch_dim_1) * get_arg(args::b_batch_stride_1) +
                                          batch_coord_2 * get_arg(args::b_batch_stride_2) +
                                          batch_coord_3 * get_arg(args::b_batch_stride_3);
        const uint32_t weight_batch_base = weight_batch_idx * kReadSlices * k_tiles_total * n_tiles_total;

        const auto start_reading = [&](uint32_t k_iter) {
            const uint32_t k_tile_start = k_iter * k_block_max_tiles;
            const uint32_t k_block_tiles = grid_k_block_tiles(k_iter);
            read_cb.reserve_back(kReadSlotTiles);
            uint32_t offset_bytes = 0;
            for (uint32_t slice_idx = 0; slice_idx < kReadSlices; ++slice_idx) {
                for (uint32_t k_tile = k_tile_start; k_tile < k_tile_start + k_block_tiles; ++k_tile) {
                    for (uint32_t n_tile = n_tile_start; n_tile < n_tile_start + block_n_tiles; ++n_tile) {
#if INLINE_SLICE_B && TRANSPOSE_B
                        const uint32_t page_id = weight_batch_base + n_tile * k_tiles_total + k_tile;
#else
                        const uint32_t page_id =
                            weight_batch_base + (slice_idx * k_tiles_total + k_tile) * n_tiles_total + n_tile;
#endif
                        noc.async_read(
                            weight_accessor,
                            read_cb,
                            read_tile_bytes,
                            {.page_id = page_id},
                            {.offset_bytes = offset_bytes});
                        offset_bytes += read_tile_bytes;
                    }
                }
            }
        };
        const auto finish_reading = [&](uint32_t k_iter) {
            noc.async_read_barrier();
#if INLINE_SLICE_B
            if constexpr (k_tail != 0u) {
                if (k_iter + 1u == kGridKIters) {
                    const uint32_t last_row_addr =
                        read_cb.get_write_ptr() + (grid_k_block_tiles(k_iter) - 1u) * block_n_tiles * read_tile_bytes;
                    for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                        zero_fp32_tile_k_padding<TRANSPOSE_B != 0>(
                            last_row_addr + col_offset * read_tile_bytes, k_tail);
                    }
                }
            }
#else
            (void)k_iter;
#endif
            read_cb.push_back(kReadSlotTiles);
        };

        if (grid_row < kGridKIters) {
            start_reading(grid_row);
        }
        for (uint32_t k_iter = 0; k_iter < kGridKIters; ++k_iter) {
            const uint32_t turn = k_iter % grid_rows;
            if (turn == 0 && k_iter + grid_row < kGridKIters) {
                finish_reading(k_iter + grid_row);
            }
            weight_slices_cb.reserve_back(kWeightSlotTiles);
            if (turn == grid_row) {
                weight_cut_cb.wait_front(kWeightSlotTiles);
                weight_sender.send(
                    weight_cut_cb.get_read_ptr(),
                    weight_slices_cb.get_write_ptr(),
                    num_slices_b * grid_k_block_tiles(k_iter) * block_n_tiles * slice_tile_bytes);
                weight_cut_cb.pop_front(kWeightSlotTiles);
                if (k_iter + grid_rows < kGridKIters) {
                    start_reading(k_iter + grid_rows);
                }
            } else {
                weight_receiver.receive(k_iter);
            }
            weight_slices_cb.push_back(kWeightSlotTiles);
        }
    }
    noc.async_write_barrier();
}
