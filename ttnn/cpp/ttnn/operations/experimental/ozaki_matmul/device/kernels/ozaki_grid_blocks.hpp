// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "experimental/kernel_args.h"

// GRID_MCAST == 1: a rectangle of `grid_rows` x `grid_cols` cores works on that many neighboring output blocks at a
// time. The cores of a grid row need the same row segments of A, those of a grid column the same K-blocks of B. They
// take turns: each core reads and slices the segment (K-block) of its own turn and multicasts the slices to the others.
// All cores slice at the beginning of every `grid_cols` (`grid_rows`) turns, each for its own turn.

// The flattened block of the `step`-th step of the core whose first block is `first_block`.
inline uint32_t grid_block_idx(uint32_t first_block, uint32_t step) {
    constexpr uint32_t n_blocks = get_arg(args::n_blocks);
    constexpr uint32_t blocks_per_batch = get_arg(args::m_blocks) * n_blocks;
    constexpr uint32_t grid_rows = get_arg(args::grid_rows);
    constexpr uint32_t grid_cols = get_arg(args::grid_cols);
    constexpr uint32_t n_steps = n_blocks / grid_cols;
    constexpr uint32_t steps_per_batch = (get_arg(args::m_blocks) / grid_rows) * n_steps;

    const uint32_t batch_idx = step / steps_per_batch;
    const uint32_t step_in_batch = step - batch_idx * steps_per_batch;
    const uint32_t m_step = step_in_batch / n_steps;
    const uint32_t n_step = step_in_batch - m_step * n_steps;
    return first_block + batch_idx * blocks_per_batch + m_step * grid_rows * n_blocks + n_step * grid_cols;
}

// The K tiles of K-block `k_iter`; all but the last have k_block_max_tiles.
inline uint32_t grid_k_block_tiles(uint32_t k_iter) {
    constexpr uint32_t k_tiles_total = get_arg(args::k_tiles_total);
    constexpr uint32_t k_block_max_tiles = get_arg(args::k_block_max_tiles);
    const uint32_t left = k_tiles_total - k_iter * k_block_max_tiles;
    return left < k_block_max_tiles ? left : k_block_max_tiles;
}

inline constexpr uint32_t kGridKIters =
    (get_arg(args::k_tiles_total) + get_arg(args::k_block_max_tiles) - 1u) / get_arg(args::k_block_max_tiles);
