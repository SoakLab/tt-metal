// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ozaki_matmul_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct StreamingGridPlan {
    bool feasible = false;
    uint32_t m_blocks = 1;
    uint32_t n_blocks = 1;
    uint32_t m_block_tiles = 1;
    uint32_t n_block_tiles = 1;
    uint32_t k_block_tiles = 1;
    uint32_t k_splits = 1;
    bool needs_k_accumulation = false;
    bool use_direct_l1_acc = false;
    bool use_dual_noc_a = false;
    // Not 0: a rectangle of this many cores works on neighboring output blocks at the same time. The cores of a grid
    // row take turns to read and slice A for the whole row, those of a grid column to do so with B, and multicast the
    // slices. Then m_blocks and n_blocks are multiples of these, and k_splits is 1.
    uint32_t grid_rows = 0;
    uint32_t grid_cols = 0;
};

StreamingGridPlan plan_streaming_grid(
    uint32_t total_batches,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_single_row,
    bool has_gelu,
    bool has_residual,
    bool inline_slice_b,
    const CoreRangeSet& worker_core_grid,
    uint64_t l1_budget_bytes);

struct OzakiMatmulStreamingProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const OzakiMatmulParams& operation_attributes, const OzakiMatmulInputs& tensor_args, Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
