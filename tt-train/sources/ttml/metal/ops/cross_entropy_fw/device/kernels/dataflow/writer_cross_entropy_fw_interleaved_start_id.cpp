// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    uint32_t output_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    constexpr uint32_t cb_output_idx = tt::CBIndex::c_11;

    constexpr uint32_t block_size = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);  // number of tiles in inner dimension

    constexpr uint32_t onetile = 1U;

    const uint32_t tile_bytes = get_tile_size(cb_output_idx);
    constexpr auto output_args = TensorAccessorArgs<2>();
    const auto output_addr_generator = TensorAccessor(output_args, output_addr);
#ifdef SAVE_ROW_STATS
    constexpr uint32_t cb_row_max_idx = tt::CBIndex::c_13;
    constexpr uint32_t cb_row_recip_sum_idx = tt::CBIndex::c_14;
    const uint32_t row_max_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t row_recip_sum_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    constexpr auto row_max_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr auto row_recip_sum_args = TensorAccessorArgs<row_max_args.next_compile_time_args_offset()>();
    const auto row_max_addr_generator = TensorAccessor(row_max_args, row_max_addr);
    const auto row_recip_sum_addr_generator = TensorAccessor(row_recip_sum_args, row_recip_sum_addr);
    const uint32_t row_max_tile_bytes = get_tile_size(cb_row_max_idx);
    const uint32_t row_recip_sum_tile_bytes = get_tile_size(cb_row_recip_sum_idx);
#endif

    uint32_t end_row = start_row + num_rows_to_process;

    for (uint32_t r = start_row; r < end_row; r++) {
        write_tiles_by_row(cb_output_idx, output_addr_generator, r, onetile, tile_bytes, onetile);
#ifdef SAVE_ROW_STATS
        write_tiles_by_row(cb_row_max_idx, row_max_addr_generator, r, onetile, row_max_tile_bytes, onetile);
        write_tiles_by_row(
            cb_row_recip_sum_idx, row_recip_sum_addr_generator, r, onetile, row_recip_sum_tile_bytes, onetile);
#endif
    }
}
