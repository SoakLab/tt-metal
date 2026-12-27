// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <hostdevcommon/kernel_structs.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

// n rows of `width` tiles into a slot of ROWS_PER_PASS rows, stored column by column: tile (row r, column c) at
// c * ROWS_PER_PASS + r. The compute kernel multiplies one query row with several key rows in one matmul block, which
// takes the tiles of its second operand from adjacent places.
template <typename AddrGen>
inline void read_rows(uint32_t cb, const AddrGen& gen, uint32_t first_tile, uint32_t n, uint32_t width, uint32_t bytes) {
    cb_reserve_back(cb, ROWS_PER_PASS * width);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < width; ++c) {
            noc_async_read_page(first_tile + r * width + c, gen, base + (c * ROWS_PER_PASS + r) * bytes);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, ROWS_PER_PASS * width);
}

inline uint32_t rows_in_pass(uint32_t global_row, uint32_t rows_left, uint32_t Ht) {
    uint32_t n = Ht - global_row % Ht;
    n = n < rows_left ? n : rows_left;
    return n < ROWS_PER_PASS ? n : ROWS_PER_PASS;
}

#ifdef USE_ATTN_MASK
// n mask tiles, `stride` pages apart, into a slot of ROWS_PER_PASS tiles.
template <typename AddrGen>
inline void read_mask(uint32_t cb, const AddrGen& gen, uint32_t first, uint32_t stride, uint32_t n) {
    cb_reserve_back(cb, ROWS_PER_PASS);
    for (uint32_t r = 0; r < n; ++r) {
        noc_async_read_page(first + r * stride, gen, get_write_ptr(cb) + r * get_tile_size(cb));
    }
    noc_async_read_barrier();
    cb_push_back(cb, ROWS_PER_PASS);
}
#endif

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t grad_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t query_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t key_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t value_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t intermediates_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t u_scaler_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;
    constexpr uint32_t cb_query = tt::CBIndex::c_2;
    constexpr uint32_t cb_key = tt::CBIndex::c_3;
    constexpr uint32_t cb_value = tt::CBIndex::c_4;
#ifdef USE_ATTN_MASK
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
#endif
    constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;
    constexpr uint32_t cb_matmul_reduce = tt::CBIndex::c_7;
    constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_14;

    constexpr uint32_t qWt = get_compile_time_arg_val(0);              // Q/K width in tiles
    constexpr uint32_t kWt = get_compile_time_arg_val(1);              // key width in tiles (K read)
    constexpr uint32_t vWt = get_compile_time_arg_val(2);              // V/dO/O width in tiles
    constexpr uint32_t Ht = get_compile_time_arg_val(3);               // sequence length in tiles
    constexpr uint32_t q_heads = get_compile_time_arg_val(4);          // number of query heads
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(5);  // heads per group

    constexpr auto grad_output_args = TensorAccessorArgs<6>();
    constexpr auto query_args = TensorAccessorArgs<grad_output_args.next_compile_time_args_offset()>();
    constexpr auto key_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto intermediates_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto u_scaler_args = TensorAccessorArgs<intermediates_args.next_compile_time_args_offset()>();


    const uint32_t tile_bytes = get_tile_size(cb_grad_output);
    const uint32_t interm_tile_bytes = get_tile_size(cb_intermediates);

    const auto grad_output_address_generator = TensorAccessor(grad_output_args, grad_output_addr);
    const auto query_address_generator = TensorAccessor(query_args, query_addr);
    const auto key_address_generator = TensorAccessor(key_args, key_addr);
    const auto value_address_generator = TensorAccessor(value_args, value_addr);
#ifdef USE_ATTN_MASK
    const auto mask_address_generator = TensorAccessor(mask_args, mask_addr);
#endif
    const auto intermediates_address_generator =
        TensorAccessor(intermediates_args, intermediates_addr, interm_tile_bytes);
    const auto u_scaler_address_generator = TensorAccessor(u_scaler_args, u_scaler_addr);

    generate_matmul_row_reduce_tile(cb_matmul_reduce);

    const uint32_t num_of_groups = q_heads / heads_per_group;

    for (uint32_t row = start_row, left = num_rows_to_process; left > 0;) {
        const uint32_t n = rows_in_pass(row, left, Ht);
        read_rows(cb_key, key_address_generator, row * kWt, n, kWt, tile_bytes);
        read_rows(cb_value, value_address_generator, row * vWt, n, vWt, tile_bytes);

        const uint32_t batch_idx = row / (Ht * num_of_groups);
        const uint32_t group_idx = (row / Ht) % num_of_groups;
        const uint32_t q_first_row = (batch_idx * q_heads + group_idx * heads_per_group) * Ht;
        for (uint32_t h = 0; h < heads_per_group * Ht; ++h) {
            const uint32_t q_row = q_first_row + h;
            read_tiles_by_row(cb_query, query_address_generator, q_row * qWt, qWt, tile_bytes, qWt);
#ifdef USE_ATTN_MASK
            read_mask(cb_attn_mask, mask_address_generator, (h % Ht) * Ht + row % Ht, 1U, n);
#endif
            read_tiles_by_row(cb_intermediates, intermediates_address_generator, q_row, 1U, interm_tile_bytes, 1U);
            read_tiles_by_row(cb_grad_output, grad_output_address_generator, q_row * vWt, vWt, tile_bytes, vWt);
            read_one_tile(cb_u_scalar_row, u_scaler_address_generator, q_row);
        }
        row += n;
        left -= n;
    }
}
