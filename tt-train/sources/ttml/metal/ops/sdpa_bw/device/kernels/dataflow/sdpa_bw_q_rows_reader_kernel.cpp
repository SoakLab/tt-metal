// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <hostdevcommon/kernel_structs.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

// One read of n * width tiles into a slot of ROWS_PER_PASS rows, so per-row state stays contiguous in its CB.
template <typename AddrGen>
inline void read_rows(uint32_t cb, const AddrGen& gen, uint32_t first_tile, uint32_t n, uint32_t width, uint32_t bytes) {
    read_tiles_by_row(cb, gen, first_tile, n * width, bytes, ROWS_PER_PASS * width);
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
    const uint32_t grad_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);    // grad_output buffer address
    const uint32_t attn_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);    // attn_output buffer address
    const uint32_t query_addr = get_arg_val<uint32_t>(runtime_args_counter++);          // query buffer address
    const uint32_t key_addr = get_arg_val<uint32_t>(runtime_args_counter++);            // key buffer address
    const uint32_t value_addr = get_arg_val<uint32_t>(runtime_args_counter++);          // value buffer address
    const uint32_t mask_addr = get_arg_val<uint32_t>(runtime_args_counter++);           // mask buffer address
    const uint32_t intermediates_addr = get_arg_val<uint32_t>(runtime_args_counter++);  // intermediates buffer address
    runtime_args_counter++;  // the gate's address: the row-batched kernels are not used with a gate
    const uint32_t num_rows_to_process =
        get_arg_val<uint32_t>(runtime_args_counter++);                         // rows to process in this kernel
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);  // starting row for this core

    // Circular buffer indices
    constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;
    constexpr uint32_t cb_attn_output = tt::CBIndex::c_1;
    constexpr uint32_t cb_query = tt::CBIndex::c_2;
    constexpr uint32_t cb_key = tt::CBIndex::c_3;
    constexpr uint32_t cb_value = tt::CBIndex::c_4;
#ifdef USE_ATTN_MASK
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
#endif
    constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;

    // Get compile-time arguments
    constexpr uint32_t qWt = get_compile_time_arg_val(0);              // Q/K width in tiles
    constexpr uint32_t vWt = get_compile_time_arg_val(1);              // V/dO/O width in tiles
    constexpr uint32_t Ht = get_compile_time_arg_val(2);               // sequence length in tiles
    constexpr uint32_t q_heads = get_compile_time_arg_val(3);          // number of query heads
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(4);  // heads per group
    static_assert(get_compile_time_arg_val(5) == Ht, "the row-batched kernels are for self-attention");

    // TensorAccessor definitions with chained offsets
    constexpr auto grad_output_args = TensorAccessorArgs<6>();
    constexpr auto attn_output_args = TensorAccessorArgs<grad_output_args.next_compile_time_args_offset()>();
    constexpr auto query_args = TensorAccessorArgs<attn_output_args.next_compile_time_args_offset()>();
    constexpr auto key_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto intermediates_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();

    const uint32_t tile_bytes = get_tile_size(cb_grad_output);

    // Create TensorAccessor generators for inputs
    const auto grad_output_addr_generator = TensorAccessor(grad_output_args, grad_output_addr, tile_bytes);
    const auto attn_output_addr_generator = TensorAccessor(attn_output_args, attn_output_addr, tile_bytes);
    const auto query_addr_generator = TensorAccessor(query_args, query_addr, tile_bytes);
    const auto key_addr_generator = TensorAccessor(key_args, key_addr, tile_bytes);
    const auto value_addr_generator = TensorAccessor(value_args, value_addr, tile_bytes);
    const auto mask_addr_generator = TensorAccessor(mask_args, mask_addr, tile_bytes);

    const uint32_t interm_tile_bytes = get_tile_size(cb_intermediates);
    const auto intermediates_addr_generator = TensorAccessor(intermediates_args, intermediates_addr, interm_tile_bytes);

    const uint32_t num_of_groups = q_heads / heads_per_group;

    for (uint32_t row = start_row, left = num_rows_to_process; left > 0;) {
        const uint32_t n = rows_in_pass(row, left, Ht);
        read_rows(cb_attn_output, attn_output_addr_generator, row * vWt, n, vWt, tile_bytes);
        read_rows(cb_grad_output, grad_output_addr_generator, row * vWt, n, vWt, tile_bytes);
        read_rows(cb_query, query_addr_generator, row * qWt, n, qWt, tile_bytes);
        read_rows(cb_intermediates, intermediates_addr_generator, row, n, 1U, interm_tile_bytes);

        const uint32_t batch_idx = row / (Ht * q_heads);
        const uint32_t kv_group_idx = ((row / Ht) % q_heads) / heads_per_group;
        const uint32_t kv_first_row = (batch_idx * num_of_groups + kv_group_idx) * Ht;
        for (uint32_t h = 0; h < Ht; ++h) {
            read_tiles_by_row(cb_key, key_addr_generator, (kv_first_row + h) * qWt, qWt, tile_bytes, qWt);
#ifdef USE_ATTN_MASK
            read_mask(cb_attn_mask, mask_addr_generator, (row % Ht) * Ht + h, Ht, n);
#endif
            read_tiles_by_row(cb_value, value_addr_generator, (kv_first_row + h) * vWt, vWt, tile_bytes, vWt);
        }
        row += n;
        left -= n;
    }
}
