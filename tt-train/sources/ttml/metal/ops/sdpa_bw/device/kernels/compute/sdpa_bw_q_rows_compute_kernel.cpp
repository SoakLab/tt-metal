// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compute/cb_api.h>
#include <api/compute/pack.h>
#include <api/compute/reconfig_data_format.h>
#include <api/compute/reg_api.h>
#include <hostdevcommon/kernel_structs.h>
#include <tensix.h>

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/mask.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "sdpa_bw_rows.hpp"

// ----------------------------------------------------------------------
// SDPA Backward Compute Kernel for Query Gradient (dQ)
// ----------------------------------------------------------------------
//
// Forward pass (for reference):
//   P = softmax(Q @ K^T / sqrt(d) + mask)    // attention weights [B, H, S, S]
//   O = P @ V                                 // output [B, H, S, D]
//
// Backward pass computes dQ given dO (upstream gradient):
//   dP = dO @ V^T                             // gradient w.r.t. attention weights
//   u  = rowsum(dO ⊙ O)                       // per-row scalar for softmax backward
//   dS = P ⊙ (dP - u)                         // softmax backward (element-wise)
//   dQ = (1/sqrt(d)) * dS @ K                 // gradient w.r.t. query
//
// Note: We apply the scale factor inside dS computation for numerical stability.
//
// Processing order: ROWS_PER_PASS query rows per pass over K/V (see sdpa_bw_rows.hpp).
// ----------------------------------------------------------------------

// For standard mode: num_rows_per_core = rows to process
// For balanced mode: num_rows_per_core = num_pairs (each pair = 2 rows)
constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t qWt = get_compile_time_arg_val(1);              // Q/K inner dim in tiles
constexpr uint32_t vWt = get_compile_time_arg_val(2);              // V/dO/O inner dim in tiles
constexpr uint32_t Ht = get_compile_time_arg_val(3);               // num_seq_len / TILE_H
constexpr uint32_t scaler_bits = get_compile_time_arg_val(4);      // sqrt(Et) - sdpa scaler factor
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(5);   // used to transform mask from 1/0 to 0/-1
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(6);  // used to transform mask from 0/-1 to 0/-inf
constexpr uint32_t block_size = get_compile_time_arg_val(7);       // block size for update_grad_query (divides qWt)

constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;  // Gradient w.r.t. output
constexpr uint32_t cb_attn_output = tt::CBIndex::c_1;  // Attention output from forward pass
constexpr uint32_t cb_query = tt::CBIndex::c_2;        // Original query
constexpr uint32_t cb_key = tt::CBIndex::c_3;          // Original key
constexpr uint32_t cb_value = tt::CBIndex::c_4;        // Original value
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;  // Attention mask (if any)
constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;       // Forward pass intermediates
constexpr uint32_t cb_mat_mul_reduction = tt::CBIndex::c_7;   // Temporary computations
constexpr uint32_t cb_grad_query_accum = tt::CBIndex::c_8;    // L1 accumulator for grad_query
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_9;   // Recomputed attention weights = softmax(QK^T / sqrt(Et))
constexpr uint32_t cb_grad_attn_weights = tt::CBIndex::c_10;  // Gradient w.r.t. attention: dL/dP
constexpr uint32_t cb_grad_scores = tt::CBIndex::c_11;        // Gradient w.r.t. QK scores
constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_12;       // u_scalar per row
constexpr uint32_t cb_grad_query = tt::CBIndex::c_13;         // Output: grad_Q
constexpr uint32_t cb_u_scaler_output = tt::CBIndex::c_14;    // Output: u_scaler to DRAM for KV kernel

const uint32_t qk_tiles = qWt;            // Q/K inner dim tiles
const uint32_t v_tiles = vWt;             // V/dO/O inner dim tiles
const uint32_t num_of_interm_tiles = 1U;  // single FP32 logsumexp tile per Q row

// u = rowsum(dO * O) of row r, to cb_u_scalar_row[r] and to the KV kernel.
inline void u_scalar(uint32_t r) {
    reconfig_data_format(cb_grad_output, cb_attn_output);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_grad_output, cb_attn_output, /*acc_to_dest*/ true);
    tile_regs_acquire();
    for (uint32_t i = 0; i < v_tiles; ++i) {
        mul_tiles(cb_grad_output, cb_attn_output, r * v_tiles + i, r * v_tiles + i, 0);
    }
    tile_regs_commit();
    // cb_grad_attn_weights is free here and serves as the scratch tile
    pack_reconfig_data_format(cb_grad_attn_weights);
    cb_reserve_back(cb_grad_attn_weights, rows_per_pass);
    tile_regs_wait();
    pack_tile(0, cb_grad_attn_weights);
    tile_regs_release();
    cb_push_back(cb_grad_attn_weights, rows_per_pass);

    cb_wait_front(cb_grad_attn_weights, rows_per_pass);
    tile_regs_acquire();
    reconfig_data_format(cb_grad_attn_weights, cb_mat_mul_reduction);
    matmul_init(cb_grad_attn_weights, cb_mat_mul_reduction, /* transpose */ 0);
    matmul_tiles(cb_grad_attn_weights, cb_mat_mul_reduction, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_u_scalar_row);
    pack_tile</* out_of_order */ true>(0, cb_u_scalar_row, r);
    cb_reserve_back(cb_u_scaler_output, onetile);
    pack_reconfig_data_format(cb_u_scalar_row, cb_u_scaler_output);
    pack_tile(0, cb_u_scaler_output);
    cb_push_back(cb_u_scaler_output, onetile);
    tile_regs_release();
    cb_pop_front(cb_grad_attn_weights, rows_per_pass);
}

inline void process_rows(uint32_t n) {
    const uint32_t rows = whole_blocks(n);
    cb_wait_front(cb_attn_output, rows_per_pass * v_tiles);
    cb_wait_front(cb_grad_output, rows_per_pass * v_tiles);
    cb_wait_front(cb_query, rows_per_pass * qk_tiles);
    cb_wait_front(cb_intermediates, rows_per_pass);

    cb_reserve_back(cb_u_scalar_row, rows_per_pass);
    for (uint32_t r = 0; r < n; ++r) {
        u_scalar(r);
    }
    cb_push_back(cb_u_scalar_row, rows_per_pass);
    cb_wait_front(cb_u_scalar_row, rows_per_pass);
    cb_pop_front(cb_attn_output, rows_per_pass * v_tiles);

    pack_reconfig_data_format(cb_grad_query_accum);
    cb_reserve_back(cb_grad_query_accum, rows_per_pass * qk_tiles);
    for (uint32_t h = 0; h < Ht; ++h) {
        cb_wait_front(cb_key, qk_tiles);
        cb_wait_front(cb_value, v_tiles);
#ifdef USE_ATTN_MASK
        cb_wait_front(cb_attn_mask, rows_per_pass);
#endif
        rows_attention_weights</* PASS_IS_IN0 */ true>(
            cb_query, cb_key, qk_tiles, cb_intermediates, cb_attn_mask, cb_grad_query_accum, cb_attention_weights, rows,
            scaler_bits, minus_one_bits, custom_inf_bits);
        rows_grad_attention</* PASS_IS_IN0 */ true>(
            cb_grad_output, cb_value, v_tiles, cb_attention_weights, cb_grad_attn_weights, rows);
        rows_grad_scores</* TRANSPOSED */ false>(
            cb_grad_attn_weights, cb_attention_weights, cb_u_scalar_row, cb_grad_scores, cb_grad_scores, rows, scaler_bits);
        rows_accumulate(cb_grad_scores, cb_key, cb_grad_query_accum, qk_tiles, block_size, rows, cb_grad_scores, h > 0);
#ifdef USE_ATTN_MASK
        cb_pop_front(cb_attn_mask, rows_per_pass);
#endif
        cb_pop_front(cb_key, qk_tiles);
        cb_pop_front(cb_value, v_tiles);
    }
    cb_push_back(cb_grad_query_accum, rows_per_pass * qk_tiles);
    cb_wait_front(cb_grad_query_accum, rows_per_pass * qk_tiles);
    for (uint32_t r = 0; r < n; ++r) {
        rows_to_output(cb_grad_query_accum, r * qk_tiles, cb_grad_query, qk_tiles);
    }
    cb_pop_front(cb_grad_query_accum, rows_per_pass * qk_tiles);
    cb_pop_front(cb_u_scalar_row, rows_per_pass);
    cb_pop_front(cb_intermediates, rows_per_pass);
    cb_pop_front(cb_query, rows_per_pass * qk_tiles);
    cb_pop_front(cb_grad_output, rows_per_pass * v_tiles);
}

void kernel_main() {
    uint32_t row = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_grad_output, cb_query, cb_key);
    copy_init(cb_query);
    cb_wait_front(cb_mat_mul_reduction, onetile);
    matmul_init(cb_query, cb_key);
    for (uint32_t left = num_rows_per_core; left > 0;) {
        const uint32_t n = rows_in_pass(row, left, Ht);
        process_rows(n);
        row += n;
        left -= n;
    }
}
