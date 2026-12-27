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
#include "sdpa_bw_rows.hpp"

// ----------------------------------------------------------------------
// SDPA Backward Compute Kernel for Key and Value Gradients (dK, dV)
// ----------------------------------------------------------------------
//
// Forward pass (for reference):
//   P = softmax(Q @ K^T / sqrt(d) + mask)    // attention weights [B, H, S, S]
//   O = P @ V                                 // output [B, H, S, D]
//
// Backward pass computes dK and dV given dO (upstream gradient):
//   dP = dO @ V^T                             // gradient w.r.t. attention weights
//   u  = rowsum(dO ⊙ O)                       // per-row scalar for softmax backward
//   dS = P ⊙ (dP - u)                         // softmax backward (element-wise)
//   dV = P^T @ dO                             // gradient w.r.t. value
//   dK = (1/sqrt(d)) * dS^T @ Q               // gradient w.r.t. key
//
// Note: We apply the scale factor inside dS computation for numerical stability.
//
// Grouped Query Attention (GQA):
//   Multiple query heads share the same K/V head. Gradients from all query heads
//   in a group are accumulated into their shared K/V head's gradient.
//
// Processing order: ROWS_PER_PASS K/V rows per pass over Q/dO (see sdpa_bw_rows.hpp).
// ----------------------------------------------------------------------

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size_q = get_compile_time_arg_val(1);     // block size for Q/K matmuls (divides qWt)
constexpr uint32_t block_size_v = get_compile_time_arg_val(2);     // block size for V/dO matmuls (divides vWt)
constexpr uint32_t qWt = get_compile_time_arg_val(3);              // Q/K inner dim in tiles
constexpr uint32_t vWt = get_compile_time_arg_val(4);              // V/dO/O inner dim in tiles
constexpr uint32_t Ht = get_compile_time_arg_val(5);               // num_seq_len / TILE_H
constexpr uint32_t heads_per_group = get_compile_time_arg_val(6);  // number of heads per group
constexpr uint32_t scaler_bits = get_compile_time_arg_val(7);      // sqrt(Et) - sdpa scaler factor
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(8);   // used to transform mask from 1/0 to 0/-1
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(9);  // used to transform mask from 0/-1 to 0/-inf

constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;  // Gradient w.r.t. output
constexpr uint32_t cb_query = tt::CBIndex::c_2;        // Original query
constexpr uint32_t cb_key = tt::CBIndex::c_3;          // Original key
constexpr uint32_t cb_value = tt::CBIndex::c_4;        // Original value
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;  // Original mask (if any)
constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;       // Forward pass intermediates
constexpr uint32_t cb_mat_mul_reduction = tt::CBIndex::c_7;   // Temporary computations
constexpr uint32_t cb_grad_value_accum = tt::CBIndex::c_8;    // L1 accumulator for grad_value
constexpr uint32_t cb_grad_key_accum = tt::CBIndex::c_9;      // L1 accumulator for grad_key
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_10;  // Recomputed attention weights = softmax(QK^T / sqrt(Et))
constexpr uint32_t cb_grad_attn_weights = tt::CBIndex::c_11;  // Gradient w.r.t. attention: dL/dP
constexpr uint32_t cb_grad_scores_transposed = tt::CBIndex::c_12;   // dS^T, packed directly from DST
constexpr uint32_t cb_attn_weights_transposed = tt::CBIndex::c_13;  // P^T, packed directly from DST
constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_14;       // u_scalar per row (precomputed by Q kernel)
constexpr uint32_t cb_grad_key = tt::CBIndex::c_15;           // Output: grad_K
constexpr uint32_t cb_grad_value = tt::CBIndex::c_16;         // Output: grad_V

const uint32_t qk_tiles = qWt;            // Q/K inner dim tiles
const uint32_t v_tiles = vWt;             // V/dO/O inner dim tiles
const uint32_t num_of_interm_tiles = 1U;  // single FP32 logsumexp tile per Q row

inline void process_rows(uint32_t n) {
    const uint32_t rows = whole_blocks(n);
    cb_wait_front(cb_key, rows_per_pass * qk_tiles);
    cb_wait_front(cb_value, rows_per_pass * v_tiles);
    pack_reconfig_data_format(cb_grad_key_accum);
    cb_reserve_back(cb_grad_value_accum, rows_per_pass * v_tiles);
    cb_reserve_back(cb_grad_key_accum, rows_per_pass * qk_tiles);

    for (uint32_t h = 0; h < heads_per_group * Ht; ++h) {
        cb_wait_front(cb_query, qk_tiles);
        cb_wait_front(cb_grad_output, v_tiles);
        cb_wait_front(cb_intermediates, onetile);
        cb_wait_front(cb_u_scalar_row, onetile);
#ifdef USE_ATTN_MASK
        cb_wait_front(cb_attn_mask, rows_per_pass);
#endif
        rows_attention_weights</* PASS_IS_IN0 */ false>(
            cb_query, cb_key, qk_tiles, cb_intermediates, cb_attn_mask, cb_grad_key_accum, cb_attention_weights, rows,
            scaler_bits, minus_one_bits, custom_inf_bits);
        rows_grad_attention</* PASS_IS_IN0 */ false>(
            cb_grad_output, cb_value, v_tiles, cb_attention_weights, cb_grad_attn_weights, rows);
        rows_grad_scores</* TRANSPOSED */ true>(
            cb_grad_attn_weights, cb_attention_weights, cb_u_scalar_row, cb_grad_scores_transposed,
            cb_attn_weights_transposed, rows, scaler_bits);
        rows_accumulate(
            cb_attn_weights_transposed, cb_grad_output, cb_grad_value_accum, v_tiles, block_size_v, rows,
            cb_attn_weights_transposed, h > 0);
        rows_accumulate(
            cb_grad_scores_transposed, cb_query, cb_grad_key_accum, qk_tiles, block_size_q, rows, cb_grad_value_accum,
            h > 0);
#ifdef USE_ATTN_MASK
        cb_pop_front(cb_attn_mask, rows_per_pass);
#endif
        cb_pop_front(cb_u_scalar_row, onetile);
        cb_pop_front(cb_intermediates, onetile);
        cb_pop_front(cb_query, qk_tiles);
        cb_pop_front(cb_grad_output, v_tiles);
    }
    cb_push_back(cb_grad_value_accum, rows_per_pass * v_tiles);
    cb_push_back(cb_grad_key_accum, rows_per_pass * qk_tiles);
    cb_wait_front(cb_grad_value_accum, rows_per_pass * v_tiles);
    cb_wait_front(cb_grad_key_accum, rows_per_pass * qk_tiles);
    for (uint32_t r = 0; r < n; ++r) {  // the writer takes value, then key, row by row
        rows_to_output(cb_grad_value_accum, r * v_tiles, cb_grad_value, v_tiles);
        rows_to_output(cb_grad_key_accum, r * qk_tiles, cb_grad_key, qk_tiles);
    }
    cb_pop_front(cb_grad_value_accum, rows_per_pass * v_tiles);
    cb_pop_front(cb_grad_key_accum, rows_per_pass * qk_tiles);
    cb_pop_front(cb_key, rows_per_pass * qk_tiles);
    cb_pop_front(cb_value, rows_per_pass * v_tiles);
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
