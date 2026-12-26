// SPDX-License-Identifier: Apache-2.0

// SDPA forward without a causal mask, ROWS_PER_PASS tile rows of Q at a time: every K/V chunk is read once for all of
// them instead of once per row. For long sequences the one-row kernel is bound by those reads (S/32 times K and V).
//
// Per row the running max, exp sum and P V sum live in pairs of CBs, one for the previous K chunk and one for the
// current one, ROWS_PER_PASS entries each, read by row index. The chunk's own exp sum and P V are packed into the
// row's reserved slots of the current CB, and prev * exp(prev_max - cur_max) is added to them with the packer's L1
// accumulation before they are pushed. After the last chunk every row is normalized in order.

#include <api/compute/cb_api.h>
#include <api/compute/pack.h>
#include <api/compute/reconfig_data_format.h>
#include <api/compute/reg_api.h>
#include <hostdevcommon/kernel_structs.h>
#include <tensix.h>

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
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
#include "sdpa_compute_utils.hpp"

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size = get_compile_time_arg_val(1);
constexpr uint32_t qWt = get_compile_time_arg_val(2);
constexpr uint32_t vWt = get_compile_time_arg_val(3);
constexpr uint32_t Ht = get_compile_time_arg_val(4);
constexpr uint32_t scaler_bits = get_compile_time_arg_val(5);
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(6);
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(7);
constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(8);
constexpr uint32_t pv_block_size = get_compile_time_arg_val(9);
constexpr uint32_t scaler_bf16_bits = get_compile_time_arg_val(10);

constexpr uint32_t rows = ROWS_PER_PASS;
static_assert(Ht % rows == 0, "a pass of rows must not cross the end of a sequence");
static_assert(num_rows_per_core % rows == 0, "every core gets whole passes");

constexpr uint32_t cb_query = tt::CBIndex::c_0;
constexpr uint32_t cb_key = tt::CBIndex::c_1;
constexpr uint32_t cb_value = tt::CBIndex::c_2;
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_3;
constexpr uint32_t cb_intermediates = tt::CBIndex::c_4;
constexpr uint32_t cb_reduction_scaler = tt::CBIndex::c_5;
constexpr uint32_t cb_matmul_reduce = tt::CBIndex::c_6;
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_7;
constexpr uint32_t cb_prev_max = tt::CBIndex::c_8;
constexpr uint32_t cb_cur_max = tt::CBIndex::c_9;
constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_10;
constexpr uint32_t cb_prev_sum_exp = tt::CBIndex::c_11;
constexpr uint32_t cb_cur_sum_exp = tt::CBIndex::c_12;
constexpr uint32_t cb_prev_mm_out = tt::CBIndex::c_13;
constexpr uint32_t cb_cur_mm_out = tt::CBIndex::c_14;
constexpr uint32_t cb_output = tt::CBIndex::c_15;
constexpr uint32_t cb_sum_exp_reduce = tt::CBIndex::c_16;  // SrcB of the row-reducing matmul
constexpr uint32_t cb_row_sum = tt::CBIndex::c_19;         // a row's reduced exp sum, then 1 / it

// Scores of row r against the current K chunk, masked with the row's mask tiles, into cb_attention_weights
void row_scores(uint32_t r) {
    reconfig_data_format(cb_query, cb_key);
    pack_reconfig_data_format(cb_attention_weights);
    for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
        matmul_init(cb_query, cb_key, /* transpose */ 1);
        tile_regs_acquire();
        for (uint32_t feat = 0; feat < qWt; ++feat) {
            // K is col-major within the chunk: tile (n, feat) at feat * Sk_chunk_t + n
            matmul_tiles(cb_query, cb_key, r * qWt + feat, feat * Sk_chunk_t + n, /* dst */ 0);
        }
#ifdef USE_ATTN_MASK
        apply_mask_on_reg(0, cb_attn_mask, minus_one_bits, custom_inf_bits, /* mask_tile_idx */ r * Sk_chunk_t + n);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_attention_weights, onetile);
        pack_tile(0, cb_attention_weights);
        tile_regs_release();
        cb_push_back(cb_attention_weights, onetile);
    }
}

// The row's max over the chunk, and over the previous chunks if any, appended to cb_cur
void row_max(uint32_t r, uint32_t cb_prev, uint32_t cb_cur, bool with_prev) {
    cb_wait_front(cb_attention_weights, Sk_chunk_t);
    reconfig_data_format(cb_attention_weights, cb_reduction_scaler);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_attention_weights, cb_reduction_scaler, cb_cur);
    tile_regs_acquire();
    for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_attention_weights, cb_reduction_scaler, n, 0, 0);
    }
    reduce_uninit();
    if (with_prev) {
        cb_wait_front(cb_prev, rows);
        reconfig_data_format_srca(cb_attention_weights, cb_prev);
        copy_init(cb_prev);
        copy_tile(cb_prev, r, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0, VectorMode::C);
    }
    tile_regs_commit();
    cb_reserve_back(cb_cur, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_cur);
    pack_tile(0, cb_cur);
    tile_regs_release();
    cb_push_back(cb_cur, onetile);
}

// exp(scale * (score - max)) in place, and the row's exp sum over the chunk into the next slot of cb_sum (per column;
// the columns are added up at the end). The slot is reserved but not pushed: row_merge_into adds the previous chunks.
void row_exp_and_sum(uint32_t r, uint32_t cb_cur_max_now, uint32_t cb_sum) {
    cb_wait_front(cb_attention_weights, Sk_chunk_t);
    cb_wait_front(cb_cur_max_now, r + 1U);
    reconfig_data_format(cb_attention_weights, cb_cur_max_now);
    sub_bcast_cols_init(cb_attention_weights, cb_cur_max_now);
    tile_regs_acquire();
    for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
        sub_tiles_bcast_cols(cb_attention_weights, cb_cur_max_now, n, r, n);
        sdpa_exp_tile_scaled<scaler_bits, scaler_bf16_bits>(n);
    }
    tile_regs_commit();
    // cb_attention_weights holds exactly Sk_chunk_t tiles: pop + reserve reuses the same slots
    cb_pop_front(cb_attention_weights, Sk_chunk_t);
    cb_reserve_back(cb_attention_weights, Sk_chunk_t);
    cb_reserve_back(cb_sum, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_attention_weights);
    pack_reconfig_l1_acc(false);
    for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
        pack_tile(n, cb_attention_weights);
    }
    cb_push_back(cb_attention_weights, Sk_chunk_t);
    pack_reconfig_data_format(cb_sum);
    pack_tile</* out_of_order */ true>(0, cb_sum, 0);
    if constexpr (Sk_chunk_t > 1U) {
        pack_reconfig_l1_acc(true);
        for (uint32_t n = 1U; n < Sk_chunk_t; ++n) {
            pack_tile</* out_of_order */ true>(n, cb_sum, 0);
        }
        pack_reconfig_l1_acc(false);
    }
    tile_regs_release();
}

// exp(scale * (prev max - cur max)) of row r into cb_exp_max_diff, accurate in FP32
void row_max_diff(uint32_t r, uint32_t cb_prev, uint32_t cb_cur) {
    cb_wait_front(cb_prev, rows);
    cb_wait_front(cb_cur, r + 1U);
    cb_reserve_back(cb_exp_max_diff, onetile);
    reconfig_data_format(cb_prev, cb_cur);
    tile_regs_acquire();
    sub_init(cb_prev, cb_cur);
    sub_tiles(cb_prev, cb_cur, r, r, 0);
    sdpa_exp_tile_first_column_scaled_accurate<scaler_bits>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_exp_max_diff);
    pack_tile(0, cb_exp_max_diff);
    tile_regs_release();
    cb_push_back(cb_exp_max_diff, onetile);
}

// P V of the row's chunk into the `vWt` reserved, not yet pushed, slots of cb_out
void row_pv(uint32_t cb_out) {
    cb_wait_front(cb_attention_weights, Sk_chunk_t);
    cb_wait_front(cb_value, Sk_chunk_t * vWt);
    cb_reserve_back(cb_out, vWt);
    reconfig_data_format(cb_value, cb_attention_weights);
    pack_reconfig_data_format(cb_out);
    matmul_block_init(cb_attention_weights, cb_value, 0, pv_block_size, 1, Sk_chunk_t);
    for (uint32_t tile_idx = 0; tile_idx < vWt; tile_idx += pv_block_size) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
            matmul_block(cb_attention_weights, cb_value, k, k * vWt + tile_idx, 0, 0, pv_block_size, 1, Sk_chunk_t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < pv_block_size; ++b) {
            pack_tile</* out_of_order */ true>(b, cb_out, tile_idx + b);
        }
        tile_regs_release();
    }
}

// cb_cur's `tiles` reserved slots, which hold the chunk's sums, += prev[index] * exp_max_diff, with the packer's L1
// accumulation in FP32 (prev is unpacked to DST, the product taken with the SFPU); then pushed
void row_merge_into(uint32_t cb_prev, uint32_t prev_index, uint32_t cb_cur, uint32_t tiles) {
    cb_wait_front(cb_exp_max_diff, onetile);
    pack_reconfig_data_format(cb_cur);
    pack_reconfig_l1_acc(true);
    for (uint32_t t = 0; t < tiles; t += block_size) {
        const uint32_t n = tiles - t < block_size ? tiles - t : block_size;
        tile_regs_acquire();
        reconfig_data_format(cb_prev, cb_prev);
        copy_init(cb_prev);
        for (uint32_t b = 0; b < n; ++b) {
            copy_tile(cb_prev, prev_index + t + b, b);
        }
        init_unary_bcast_col(cb_exp_max_diff);
        unary_bcast<BroadcastType::COL>(cb_exp_max_diff, 0, n);
        mul_binary_tile_init();
        for (uint32_t b = 0; b < n; ++b) {
            mul_binary_tile(b, n, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < n; ++b) {
            pack_tile</* out_of_order */ true>(b, cb_cur, t + b);
        }
        tile_regs_release();
    }
    pack_reconfig_l1_acc(false);
    cb_push_back(cb_cur, tiles);
}

// Row r's output (P V sum / exp sum) into cb_output, and its logsumexp into cb_intermediates
void row_finalize(uint32_t r, uint32_t cb_max, uint32_t cb_sum, uint32_t cb_mm_out) {
    // The per-column exp sums, added up by a matmul with a column of ones; a matmul reads SrcB, so through a copy
    tile_regs_acquire();
    reconfig_data_format(cb_sum, cb_sum);
    copy_init(cb_sum);
    copy_tile(cb_sum, r, 0);
    tile_regs_commit();
    cb_reserve_back(cb_sum_exp_reduce, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_sum_exp_reduce);
    pack_tile(0, cb_sum_exp_reduce);
    tile_regs_release();
    cb_push_back(cb_sum_exp_reduce, onetile);

    cb_wait_front(cb_sum_exp_reduce, onetile);
    cb_wait_front(cb_matmul_reduce, onetile);
    reconfig_data_format(cb_matmul_reduce, cb_sum_exp_reduce);
    tile_regs_acquire();
    matmul_init(cb_sum_exp_reduce, cb_matmul_reduce, 0);
    matmul_tiles(cb_sum_exp_reduce, cb_matmul_reduce, 0, 0, 0);
    tile_regs_commit();
    cb_reserve_back(cb_row_sum, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_row_sum);
    pack_tile(0, cb_row_sum);
    tile_regs_release();
    cb_push_back(cb_row_sum, onetile);
    cb_pop_front(cb_sum_exp_reduce, onetile);
    cb_wait_front(cb_row_sum, onetile);

#ifdef RETURN_INTERMEDIATES
    {
        // lse = scale * max + log(sum), column 0 only; the tiles through SrcA first, then the sum (unpacked to DST)
        const uint32_t lse_reg = 0;
        const uint32_t mask_reg = 1U;
        const uint32_t max_reg = 2U;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_max);
        copy_init(cb_max);
        copy_tile(cb_max, r, max_reg);
        reconfig_data_format_srca(cb_max, cb_matmul_reduce);
        copy_init(cb_matmul_reduce);
        copy_tile(cb_matmul_reduce, 0, mask_reg);
        reconfig_data_format_srca(cb_matmul_reduce, cb_row_sum);
        copy_init(cb_row_sum);
        copy_tile(cb_row_sum, 0, lse_reg);
        log_tile_init</* fast_and_approx */ false>();
        log_tile</* fast_and_approx */ false>(lse_reg);
        binop_with_scalar_tile_init();
        mul_unary_tile(max_reg, scaler_bits);
        add_binary_tile_init();
        add_binary_tile(max_reg, lse_reg, lse_reg);
        mask_tile_init();
        mask_tile(lse_reg, mask_reg);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_intermediates, onetile);
        pack_reconfig_data_format(cb_intermediates);
        pack_tile(lse_reg, cb_intermediates);
        tile_regs_release();
        cb_push_back(cb_intermediates, onetile);
    }
#endif

    recip_tile_inplace(cb_row_sum);
    cb_wait_front(cb_row_sum, onetile);

    cb_reserve_back(cb_output, vWt);
    pack_reconfig_data_format(cb_output);
    for (uint32_t t = 0; t < vWt; ++t) {
        tile_regs_acquire();
        reconfig_data_format(cb_mm_out, cb_mm_out);
        copy_init(cb_mm_out);
        copy_tile(cb_mm_out, r * vWt + t, 0);
        init_unary_bcast_col_to_dest(cb_row_sum);
        unary_bcast<BroadcastType::COL>(cb_row_sum, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_output);
        tile_regs_release();
    }
    cb_push_back(cb_output, vWt);
    cb_pop_front(cb_row_sum, onetile);
}

void process_pass() {
    cb_wait_front(cb_query, rows * qWt);

    uint32_t prev_max = cb_prev_max;
    uint32_t cur_max = cb_cur_max;
    uint32_t prev_sum = cb_prev_sum_exp;
    uint32_t cur_sum = cb_cur_sum_exp;
    uint32_t prev_mm_out = cb_prev_mm_out;
    uint32_t cur_mm_out = cb_cur_mm_out;

    constexpr uint32_t num_kv_chunks = Ht / Sk_chunk_t;
    for (uint32_t k_chunk = 0; k_chunk < num_kv_chunks; ++k_chunk) {
        const bool first = k_chunk == 0;
        cb_wait_front(cb_key, Sk_chunk_t * qWt);
#ifdef USE_ATTN_MASK
        cb_wait_front(cb_attn_mask, rows * Sk_chunk_t);
#endif
        for (uint32_t r = 0; r < rows; ++r) {
            row_scores(r);
            row_max(r, prev_max, cur_max, !first);
            row_exp_and_sum(r, cur_max, cur_sum);
            row_pv(cur_mm_out);
            cb_pop_front(cb_attention_weights, Sk_chunk_t);
            if (first) {
                cb_push_back(cur_sum, onetile);
                cb_push_back(cur_mm_out, vWt);
            } else {
                row_max_diff(r, prev_max, cur_max);
                row_merge_into(prev_sum, r, cur_sum, onetile);
                row_merge_into(prev_mm_out, r * vWt, cur_mm_out, vWt);
                cb_pop_front(cb_exp_max_diff, onetile);
            }
        }
        cb_pop_front(cb_key, Sk_chunk_t * qWt);
        cb_pop_front(cb_value, Sk_chunk_t * vWt);
#ifdef USE_ATTN_MASK
        cb_pop_front(cb_attn_mask, rows * Sk_chunk_t);
#endif
        if (!first) {
            cb_pop_front(prev_max, rows);
            cb_pop_front(prev_sum, rows);
            cb_pop_front(prev_mm_out, rows * vWt);
        }
        std::swap(prev_max, cur_max);
        std::swap(prev_sum, cur_sum);
        std::swap(prev_mm_out, cur_mm_out);
    }

    cb_wait_front(prev_max, rows);
    cb_wait_front(prev_sum, rows);
    cb_wait_front(prev_mm_out, rows * vWt);
    for (uint32_t r = 0; r < rows; ++r) {
        row_finalize(r, prev_max, prev_sum, prev_mm_out);
    }
    cb_pop_front(prev_max, rows);
    cb_pop_front(prev_sum, rows);
    cb_pop_front(prev_mm_out, rows * vWt);
    cb_pop_front(cb_query, rows * qWt);
}

void kernel_main() {
    compute_kernel_hw_startup(cb_query, cb_key, cb_value);
    copy_init(cb_query);
    matmul_init(cb_query, cb_key);
    cb_wait_front(cb_reduction_scaler, onetile);
    for (uint32_t pass = 0; pass < num_rows_per_core / rows; ++pass) {
        process_pass();
    }
}
