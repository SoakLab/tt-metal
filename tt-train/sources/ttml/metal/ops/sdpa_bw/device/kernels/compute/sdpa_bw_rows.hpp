// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Row-batched SDPA backward (no causal mask).
//
// The one-row kernels stream the whole K/V (or Q/dO) sequence from DRAM once per tile row, so for long sequences they
// run at DRAM bandwidth. Here ROWS_PER_PASS rows share one stream. The math per tile pair is that of the one-row kernels.
//
// Every CB that holds per-row state is reserved, pushed and popped in units of ROWS_PER_PASS rows, also when a pass has
// fewer rows (end of a sequence or of the core's range), so its tiles are always contiguous. Accumulators stay reserved
// for a whole pass and are written at an offset.

#include "sdpa_bw_compute_utils.hpp"

//
// One tile row of the streamed side is combined with all rows of the pass, step by step (scores, dP, dS, sums), so the
// FPU and SFPU are set up once per step instead of once per tile pair.

constexpr uint32_t rows_per_pass = ROWS_PER_PASS;
constexpr uint32_t mm_rows = 4U;    // tiles per matmul block: all of DST (FP32, half sync)
constexpr uint32_t sfpu_rows = 2U;  // tiles per SFPU step: the other half of DST holds the second operand
static_assert(rows_per_pass % mm_rows == 0, "ROWS_PER_PASS must be a multiple of 4");

// Rows to compute for n rows of a pass: whole blocks. The extra rows hold leftovers and are never written out.
inline uint32_t whole_blocks(uint32_t n) {
    return (n + mm_rows - 1U) / mm_rows * mm_rows;
}

inline uint32_t rows_in_pass(uint32_t global_row, uint32_t rows_left, uint32_t Ht) {
    uint32_t n = Ht - global_row % Ht;
    n = n < rows_left ? n : rows_left;
    return n < rows_per_pass ? n : rows_per_pass;
}

// A B^T of one streamed tile row with `tiles` rows of the pass; `block` results land in DST 0..block-1.
// PASS_IS_IN0: the pass's rows are A, stored row by row. Otherwise they are B, stored column by column (see the KV
// reader), so that the tiles of one matmul block are adjacent.
template <bool PASS_IS_IN0>
inline void rows_matmul_init(uint32_t cb_a, uint32_t cb_b, uint32_t width, uint32_t block) {
    reconfig_data_format(cb_b, cb_a);
    matmul_block_init(cb_a, cb_b, /* transpose */ 1, PASS_IS_IN0 ? 1U : block, PASS_IS_IN0 ? block : 1U, width);
}

template <bool PASS_IS_IN0>
inline void rows_matmul(uint32_t cb_a, uint32_t cb_b, uint32_t first, uint32_t width, uint32_t block) {
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t a = PASS_IS_IN0 ? first * width + i : i;
        const uint32_t b = PASS_IS_IN0 ? i : i * rows_per_pass + first;
        matmul_block(cb_a, cb_b, a, b, 0, /* transpose */ 1, PASS_IS_IN0 ? 1U : block, PASS_IS_IN0 ? block : 1U, width);
    }
}

// P[r] = exp(scale * A B^T + mask - lse), r < rows, to cb_p. The lse belongs to the query row: one per row of the pass
// when the pass holds queries, else one for all.
template <bool PASS_IS_IN0>
inline void rows_attention_weights(
    uint32_t cb_q, uint32_t cb_k, uint32_t width, uint32_t cb_lse, [[maybe_unused]] uint32_t cb_mask, uint32_t cb_prev_pack,
    uint32_t cb_p, uint32_t rows, uint32_t scaler_bits, [[maybe_unused]] uint32_t minus_one_bits,
    [[maybe_unused]] uint32_t inf_bits) {
    cb_reserve_back(cb_p, rows_per_pass);
    pack_reconfig_data_format(cb_prev_pack, cb_p);
    for (uint32_t r = 0; r < rows; r += sfpu_rows) {
        rows_matmul_init<PASS_IS_IN0>(cb_q, cb_k, width, sfpu_rows);
        tile_regs_acquire();
        rows_matmul<PASS_IS_IN0>(cb_q, cb_k, r, width, sfpu_rows);
#ifdef USE_ATTN_MASK
        // score + (mask - 1) * inf
        reconfig_data_format_srca(cb_mask);
        copy_init(cb_mask);
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            copy_tile(cb_mask, r + i, sfpu_rows + i);
        }
#endif
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            mul_unary_tile(i, scaler_bits);
#ifdef USE_ATTN_MASK
            add_unary_tile(sfpu_rows + i, minus_one_bits);
            mul_unary_tile(sfpu_rows + i, inf_bits);
#endif
        }
#ifdef USE_ATTN_MASK
        add_binary_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            add_binary_tile(i, sfpu_rows + i, i);
        }
#endif
        // cb_lse is unpacked to DST (UnpackToDestFp32), so the lse is read exactly; unary_bcast_init picks that path
        reconfig_data_format_srca(cb_lse);
        unary_bcast_init<BroadcastType::COL>(cb_lse);
        for (uint32_t i = 0; i < (PASS_IS_IN0 ? sfpu_rows : 1U); ++i) {
            unary_bcast<BroadcastType::COL>(cb_lse, PASS_IS_IN0 ? r + i : 0U, sfpu_rows + i);
        }
        sub_binary_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            sub_binary_tile(i, PASS_IS_IN0 ? sfpu_rows + i : sfpu_rows, i);
        }
        sdpa_exp_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            sdpa_exp_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            pack_tile(i, cb_p);
        }
        tile_regs_release();
    }
    cb_push_back(cb_p, rows_per_pass);
    cb_wait_front(cb_p, rows_per_pass);
}

// dP[r] = dO V^T, r < rows, to cb_dp.
template <bool PASS_IS_IN0>
inline void rows_grad_attention(
    uint32_t cb_do, uint32_t cb_v, uint32_t width, uint32_t cb_prev_pack, uint32_t cb_dp, uint32_t rows) {
    cb_reserve_back(cb_dp, rows_per_pass);
    pack_reconfig_data_format(cb_prev_pack, cb_dp);
    rows_matmul_init<PASS_IS_IN0>(cb_do, cb_v, width, mm_rows);
    for (uint32_t r = 0; r < rows; r += mm_rows) {
        tile_regs_acquire();
        rows_matmul<PASS_IS_IN0>(cb_do, cb_v, r, width, mm_rows);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < mm_rows; ++i) {
            pack_tile(i, cb_dp);
        }
        tile_regs_release();
    }
    cb_push_back(cb_dp, rows_per_pass);
    cb_wait_front(cb_dp, rows_per_pass);
}

// dS[r] = P * (dP - u) * scale, r < rows, to cb_ds. TRANSPOSED: dS^T to cb_ds and P^T to cb_pt. Pops cb_p and cb_dp.
template <bool TRANSPOSED>
inline void rows_grad_scores(
    uint32_t cb_dp, uint32_t cb_p, uint32_t cb_u, uint32_t cb_ds, [[maybe_unused]] uint32_t cb_pt, uint32_t rows,
    uint32_t scaler_bits) {
    cb_reserve_back(cb_ds, rows_per_pass);
    if constexpr (TRANSPOSED) {
        cb_reserve_back(cb_pt, rows_per_pass);
    }
    pack_reconfig_data_format(cb_dp, cb_ds);  // cb_pt has the same format
    for (uint32_t r = 0; r < rows; r += sfpu_rows) {
        tile_regs_acquire();
        reconfig_data_format(cb_dp, cb_u);
        sub_bcast_cols_init(cb_dp, cb_u);
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            sub_tiles_bcast_cols(cb_dp, cb_u, r + i, TRANSPOSED ? 0U : r + i, i);
        }
        reconfig_data_format_srca(cb_dp, cb_p);
        copy_init(cb_p);
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            copy_tile(cb_p, r + i, sfpu_rows + i);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            mul_binary_tile(i, sfpu_rows + i, i);
        }
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            mul_unary_tile(i, scaler_bits);
        }
        if constexpr (TRANSPOSED) {
            transpose_dest_init</* is_32bit */ true>(cb_p);
            for (uint32_t i = 0; i < 2U * sfpu_rows; ++i) {
                transpose_dest</* is_32bit */ true>(i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < sfpu_rows; ++i) {
            pack_tile(i, cb_ds);
        }
        if constexpr (TRANSPOSED) {
            for (uint32_t i = 0; i < sfpu_rows; ++i) {
                pack_tile(sfpu_rows + i, cb_pt);
            }
        }
        tile_regs_release();
    }
    cb_pop_front(cb_p, rows_per_pass);
    cb_pop_front(cb_dp, rows_per_pass);
    cb_push_back(cb_ds, rows_per_pass);
    if constexpr (TRANSPOSED) {
        cb_push_back(cb_pt, rows_per_pass);
    }
}

// accum[r, :] (+)= S[r] * R[:], r < rows: each left tile times the streamed row of `width` tiles. Pops cb_s.
inline void rows_accumulate(
    uint32_t cb_s, uint32_t cb_r, uint32_t cb_accum, uint32_t width, uint32_t block, uint32_t rows, uint32_t cb_prev_pack,
    bool add) {
    cb_wait_front(cb_s, rows_per_pass);
    pack_reconfig_data_format(cb_prev_pack, cb_accum);
    if (add) {
        pack_reconfig_l1_acc(true);
    }
    reconfig_data_format(cb_r, cb_s);
    matmul_block_init(cb_s, cb_r, /* transpose */ 0, block, 1U, 1U);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t t = 0; t < width; t += block) {
            tile_regs_acquire();
            matmul_block(cb_s, cb_r, r, t, 0, /* transpose */ 0, block, 1U, 1U);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block; ++i) {
                pack_tile</* out_of_order */ true>(i, cb_accum, r * width + t + i);
            }
            tile_regs_release();
        }
    }
    if (add) {
        pack_reconfig_l1_acc(false);
    }
    cb_pop_front(cb_s, rows_per_pass);
}

// Copies one finished row of the accumulator to the output CB.
inline void rows_to_output(uint32_t cb_accum, uint32_t row_base, uint32_t cb_out, uint32_t width) {
    cb_reserve_back(cb_out, width);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_accum, cb_accum);
    copy_init(cb_accum);
    for (uint32_t i = 0; i < width; ++i) {
        tile_regs_acquire();
        copy_tile(cb_accum, row_base + i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, width);
}
