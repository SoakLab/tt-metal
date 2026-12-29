// SPDX-FileCopyrightText: © 2026 SoakLab
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#include "bmm_fused_activation.hpp"

#if defined(ARCH_BLACKHOLE) && defined(TRISC_PACK)
#include "ckernel_sfpu_round_to_bfp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

// The packer cuts the low bits off when it makes BFP4 ("truncate to BFP4", Packers/FormatConversion.md in
// tt-isa-documentation), which makes the entries of a product too small. So a subblock is rounded in DST first, to
// values that the packer can keep. The pack thread does that next to the math thread's products for the next
// subblock.
constexpr bool rounds_before_pack(uint32_t dfb_id) {
#if defined(ARCH_BLACKHOLE)
    return static_cast<DataFormat>(unpack_src_format[dfb_id]) == DataFormat::Bfp4_b;  // the format in L1
#else
    return false;
#endif
}

#if defined(ARCH_BLACKHOLE) && defined(TRISC_PACK)
namespace ckernel::sfpu {
// The packer's ReLU puts 0 in the place of negative results, so they must not count in the exponent of their row.
inline void calculate_drop_negative() {
    for (int d = 0; d < 8; d++) {
        dst_reg[0] = sfpi::max(sfpi::vFloat(dst_reg[0]), sfpi::vFloat(0.0f));
        dst_reg++;
    }
}
}  // namespace ckernel::sfpu

template <bool is_result>
inline void round_tiles_to_bfp4(uint32_t tiles) {
    for (uint32_t i = 0; i < tiles; ++i) {
#ifdef PACK_RELU
        if constexpr (is_result) {
            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_drop_negative, i, VectorMode::RC);
        }
#endif
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_round_to_bfp,
            (false, 8 /* ITERATIONS */, 3 /* MANT_BITS */),
            i,
            VectorMode::RC);
    }
}
#endif

// Sets the vector unit up for the pack thread. Goes before the init of an activation, which may set up more.
template <uint32_t dfb_id>
FORCE_INLINE void round_before_pack_init() {
    if constexpr (rounds_before_pack(dfb_id)) {
        PACK((SFPU_UNARY_INIT(typecast)));
    }
}

// After an activation from the pack thread. is_result: false for sums that more is added to.
template <uint32_t dfb_id, bool is_result = true>
FORCE_INLINE void round_before_pack([[maybe_unused]] uint32_t tiles) {
    if constexpr (rounds_before_pack(dfb_id)) {
        PACK((round_tiles_to_bfp4<is_result>(tiles)));
        pack_sfpu_end();
    }
}

// In place of tile_regs_wait()
template <uint32_t dfb_id, bool is_result = true>
FORCE_INLINE void wait_and_round_before_pack(uint32_t tiles) {
    if constexpr (rounds_before_pack(dfb_id)) {
        pack_sfpu_begin();
        round_before_pack<dfb_id, is_result>(tiles);
    } else {
        tile_regs_wait();
    }
}
