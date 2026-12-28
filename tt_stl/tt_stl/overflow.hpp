// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace ttsl {

// Stores a * b, wrapped to 64 bits, in `product` and returns whether the true product does not fit. This is
// __builtin_mul_overflow of GCC and Clang, which MSVC does not have.
inline bool mul_overflow(std::int64_t a, std::int64_t b, std::int64_t& product) {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64)
    std::int64_t high = 0;
    product = _mul128(a, b, &high);
#else
    const std::int64_t high = __mulh(a, b);
    product = static_cast<std::int64_t>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
#endif
    // It fits when the upper half is the sign of the lower half.
    return high != (product >> 63);
#else
    return __builtin_mul_overflow(a, b, &product);
#endif
}

}  // namespace ttsl
