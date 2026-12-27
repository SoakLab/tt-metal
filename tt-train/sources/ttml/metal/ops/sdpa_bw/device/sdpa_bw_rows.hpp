// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ttml::metal::ops::sdpa_bw::device {

// Tile rows that share one DRAM stream in the SDPA backward kernels without a causal mask. TTML_SDPA_BW_ROWS overrides
// it (1 = the one-row kernels). Read once: the value is not part of the program cache key.
inline uint32_t sdpa_bw_rows_per_pass() {
    static const uint32_t rows = [] {
        const char* text = std::getenv("TTML_SDPA_BW_ROWS");
        const int value = text != nullptr ? std::atoi(text) : 8;
        return value < 4 ? 1U : static_cast<uint32_t>(std::min(value, 16) / 4 * 4);  // the kernels take whole blocks of 4
    }();
    return rows;
}

}  // namespace ttml::metal::ops::sdpa_bw::device
