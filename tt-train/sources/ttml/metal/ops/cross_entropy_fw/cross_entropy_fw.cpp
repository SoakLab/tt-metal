// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "cross_entropy_fw.hpp"

#include "device/cross_entropy_fw_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor cross_entropy_fw(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& target_tensor,
    const std::optional<ttnn::Tensor>& row_max,
    const std::optional<ttnn::Tensor>& row_recip_sum) {
    auto result =
        ttnn::prim::ttml_cross_entropy_fw(input_tensor, target_tensor, std::nullopt, row_max, row_recip_sum);
    return result;
}

}  // namespace ttml::metal
