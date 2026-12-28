// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "cross_entropy_bw.hpp"

#include "device/cross_entropy_bw_device_operation.hpp"

namespace ttml::metal {

ttnn::Tensor cross_entropy_bw(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& target_tensor,
    const ttnn::Tensor& grad,
    float scaler,
    const std::optional<ttnn::Tensor>& row_max,
    const std::optional<ttnn::Tensor>& row_recip_sum) {
    // A loss reduced to one value has a gradient of one value, which the kernel multiplies by; anything else is
    // multiplied afterwards, over the whole gradient
    if (grad.dtype() == ttnn::DataType::BFLOAT16 && grad.layout() == ttnn::Layout::TILE && grad.logical_volume() == 1U) {
        return ttnn::prim::ttml_cross_entropy_bw(
            input_tensor, target_tensor, scaler, std::nullopt, row_max, row_recip_sum, grad);
    }
    return ttnn::multiply(
        ttnn::prim::ttml_cross_entropy_bw(input_tensor, target_tensor, scaler, std::nullopt, row_max, row_recip_sum),
        grad);
}

}  // namespace ttml::metal
