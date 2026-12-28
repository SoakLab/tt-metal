// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::cross_entropy_bw::device {

struct CrossEntropyBackwardParams {
    const float scaler{1.0F};
};

struct CrossEntropyBackwardInputs {
    const ttnn::Tensor& input;
    const ttnn::Tensor& target;

    std::optional<ttnn::Tensor> preallocated_output;
    // Per row of the input: its largest value (BFLOAT16) and 1 / sum(exp(x - max)) (FLOAT32), in TILE tensors of the
    // shape of the loss, (N, 1, H, 1). cross_entropy_fw writes them if given, and cross_entropy_bw then starts from them
    // instead of reading every row twice more.
    std::optional<ttnn::Tensor> row_max;
    std::optional<ttnn::Tensor> row_recip_sum;
    // The gradient of the loss, one BFLOAT16 value in a TILE tensor: if given, the kernel multiplies by it, instead of
    // a multiply over the whole gradient afterwards
    std::optional<ttnn::Tensor> grad_scale;
};

using operation_attributes_t = CrossEntropyBackwardParams;
using tensor_args_t = CrossEntropyBackwardInputs;

using tensor_return_value_t = ttnn::Tensor;
using spec_return_value_t = tt::tt_metal::TensorSpec;

}  // namespace ttml::metal::ops::cross_entropy_bw::device
