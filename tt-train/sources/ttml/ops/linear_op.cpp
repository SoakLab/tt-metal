// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "linear_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/compute_kernel_config.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/moreh/moreh_linear_backward/moreh_linear_backward.hpp"
#include "ttnn/types.hpp"
#include "ttnn_fixed/matmuls.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

using namespace tt::constants;

namespace ttml::ops {

void ttnn_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    const auto& tensor_value = tensor->get_value();
    auto volume_without_features =
        tensor_value.logical_volume() / static_cast<uint64_t>(tensor_value.logical_shape()[-1]);
    auto reshaped_tensor = ttnn::reshape(
        tensor_value, ttnn::Shape({static_cast<uint32_t>(volume_without_features), tensor_value.logical_shape()[-1]}));

    auto reshaped_grad = ttnn::reshape(
        out->get_grad(),
        ttnn::Shape({static_cast<uint32_t>(volume_without_features), out->get_grad().logical_shape()[-1]}));
    // Each gradient is a full matmul. Compute only the ones that are kept: with LoRA the base weight is frozen,
    // and its gradient is as large as the weight itself.
    if (bias && bias->get_requires_grad()) {
        // ttnn's reduction, with the same FP32 accumulation, takes a third of moreh_sum's time for 8192 x 768
        auto reshaped_bias_grad = ttnn_fixed::sum_ttnn(reshaped_grad, /* axis */ 0, /* keep_dim */ true);
        auto bias_grad = ttnn::reshape(reshaped_bias_grad, bias->get_value().logical_shape());
        bias->add_grad(bias_grad);
    }
    if (tensor->get_requires_grad()) {
        auto reshaped_tensor_grad =
            ttnn_fixed::matmul(reshaped_grad, weight->get_value(), /* transpose_a */ false, /* transpose_b */ false);
        tensor->add_grad(ttnn::reshape(reshaped_tensor_grad, tensor_value.logical_shape()));
    }
    if (weight->get_requires_grad()) {
        auto reshaped_weight_grad =
            ttnn_fixed::matmul(reshaped_grad, reshaped_tensor, /* transpose_a */ true, /* transpose_b */ false);
        weight->add_grad(ttnn::reshape(reshaped_weight_grad, weight->get_value().logical_shape()));
    }
}

void moreh_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    auto tensor_grad = ttnn::empty_like(tensor->get_value());
    auto weight_grad = ttnn::empty_like(weight->get_value());

    auto res = ttnn::moreh_linear_backward(
        out->get_grad(),
        tensor->get_value(),
        weight->get_value(),
        /* are required outputs */ std::vector<bool>{true, true, bias != nullptr},
        bias != nullptr ? std::optional<ttnn::Tensor>(bias->get_value()) : std::optional<ttnn::Tensor>(std::nullopt),
        tensor_grad,
        weight_grad,
        bias ? std::optional<ttnn::Tensor>(ttnn::empty_like(bias->get_value()))
             : std::optional<ttnn::Tensor>(std::nullopt),
        /* input_grad_mem_config */ std::nullopt,
        /* weight_grad_mem_config */ std::nullopt,
        /* bias_grad_mem_config */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul());

    if (!res[0].has_value()) {
        throw std::runtime_error("Tensor gradient is not available");
    }
    tensor->add_grad(res[0].value());

    if (!res[1].has_value()) {
        throw std::runtime_error("Weight gradient is not available");
    }
    weight->add_grad(res[1].value());

    if (res[2].has_value()) {
        bias->add_grad(res[2].value());
    }
}

autograd::TensorPtr linear_op(
    const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight, const autograd::TensorPtr& bias) {
    auto out = autograd::create_tensor();

    out->set_value(ttnn::linear(
        tensor->get_value(),
        weight->get_value(),
        bias != nullptr ? std::optional<ttnn::Tensor>(bias->get_value()) : std::optional<ttnn::Tensor>(std::nullopt),
        /* transpose_a */ false,
        /* tranpose_b */ true,
        /* memory_config */ std::nullopt,
        /* dtype */ std::nullopt,
        /* program_config */ std::nullopt,
        /* activation */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul(),
        /* core_grid */ ttnn_fixed::matmul_core_grid(tensor->get_value())));

    autograd::GradFunction grad = [weight, bias, tensor, out]() {
        auto tensor_shape = tensor->get_value().logical_shape();
        auto grad_shape = out->get_grad().logical_shape();
        ttnn_linear_backward(tensor, weight, bias, out);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor, bias));
    return out;
}

}  // namespace ttml::ops
