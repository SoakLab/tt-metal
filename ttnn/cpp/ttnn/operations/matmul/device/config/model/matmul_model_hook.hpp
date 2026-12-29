// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_candidates.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation_types.hpp"

// The opt-in model selector's entry point (ttnn.CONFIG.matmul_model_config, README.md in this directory).
namespace ttnn::operations::matmul::model {

// The program config the matmul config model picks for this matmul, or nullopt to keep the default selection.
// Called once per matmul by ttnn.matmul / ttnn.linear / ttnn.addmm (bound_matmul) with the inputs and normalized
// attributes (create_matmul_attributes) they pass to the device op, and only when no program config was given.
// ttnn.CONFIG.matmul_model_config: the learned model ranks the configs. Otherwise ttnn.CONFIG.matmul_equation_config:
// the equation alone does, with constants fitted to a p150a (equation_params); it needs no file.
// `open_kernel_config`: given when the caller of the matmul left the compute kernel config open. The equation then also
// chooses the math fidelity and the width of the sums of a bfloat8_b product, and stores the config here if it changes.
// `fuses_activation`: an activation is to be added to the config, so only those are chosen from that can hold one.
// Returns nullopt, without loading anything, when both are off. Never throws.
std::optional<MatmulProgramConfig> model_program_config(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const std::optional<const Tensor>& bias,
    const std::optional<Tensor>& optional_output_tensor,
    const ttnn::prim::MatmulParams& attributes,
    bool fuses_activation = false,
    std::optional<DeviceComputeKernelConfig>* open_kernel_config = nullptr);

// The program config a candidate runs as.
MatmulProgramConfig to_program_config(const Candidate& c);

// What the model selector did on this thread's last matmul: "model: <program config>" or "default: <reason>".
std::string last_pick();

}  // namespace ttnn::operations::matmul::model
