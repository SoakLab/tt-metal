// SPDX-FileCopyrightText: © 2026 SoakLab
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::data_movement {

// True for a TILE tensor of 32x32 tiles that are stored transposed (`transpose_tile` of Tile). Matmul transposes them
// back; the kernels of untilize and reshape read every tile as a normal one.
bool has_transposed_tiles(const ttnn::Tensor& tensor);

// A copy of an interleaved tensor with transposed tiles on normal ones, in the same place and with the same shapes.
// A block float `dtype` shares its exponents along the rows of a tile, so its values are rounded once more; pass
// BFLOAT16 to keep those of a BFLOAT8_B tensor. The copy runs on the whole grid.
ttnn::Tensor on_normal_tiles(const ttnn::Tensor& tensor, tt::tt_metal::DataType dtype);

}  // namespace ttnn::operations::data_movement
