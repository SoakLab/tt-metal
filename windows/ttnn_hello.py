# SPDX-License-Identifier: Apache-2.0
"""Multiplies two matrices on the card and compares the result with numpy. See README.md for the environment it needs."""

import numpy as np
import ttnn

rng = np.random.default_rng(0)
a = rng.standard_normal((2048, 2048), dtype=np.float32)
b = rng.standard_normal((2048, 2048), dtype=np.float32)

device = ttnn.open_device(device_id=0)
try:
    grid = device.compute_with_storage_grid_size()
    on_card = [ttnn.Tensor(x, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT).to(device) for x in (a, b)]
    product = ttnn.matmul(*on_card, dtype=ttnn.float32)
    result = ttnn.to_layout(product.cpu(), ttnn.ROW_MAJOR_LAYOUT).to_numpy()
finally:
    ttnn.close_device(device)

exact = a @ b
error = np.linalg.norm(result - exact) / np.linalg.norm(exact)
print(f"{grid.x * grid.y} cores, relative error {error:.1e}")
print("Test Passed" if error < 2e-2 else "Test FAILED")
