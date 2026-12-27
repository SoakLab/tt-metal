# SPDX-License-Identifier: Apache-2.0
"""Trains a network of two layers on the card to give the sine of its input. See README.md for the environment it needs."""

import numpy as np
import ttnn
import ttml
from ttml.modules import AbstractModuleBase, LinearLayer


class Network(AbstractModuleBase):
    def __init__(self):
        super().__init__()
        self.first = LinearLayer(32, 128)
        self.last = LinearLayer(128, 32)

    def forward(self, x):
        return self.last(ttml.ops.unary.relu(self.first(x)))


def on_card(x):
    return ttml.autograd.Tensor.from_numpy(x.astype(np.float32), layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16)


context = ttml.autograd.AutoContext.get_instance()
context.open_device()
try:
    ttml.manual_seed(0)
    model = Network()
    optimizer = ttml.optimizers.AdamW(model.parameters(), ttml.optimizers.AdamWConfig.make(3e-3, 0.9, 0.999, 1e-8, 0.0))
    rng = np.random.default_rng(0)
    losses = []
    for step in range(200):
        x = rng.uniform(-2, 2, (1, 1, 1024, 32))
        optimizer.zero_grad()
        loss = ttml.ops.loss.mse_loss(model(on_card(x)), on_card(np.sin(x)), ttml.ops.ReduceType.MEAN)
        losses.append(float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]))
        loss.backward(False)
        context.reset_graph()
        optimizer.step()
finally:
    context.close_device()

print(f"loss {losses[0]:.3f} at the first step, {losses[-1]:.4f} at the last")
print("Test Passed" if losses[-1] < losses[0] / 10 else "Test FAILED")
