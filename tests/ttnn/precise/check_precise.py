# SPDX-License-Identifier: Apache-2.0

"""ttnn.precise: python tests/ttnn/precise/check_precise.py, with tt-winblas installed"""

import time

import numpy as np

import ttnn
import ttnn.precise

device = ttnn.open_device(device_id=0)
rng = np.random.default_rng(3)
bad = 0


def check(name, got, a, b, limit):
    global bad
    a, b = a.astype(np.float64), b.astype(np.float64)
    error = float((np.abs(got.astype(np.float64) - a @ b) / (np.abs(a) @ np.abs(b))).max())
    fine = got.shape == (a.shape[0], b.shape[1]) and error < limit
    bad += not fine
    print("ok   " if fine else "WRONG", name, f"{error:.1e}", flush=True)


def tensor(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    t = ttnn.Tensor(x.astype(np.float32), ttnn.float32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.to_layout(t, layout)
    return t if dtype == ttnn.float32 else ttnn.typecast(t, dtype)


def numpy(t):
    return ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT).cpu().to_numpy()


try:
    for shape in ((64, 96, 128), (50, 70, 33), (1000, 777, 500)):
        a, b = rng.standard_normal(shape[:2]).astype(np.float32), rng.standard_normal(shape[1:]).astype(np.float32)
        t = ttnn.precise.matmul(tensor(a), tensor(b))
        fine = list(t.shape) == [shape[0], shape[2]] and t.dtype == ttnn.float32
        check(f"FLOAT32 tensors {shape}", numpy(t) if fine else np.zeros((1, 1)), a, b, 6e-7)
        four = ttnn.precise.matmul(tensor(a[None, None]), tensor(b[None, None], layout=ttnn.ROW_MAJOR_LAYOUT))
        check(f"four dimensions {shape}", numpy(four)[0, 0], a, b, 6e-7)
        x, y = (np.round(v * 32) / 32 for v in (np.clip(a, -3.9, 3.9), np.clip(b, -3.9, 3.9)))  # numbers that BF16 has
        check(f"BFLOAT16 tensors {shape}", numpy(ttnn.precise.matmul(tensor(x, ttnn.bfloat16), tensor(y, ttnn.bfloat16))), x, y, 6e-7)
        for dtype, limit in ((np.float16, 2e-3), (np.float32, 6e-7), (np.float64, 1e-15)):
            x, y = rng.standard_normal(shape[:2]).astype(dtype), rng.standard_normal(shape[1:]).astype(dtype)
            z = ttnn.precise.matmul(x, y, device=device)
            check(f"NumPy {np.dtype(dtype)} {shape}", z if z.dtype == dtype else np.zeros((1, 1)), x, y, limit)
            z = ttnn.precise.to_device(x, device) @ ttnn.precise.to_device(y, device)
            check(f"on the card {np.dtype(dtype)} {shape}", z.numpy(), x, y, limit)
    x, y = (ttnn.precise.to_device(rng.standard_normal((4096, 4096)), device) for _ in range(2))
    for _ in range(3):
        ttnn.synchronize_device(device)
        start = time.perf_counter()
        z = ttnn.precise.matmul(x, y)
        ttnn.synchronize_device(device)
        spent = time.perf_counter() - start
    print(f"FP64 4096 on the card: {1e3 * spent:.1f} ms, {2 * 4096**3 / spent / 1e12:.1f} TFLOPS, {ttnn.precise._library().__name__}")
    print("Test Passed" if not bad else f"{bad} wrong")
finally:
    ttnn.close_device(device)
