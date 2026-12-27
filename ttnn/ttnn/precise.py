# SPDX-License-Identifier: Apache-2.0

"""Matrix products in FP16, FP32 and FP64, about as exact as those of a processor.

    import ttnn.precise

    c = ttnn.precise.matmul(a, b)                 # floating point tensors on the card; the result is FLOAT32
    c = ttnn.precise.matmul(x, y, device=device)  # NumPy arrays of float16, float32 or float64, of any size

    p = ttnn.precise.to_device(x, device)         # a matrix that stays on the card, in FP64 too
    q = ttnn.precise.to_device(y, device)
    r = (p @ q).numpy()

ttnn.matmul is several times faster and right to two or three digits, which is enough for most neural networks. This is for
what needs more: solving equations, statistics, simulations.

The products come from tt-winblas, a package of its own."""

import ttnn

_FORMATS = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b


def _library():
    try:
        import tt_winblas
    except ImportError as error:
        raise ImportError("ttnn.precise needs the package tt-winblas") from error
    return tt_winblas


def _matrix(t):
    """A tensor as a matrix of the library, with FP32 numbers in tiles, in DRAM and with zeros up to whole tiles"""
    shape = list(t.shape)
    if len(shape) < 2 or any(n != 1 for n in shape[:-2]):
        raise ValueError(f"ttnn.precise.matmul multiplies single matrices, not tensors of shape {shape}")
    if t.dtype not in _FORMATS:
        raise TypeError(f"ttnn.precise.matmul takes floating point tensors, not {t.dtype}")
    if t.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError("the tensors have to be on the card")
    t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    if t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        t = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
    if t.dtype != ttnn.float32:
        t = ttnn.typecast(t, ttnn.float32)
    if shape[-2] % 32 or shape[-1] % 32:
        t = ttnn.fill_implicit_tile_padding(t, 0.0)
    return _library().Matrix(t, shape[-2:], "float32")


def to_device(x, device):
    """A NumPy matrix of float16, float32 or float64 on the card. `p @ q` is the product of two, `p.numpy()` fetches one."""
    return _library().to_device(x, device)


def matmul(input_tensor_a, input_tensor_b, *, device=None, out=None, exact=False):
    """a @ b of two tensors, two matrices from to_device() or two NumPy arrays; the result is of the same kind. Only
    NumPy arrays need a `device`, and can have an `out`. `exact`: for FP16, see tt_winblas.matmul()"""
    tensors = [isinstance(x, ttnn.Tensor) for x in (input_tensor_a, input_tensor_b)]
    if not any(tensors):
        return _library().matmul(input_tensor_a, input_tensor_b, device=device, out=out, exact=exact)
    if not all(tensors) or device is not None or out is not None:
        raise TypeError("a tensor is multiplied with another tensor, without device and out")
    left, right = _matrix(input_tensor_a), _matrix(input_tensor_b)
    product = _library().matmul(left, right)
    shape = [*list(input_tensor_a.shape)[:-2], *product.shape]
    return ttnn.reshape(product.tensor, ttnn.Shape(shape), ttnn.Shape([*shape[:-2], *(-(-n // 32) * 32 for n in shape[-2:])]))
