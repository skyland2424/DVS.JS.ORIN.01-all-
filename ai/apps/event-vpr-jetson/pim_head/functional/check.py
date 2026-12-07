"""Check the packed two-projection controller against independent integer matrix products."""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


def pack(rows, bits):
    values = np.ascontiguousarray(rows, dtype=np.int8).view(np.uint8)
    if bits == 8:
        return values
    return (values[..., ::2] & 15) | ((values[..., 1::2] & 15) << 4)


def check(api, bits):
    limit = (1 << (bits - 1)) - 1
    rng = np.random.default_rng(101 + bits)
    vector = rng.integers(-limit, limit + 1, size=2048, dtype=np.int8)
    first = rng.integers(-limit, limit + 1, size=(1638, 2048), dtype=np.int8)
    second = rng.integers(-limit, limit + 1, size=(2048, 1638), dtype=np.int8)
    source_scale = np.float32(.03125)
    row_scales = rng.uniform(.01, .1, size=1638).astype(np.float32)
    bias = rng.uniform(-1, 1, size=1638).astype(np.float32)
    hidden = (first.astype(np.int32) @ vector.astype(np.int32)).astype(np.float32)
    hidden = np.maximum(hidden * (source_scale * row_scales) + bias, 0)
    scale = hidden.max() / np.float32(limit)
    if scale == 0:
        scale = np.float32(1)
    codes = np.rint(hidden / scale).clip(0, limit).astype(np.int8)
    expected = second.astype(np.int32) @ codes.astype(np.int32)

    # The reference reads 2048 columns per row in both layers. Pad the hidden
    # tail with zeros before packing, including the correct order of INT4 nibbles.
    w1 = pack(first, bits)
    w2 = pack(np.pad(second, ((0, 0), (0, 2048 - 1638))), bits)
    x = pack(vector, bits)
    output = np.empty(2048, dtype=np.int32)
    returned_scale = np.empty(1, dtype=np.float32)
    trace = np.empty(2048 * bits // 8, dtype=np.uint8)
    err = api(bits, x.ctypes.data, source_scale, w1.ctypes.data, w2.ctypes.data,
              row_scales.ctypes.data, bias.ctypes.data, output.ctypes.data,
              returned_scale.ctypes.data, trace.ctypes.data)
    if err:
        raise RuntimeError(f"Controller returned {err} for INT{bits}")
    np.testing.assert_array_equal(trace, pack(np.pad(codes, (0, 2048 - 1638)), bits))
    np.testing.assert_array_equal(returned_scale[0], scale)
    np.testing.assert_array_equal(output, expected)
    print(f"INT{bits}: exact hidden codes, activation scale and all {len(output)} final row sums")


def main():
    if sys.byteorder != "little":
        raise RuntimeError("This controller uses the Jetson little-endian accumulator format.")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "controller.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared",
                        "-fPIC", str(HERE/"controller.cpp"), "-o", str(binary)], check=True)
        lib = ct.CDLL(str(binary))
        api = lib.chained_head
        pointer = ct.c_void_p
        api.argtypes = [ct.c_int, pointer, ct.c_float] + [pointer] * 7
        api.restype = ct.c_int
        quantize_hidden = lib.check_hidden_quantization
        quantize_hidden.argtypes = [ct.c_int, pointer, pointer]
        quantize_hidden.restype = ct.c_float
        for bits in (8, 4):
            hidden = np.zeros(1638, dtype=np.float32)
            codes = np.full(1638 * bits // 8, 255, dtype=np.uint8)
            for peak in (0, np.nextafter(np.float32(0), np.float32(1))):
                hidden[0] = peak
                scale = quantize_hidden(bits, hidden.ctypes.data, codes.ctypes.data)
                np.testing.assert_equal(scale, 1)
                np.testing.assert_array_equal(codes, 0)
            limit = (1 << (bits - 1)) - 1
            hidden[:4] = [0.5, 1.5, 2.5, limit]
            scale = quantize_hidden(bits, hidden.ctypes.data, codes.ctypes.data)
            np.testing.assert_equal(scale, 1)
            np.testing.assert_array_equal(codes, pack(np.rint(hidden).astype(np.int8), bits))
            check(api, bits)


if __name__ == "__main__":
    main()
