"""Check GPU-style CPU products against independent GGML weight expansion."""

import numpy as np
from snapshot import GGUF, M, lib, q81


def quantized(x):
    blocks = x.reshape(-1, 32)
    scale = np.max(abs(blocks), axis=1, keepdims=True) / np.float32(127)
    raw = blocks / np.where(scale == 0, 1, scale)
    mag = np.floor(abs(raw).astype("d") + 0.5)
    return (np.copysign(mag, raw) * scale.astype("e").astype("d")).ravel()


def main():
    if not __debug__ or q81 is None:
        raise ValueError("Enable validation and PCC_TEST_Q81")
    weights = GGUF(M / "model/trunk40.gguf")
    gen = np.random.default_rng(71)
    for dtype, stride in [(12, 144), (13, 176), (14, 210)]:
        for cols in (256, 2048):
            n = 161
            shape, _, offset = next(
                v for v in weights.weights.values() if v[1] == dtype and len(v[0]) == 3
            )
            assert np.prod(shape) * stride // 256 >= n * stride * cols // 256
            ptr = weights.mem.ctypes.data + weights.start + offset
            expanded = np.empty((n, cols), "f")
            for i in range(n):
                assert (
                    lib.embedding(
                        dtype,
                        ptr + i * stride * cols // 256,
                        expanded[i].ctypes.data,
                        cols,
                    )
                    == 0
                )
            expanded = expanded.astype("d")
            inputs = [
                np.zeros(cols, "f"),
                np.full(cols, -2, "f"),
                gen.standard_normal(cols).astype("f"),
            ]
            inputs[-1][:32] = 0
            inputs[-1][32:64] = np.array([-127, 127, 0.5, -0.5, 1.5, -1.5, 2, 3] * 4)
            output = np.empty(n, "f")
            for x in inputs:
                assert q81(dtype, cols, n, ptr, x.ctypes.data, output.ctypes.data) == 0
                ref = expanded @ quantized(x)
                np.testing.assert_allclose(output, ref, rtol=4e-5, atol=3e-5)
            print("PASS", dtype, cols, n * len(inputs))
    indices = np.array([255, 0, 1, 71, 87, 91, 127, 176], dtype="i")
    for dtype in (12, 13, 14):
        key = next(
            k for k, v in weights.weights.items() if v[1] == dtype and len(v[0]) == 3
        )
        cols = weights.weights[key][0][0]
        batch = gen.standard_normal((8, cols)).astype("f")
        for inputs in (batch[0], batch):
            reference = np.array(
                [
                    weights.mv(key, vec, idx)
                    for idx, vec in zip(indices, np.broadcast_to(inputs, batch.shape))
                ]
            )
            np.testing.assert_array_equal(
                weights.experts(key, inputs, indices), reference
            )
        for invalid in (-1, 256):
            bad = indices.copy()
            bad[1] = invalid
            with np.testing.assert_raises(ValueError):
                weights.experts(key, batch, bad)
        print("BATCH PASS", dtype)
    x[0] = float("nan")
    assert q81(dtype, cols, n, ptr, x.ctypes.data, output.ctypes.data) != 0


if __name__ == "__main__":
    main()
