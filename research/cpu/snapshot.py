"""CPU test reader for trusted synthetic two-pass fixtures."""

import ctypes as ct
import json
from pathlib import Path
import os
import struct
import weakref
import numpy as np
from ctypes import c_int as I, c_int64 as L, c_uint64 as U, c_void_p as P

lib = ct.CDLL(str(Path(__file__).with_name("pcc_cpu.so").resolve()))
lib.init_cpu()
lib.load_state.argtypes = [ct.c_char_p, U, U]
lib.state_array.argtypes = [I, I, P, L]
lib.state_array.restype = L
lib.product.argtypes = [I, I, I, P, P, P]
lib.embedding.argtypes = [I, P, P, I]
q81 = many = None
if os.environ.get("PCC_TEST_Q81") == "1":
    engine = ct.CDLL(str(Path(__file__).with_name("q81.so").resolve()))
    q81 = engine.q81_product
    many = engine.q81_many
    many.argtypes = [*lib.product.argtypes, P, I]
    q81.argtypes = lib.product.argtypes
M = Path(os.environ["M"])


class Parent:
    """One verified native snapshot. Only the mutable state is copied per question."""

    def __init__(self, path=None, *, profile=None):
        lib.hold_state.restype = P
        lib.release_parent.argtypes = [P]
        lib.release_parent.restype = None
        lib.parent_array.argtypes = [P, I, I, P, L]
        lib.parent_array.restype = L
        lib.parent_rows.argtypes = [P, I, I, P, I, P]
        lib.clone_parent.argtypes = [P]
        try:
            self.n = load(path, profile=profile)
            self.ptr = lib.hold_state()
            if not self.ptr:
                raise ValueError("Invalid retained state")
            weakref.finalize(self, lib.release_parent, self.ptr)
        finally:
            lib.free_state()
        self.w = GGUF(M / "model/trunk40.gguf")
        self.ple = GGUF(M / "engram/BF16.gguf")
        self.a = adapter()

    def clone(self):
        if lib.clone_parent(self.ptr) != self.n:
            raise RuntimeError("Cannot duplicate parent for export")
        return self.n

    def rows(self, layer, part, indices):
        indices = np.ascontiguousarray(indices, dtype=np.int64)
        if indices.ndim != 1 or indices.size > 4096:
            raise ValueError("Invalid gather")
        out = np.empty((indices.size, 2, 256), "f")
        if lib.parent_rows(
            self.ptr, layer, part, indices.ctypes.data, indices.size, out.ctypes.data
        ):
            raise ValueError("Invalid attention row")
        return out


def array(i, part, dtype="f", *, parent=None):
    def read(dst, count):
        if parent is None:
            return lib.state_array(i, part, dst, count)
        return lib.parent_array(parent.ptr, i, part, dst, count)

    size = read(None, 0)
    if size < 0 or size % np.dtype(dtype).itemsize:
        raise RuntimeError("Invalid state size")
    a = np.empty(size // np.dtype(dtype).itemsize, dtype=dtype)
    if size and read(a.ctypes.data, size) != size:
        raise RuntimeError("Incomplete state array")
    return a


def load(path=None, *, profile=None):
    # Pin the expected producer independently of the file. The CPU preserves its profile.
    config = {
        "cuda": 0x584AD5D63DC9A792,
        "hip": 0x050B29F96D816F9F,
        "p4": 0x4568E90341297E9B,
    }[profile or os.environ.get("PCC_TEST_PROFILE", "cuda")]
    n = lib.load_state(
        os.fsencode(os.environ["SLOT"] if path is None else path),
        0x377E59CEBCF39B2E,
        config,
    )
    if n < 0:
        raise ValueError("Unqualified checkpoint")
    return n


def adapter():
    out = {}
    with open(next((M / "adapter").glob("*.safetensors")), "rb") as f:
        meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start = f.tell()
        for k, d in meta.items():
            if k == "__metadata__" or "compact" in k:
                continue
            a, b = d["data_offsets"]
            f.seek(start + a)
            if d["dtype"] != "BF16":
                raise ValueError(k)
            out[k] = (
                (np.frombuffer(f.read(b - a), "<u2").astype("<u4") << 16)
                .view("f")
                .reshape(d["shape"])
            )
    return out


class GGUF:
    def __init__(self, path):
        self.weights = {}
        self.config = {}
        with open(path, "rb") as f:

            def n(fmt="Q"):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def string():
                return f.read(n()).decode()

            fmts = "BbHhIif?xxQqd"

            def val(t):
                if t == 8:
                    return string()
                if t == 9:
                    u = n("I")
                    length = n()
                    if length > 1000:
                        if u == 8:
                            for _ in range(length):
                                f.seek(n(), 1)
                        else:
                            f.seek(struct.calcsize(fmts[u]) * length, 1)
                        return length
                    return [val(u) for _ in range(length)]
                return n(fmts[t])

            if f.read(8) != b"GGUF\x03\0\0\0":
                raise ValueError("Expected GGUF v3")
            nt, nf = n(), n()
            for _ in range(nf):
                k = string()
                self.config[k] = val(n("I"))
            for _ in range(nt):
                k = string().removesuffix(".weight")
                shape = [n() for _ in range(n("I"))]
                self.weights[k] = (shape, n("I"), n())
            alignment = self.config.get("general.alignment", 32)
            self.start = (f.tell() + alignment - 1) // alignment * alignment
            self.mem = np.memmap(path, mode="r", dtype="u1")

    def vec(self, k):
        shape, dtype, offset = self.weights[k]
        if dtype not in (0, 1, 30):
            raise ValueError((k, dtype))
        v = np.frombuffer(
            self.mem,
            {0: "f", 1: "e", 30: "<u2"}[dtype],
            np.prod(shape),
            self.start + offset,
        )
        if dtype == 30:
            v = (v.astype("<u4") << 16).view("f")
        return v.astype("f", copy=False)

    def row(self, k, idx):
        (cols, rows), dtype, offset = self.weights[k]
        if idx < 0 or idx >= rows:
            raise IndexError(idx)
        a = np.empty(cols, "f")
        stride = {20: cols // 32 * 18, 30: cols * 2}[dtype]
        ptr = self.start + offset + stride * idx
        if ptr + stride > self.mem.size or lib.embedding(
            dtype, self.mem.ctypes.data + ptr, a.ctypes.data, cols
        ):
            raise ValueError((k, dtype))
        return a

    def experts(self, k, x, ids):
        shape, dtype, offset = self.weights[k]
        if (
            many is None
            or tuple(shape) not in {(2048, 512, 256), (512, 2048, 256)}
            or dtype not in (12, 13, 14)
        ):
            raise ValueError("Unsupported expert weights")
        cols, rows, count = shape
        if (
            ids.shape != (8,)
            or ids.dtype.kind not in "ui"
            or np.any(ids < 0)
            or np.any(ids >= 256)
        ):
            raise ValueError("Invalid expert indices")
        ids = np.ascontiguousarray(ids, "i")
        x = np.ascontiguousarray(x, "f")
        size = count * rows * (cols // 256) * {12: 144, 13: 176, 14: 210}[dtype]
        if (
            x.shape not in ((cols,), (8, cols))
            or self.start + offset + size > self.mem.size
        ):
            raise ValueError("Invalid expert batch")
        out = np.empty((8, rows), "f")
        if many(
            dtype,
            cols,
            rows,
            self.mem.ctypes.data + self.start + offset,
            x.ctypes.data,
            out.ctypes.data,
            ids.ctypes.data,
            x.size // cols,
        ):
            raise ValueError("Invalid projection")
        return out

    def mv(self, k, x, idx=None):
        shape, dtype, offset = self.weights[k]
        x = np.ascontiguousarray(x, "f")
        if len(shape) == 1:
            return np.dot(self.vec(k), x)
        cols, rows = shape[:2]
        if cols != x.size:
            raise ValueError((k, cols, x.shape))
        if idx is not None:
            if not (len(shape) == 3 and 0 <= idx < shape[2]):
                raise IndexError(idx)
            offset += (
                int(idx) * rows * (cols // 256) * {12: 144, 13: 176, 14: 210}[dtype]
            )
        if dtype not in (0, 1, 8, 12, 13, 14, 30):
            raise ValueError(dtype)
        a = np.empty(rows, "f")
        product = q81 if q81 and dtype in (12, 13, 14) else lib.product
        if product(
            dtype,
            cols,
            rows,
            self.mem.ctypes.data + self.start + offset,
            x.ctypes.data,
            a.ctypes.data,
        ):
            raise ValueError((k, dtype))
        return a


if __name__ == "__main__":
    print(load())
    print([lib.state_array(-1, p, None, 0) for p in range(6)])
    for i in [0, 9, 10, 14]:
        print(
            i, array(i, -1, "<i8"), [lib.state_array(i, p, None, 0) for p in range(5)]
        )
    print(array(-1, 0, "i")[-18:])
    w = GGUF(M / "model/trunk40.gguf")
    print({k: v[:2] for k, v in w.weights.items() if ".1.ple" in k})
    print(w.row("token_embd", 248045)[:5])
    a = adapter()
    print([k for k in a if "pass" in k][:3], a["meta.cd_omega"])
