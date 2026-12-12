"""A bounded two-pass CPU extension. Only the native writer constructs a GPU slot."""

import struct

import numpy as np
from decode import MAX_TAIL
from reverse import extend, payload
from snapshot import lib, load

HEADER = struct.Struct("<8sII32s")
TAG = b"PCCEXT01"


def layout(start, end):
    count = end - start
    if not 4 <= start < end <= 321024 or count > MAX_TAIL:
        raise ValueError("Invalid extension length")
    # ids, GDN, PLE, tails, q8 keys and values, their half scales, indexer rows
    return [
        ("<i4", end),
        ("<f4", 92209152 // 4),
        ("<f4", 8192 * 9),
        ("<f4", 14 * 3 * 128),
        ("i1", 15 * 2 * count * 2 * 256),
        ("<f2", 15 * 2 * count * 2 * 4),
        ("<f4", 14 * (end // 4 - start // 4) * 128),
    ]


def save(path, base, model, rows):
    start = base["length"]
    fields = layout(start, model.n)
    arrays = payload(model, rows, start)
    with path.open("xb") as out:
        out.write(HEADER.pack(TAG, start, model.n, bytes.fromhex(base["sha256"])))
        for (dtype, count), a in zip(fields, arrays, strict=True):
            if a.dtype != np.dtype(dtype) or a.size != count:
                raise ValueError("Unexpected native array layout")
            out.write(memoryview(a.ravel()).cast("B"))


def restore(parent, path, dest, record, tokens):
    start, end = record["base"]["length"], record["length"]
    fields = layout(start, end)
    arrays = []
    with path.open("rb") as f:
        if f.read(HEADER.size) != HEADER.pack(
            TAG, start, end, bytes.fromhex(record["base"]["sha256"])
        ):
            raise ValueError("Wrong extension parent")
        for dtype, count in fields:
            a = np.fromfile(f, dtype=dtype, count=count)
            if a.size != count or not np.isfinite(a).all():
                raise ValueError("Incomplete or invalid extension")
            arrays.append(a)
        if f.read(1) or arrays[0].tolist() != tokens[:end]:
            raise ValueError("Unexpected extension content")
    try:
        if load(parent) != start:
            raise ValueError("Wrong native parent")
        extend(dest, arrays)
    finally:
        lib.free_state()
