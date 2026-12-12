"""Compare native CPU buffers after a fork with independent decoding of the same IDs."""

import json
import os
from pathlib import Path

import numpy as np
from decode import Decoder
from format_regression import check
from snapshot import Parent


def same(left, right):
    if left.ids != right.ids or left.n != right.n or left.closed != right.closed:
        raise AssertionError("Token frontier changed")

    def exact(a, b):
        if np.shares_memory(a, b) or a.tobytes() != b.tobytes():
            raise AssertionError("Shared writable memory or divergent decoder state")

    for name in ("states", "history", "tails", "hidden"):
        exact(getattr(left, name), getattr(right, name))
    for a, b in zip(left.kv, right.kv, strict=True):
        for j in (0, 1):
            count = left.n - a[j].n
            exact(a[j].tail[:count], b[j].tail[:count])
        exact(a[2][: left.n // 4], b[2][: right.n // 4])


def extend(state, ids):
    if state.ids != ids[: state.n] or len(ids) <= state.n:
        raise ValueError("Unrelated test fixture")
    for i in range(state.n, len(ids)):
        token = state.step(ids[i], predict=i + 1 == len(ids))
    return token


def main():
    folder = Path(os.environ["D"])
    check(folder)
    parent = Parent(folder / "prefix.slot")
    ids = json.loads((folder / "8326.json").read_text())
    base = Decoder(parent)
    extend(base, ids[: parent.n + 7])
    frozen = base.fork()
    same(base, frozen)
    for final in (ids, ids[:-1] + [ids[-1] + 1]):
        branch = base.fork()
        fresh = Decoder(parent)
        if extend(branch, final) != extend(fresh, final):
            raise AssertionError("Prediction changed")
        same(branch, fresh)
        same(base, frozen)
    print("Two forks matched independent decoding and preserved the shared parent")


if __name__ == "__main__":
    main()
