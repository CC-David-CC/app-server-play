"""Compare direct CPU extensions with full native exports on two synthetic parents."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from decode import Decoder
import extension
from format_regression import check
from load_profile import HASH
from reverse import Draft, publish
from snapshot import Parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exercise(slot, suffix, expected):
    os.environ["SLOT"] = str(slot)
    parent = Parent()
    state = Decoder(parent)
    draft = Draft()
    rows = []
    for i, tok in enumerate(suffix):
        nxt = state.step(tok, predict=i + 1 == len(suffix))
        rows.append(draft.project(state, suffix[i + 1] if i + 1 < len(suffix) else nxt))
    answer = [nxt]
    while answer[-1] != 248046 and len(answer) < 16:
        answer.append(state.step(answer[-1]))
        rows.append(draft.project(state, answer[-1]))
    if answer != expected + [248046]:
        raise ValueError("Bad answer")
    base = dict(length=parent.n, sha256=sha(slot))
    record = dict(base=base, length=state.n)
    with tempfile.TemporaryDirectory(dir=os.environ["H"]) as work:
        root = Path(work)
        full, part, resumed = (
            root / f for f in ("full.slot", "child.delta", "resume.slot")
        )
        start = time.monotonic()
        publish(state, rows, full)
        original = time.monotonic()
        extension.save(part, base, state, rows)
        saved = time.monotonic()
        extension.restore(slot, part, resumed, record, state.ids)
        end = time.monotonic()
        if sha(full) != sha(resumed):
            raise ValueError("Inexact reconstruction")
        print(
            json.dumps(
                dict(
                    parent=parent.n,
                    count=state.n - parent.n,
                    full_bytes=full.stat().st_size,
                    delta_bytes=part.stat().st_size,
                    full_s=round(original - start, 3),
                    delta_s=round(saved - original, 3),
                    rebuild_s=round(end - saved, 3),
                    identical=True,
                )
            ),
            flush=True,
        )
        with part.open("r+b") as f:
            f.truncate(part.stat().st_size - 1)
        try:
            extension.restore(slot, part, root / "bad.slot", record, state.ids)
        except ValueError:
            if (root / "bad.slot").exists():
                raise RuntimeError("Partial publication")
        else:
            raise RuntimeError("Accepted truncated extension")


if __name__ == "__main__":
    os.umask(0o077)
    short = Path(os.environ["D"])
    check(short)
    exercise(
        short / "prefix.slot",
        json.loads((short / "8326.json").read_text())[8305:],
        [17, 16, 16, 20],
    )
    long = Path(os.environ["FLEET"])
    if (
        sha(long / "long.slot") != HASH
        or sha(long / "tasks.json")
        != "c8b646a0449bff01e8ff68674ee02a810c933d36bb1af90d97f764530f9bd573"
    ):
        raise ValueError("Unexpected fixture")
    task = json.loads((long / "tasks.json").read_text())["llm-49"]
    exercise(long / "long.slot", task["question"], task["expected"])
