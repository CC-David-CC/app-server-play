"""Compare every frozen KV row and exported child to the disk reader on llm-60."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from decode import Decoder
from format_regression import check
from reverse import Draft, publish
from snapshot import Parent


def main():
    os.umask(0o077)
    root = Path(os.environ["D"])
    check(root)
    os.environ["SLOT"] = str(root / "prefix.slot")
    cold = Decoder()
    parent = Parent()
    hot = Decoder(parent)
    if cold.n != hot.n or hot.n != 8305 or cold.ids != hot.ids:
        raise ValueError("Wrong prefix")
    checked = 0
    for i in range(14):
        for part in range(2):
            for start in range(0, cold.n, 2048):
                rows = np.arange(start, min(start + 2048, cold.n))
                a = cold.kv[i][part][rows]
                b = hot.kv[i][part][rows]
                if a.tobytes() != b.tobytes():
                    raise ValueError("Wrong attention values")
                checked += len(rows)
    for row in (-1, parent.n):
        try:
            parent.rows(0, 0, [row])
        except ValueError:
            continue
        raise ValueError("Accepted invalid row")
    ids = json.loads((root / "8326.json").read_text())
    draft = Draft()

    def export(state, path):
        rows = []
        for pos in range(state.n, len(ids)):
            token = state.step(ids[pos], predict=pos == len(ids) - 1)
            rows.append(
                draft.project(state, ids[pos + 1] if pos + 1 < len(ids) else token)
            )
        answer = [token]
        while answer[-1] != 248046 and len(answer) < 16:
            answer.append(state.step(answer[-1]))
            rows.append(draft.project(state, answer[-1]))
        if answer != [17, 16, 16, 20, 248046]:
            raise ValueError("Wrong answer")
        publish(state, rows, path)
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").digest()

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        baseline = export(cold, folder / "cold.slot")
        os.environ["SLOT"] = str(folder / "absent.slot")
        for i in range(2):
            if baseline != export(
                hot if not i else Decoder(parent), folder / f"{i}.slot"
            ):
                raise ValueError("Child bytes differ")
    print(json.dumps(dict(rows=checked, invalid_rejected=2, identical_exports=2)))


if __name__ == "__main__":
    main()
