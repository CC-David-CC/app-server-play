"""Compare two exact synthetic side answers without any live worker or tokenizer."""

import hashlib
import json
import os
from pathlib import Path
import time

from decode import Decoder
from snapshot import q81

FILES = {
    "prefix.slot": "22b94873b4ac203505760a705b7dd379bf62bb7c076625558ba69934af31a1e0",
    "8326.json": "5f680f3a0fcb2ccb03cad99b099af370947e607e324fcdd36664d1bd62c4be39",
    "8328.json": "2c536d9a5fec2c6096621d4e823c42d335512368cc8eb861d0634decef755d29",
}


def check(folder):
    for file, expected in FILES.items():
        with (folder / file).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Wrong synthetic fixture")


def run(folder, length, expected):
    ids = json.loads((folder / f"{length}.json").read_text())
    start = time.monotonic()
    state = Decoder()
    loaded = time.monotonic()
    n = state.n
    if n != 8305 or state.ids != ids[:n] or len(ids) != length:
        raise ValueError("Wrong prefix")
    for tok in ids[n:]:
        nxt = state.step(tok, predict=state.n == len(ids) - 1)
    first = time.monotonic()
    output = [nxt]
    while output[-1] not in (248044, 248046) and len(output) < 16:
        output.append(state.step(output[-1]))
    now = time.monotonic()
    match = output == [int(v) + 15 for v in expected] + [248046]
    print(
        json.dumps(
            dict(
                kernel="q81" if q81 else "ggml",
                restored=n,
                evaluated=length - n,
                accepted=len(output),
                load_s=round(loaded - start, 3),
                first_s=round(first - start, 3),
                total_s=round(now - start, 3),
                exact=match,
            )
        ),
        flush=True,
    )
    return match


if __name__ == "__main__":
    folder = Path(os.environ["D"])
    check(folder)
    os.environ["SLOT"] = str(folder / "prefix.slot")
    ok = run(folder, 8328, "9881")
    ok = run(folder, 8326, "2115") and ok
    if not ok:
        raise SystemExit(1)
