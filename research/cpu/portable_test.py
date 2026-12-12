"""Standalone trusted llm-60 fixture test, with no GPU and no tokenizer dependency."""

import hashlib
import json
import os
from pathlib import Path
import time
from decode import Decoder
from snapshot import M


def verify():
    with Path(os.environ["SLOT"]).open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "8020f7be4174a8968f88d8c7eddef5eedae86f1a79226a03389514d675e27d0a"
        ):
            raise ValueError("Wrong request or corrupted synthetic checkpoint")
    for name, size, digest in [
        (
            "model/trunk40.gguf",
            24125226112,
            "a6f2d8a8f9d46b8c6282bbfb1f7c571f1ee75248f41c1c1e403b47fd183e643b",
        ),
        (
            "engram/BF16.gguf",
            40960917760,
            "97379e840b97301df8497727d3d441b5310bc123b69079e0e37256a51c74bdae",
        ),
    ]:
        with (M / name).open("rb") as f:
            data = f.read(1 << 20)
            if f.seek(-(1 << 20), 2) != size - (1 << 20):
                raise ValueError(name)
            if hashlib.sha256(data + f.read()).hexdigest() != digest:
                raise ValueError(name)
    (adapter,) = (M / "adapter").glob("*.safetensors")
    with adapter.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"
        ):
            raise ValueError("Wrong adapter")


def run():
    start = time.monotonic()
    model = Decoder()
    loaded = time.monotonic()
    if model.n != 8322:
        raise ValueError("Wrong token count")
    output = []
    tok = 248069
    for _ in range(12):
        tok = model.step(tok)
        output.append(tok)
        if tok == 248046:
            break
    elapsed = time.monotonic() - start
    print(
        json.dumps(
            dict(
                host=os.uname().nodename,
                reused=8322,
                evaluated=1,
                output=output,
                load_s=round(loaded - start, 3),
                cpu_s=round(elapsed, 3),
            )
        ),
        flush=True,
    )
    if output != [22, 18, 23, 24, 248046]:
        raise RuntimeError("Wrong CPU answer")


if __name__ == "__main__":
    verify()
    run()
    run()
