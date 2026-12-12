"""Time the synthetic 128K fixture only. Never drop the system's caches."""

import hashlib
import json
import os
from pathlib import Path
import resource
import time
import decode

HASH = "347310115f6f3fed2413cb76ec1030cceba1d1949225b9d3bd7e0086e9bee861"


def counters():
    io = {
        k: int(v)
        for k, v in (
            r.split(":") for r in Path("/proc/self/io").read_text().splitlines()
        )
    }
    return (
        time.perf_counter(),
        io["read_bytes"],
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def measure():
    original = decode.load
    mark = []

    def read():
        mark.append(counters())
        n = original()
        mark.append(counters())
        return n

    t, d, _ = counters()
    decode.load = read
    try:
        model = decode.Decoder()
    finally:
        decode.load = original
    end, after, peak = counters()
    if model.n != 131072:
        raise ValueError("Wrong fixture")
    (started, before, _), (parsed, read_end, native_peak) = mark
    return dict(
        setup_s=round(started - t, 3),
        read_verify_s=round(parsed - started, 3),
        copy_release_s=round(end - parsed, 3),
        total_s=round(end - t, 3),
        read_mib=round((read_end - before) / 2**20, 2),
        other_read_mib=round((after - d - read_end + before) / 2**20, 2),
        native_peak_mib=native_peak // 1024,
        peak_mib=peak // 1024,
    )


def main():
    fixture = Path(os.environ["FLEET"]) / "long.slot"
    if (
        fixture.is_symlink()
        or fixture.stat().st_size != 2497184668
        or fixture.stat().st_nlink != 1
    ):
        raise ValueError("Expected private synthetic checkpoint")
    os.environ["SLOT"] = str(fixture)
    with fixture.open("rb") as f:
        t = time.perf_counter()
        if hashlib.file_digest(f, "sha256").hexdigest() != HASH:
            raise ValueError("Not the verified 128K fixture")
        print(
            json.dumps(dict(catalog_hash_s=round(time.perf_counter() - t, 3))),
            flush=True,
        )
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    for trial in ("cold_requested", "repeat"):
        print(json.dumps(dict(trial=trial, **measure())), flush=True)


if __name__ == "__main__":
    main()
