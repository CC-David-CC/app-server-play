"""Time two independent PCC requests in order, then overlap CPU A with GPU B."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic as now

LIMIT = 64
STOP = (248046, 248044)
HEADER = struct.Struct("!QII32s")
MAX_BYTES = 512 << 20
BLOCK = 1 << 20


def fingerprint(ids):
    return hashlib.sha256(struct.pack(f"!{len(ids)}I", *ids)).digest()


def read_exact(reader, n):
    buf = bytearray()
    while len(buf) < n:
        part = reader.read(n - len(buf))
        if not part:
            raise EOFError("Short transfer")
        buf.extend(part)
    return buf


def send(writer, path, ids):
    size = path.stat().st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Unexpected slot size")
    writer.write(HEADER.pack(size, len(ids), ids[-1], fingerprint(ids)))
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(BLOCK):
            writer.write(block)
            digest.update(block)
    writer.write(digest.digest())
    writer.flush()
    return size


def receive(reader, path):
    size, length, token, identity = HEADER.unpack(read_exact(reader, HEADER.size))
    if not 0 < size <= MAX_BYTES or length != 8192 or token >= 248320:
        raise ValueError("Unexpected fixture")
    digest = hashlib.sha256()
    with path.open("xb") as output:
        while size:
            block = read_exact(reader, min(BLOCK, size))
            digest.update(block)
            output.write(block)
            size -= len(block)
    if digest.digest() != read_exact(reader, 32):
        raise ValueError("Corrupt checkpoint")
    return token, identity


def answer(path, token, identity, writer):
    from decode import Decoder
    from snapshot import Parent

    start = now()
    model = Decoder(Parent(path, profile="cuda"))
    if model.n != 8191 or fingerprint(model.ids + [token]) != identity:
        raise ValueError("CPU restored another prompt")
    writer.write(b"D")
    writer.flush()
    loaded = now()
    out = []
    for _ in range(LIMIT):
        token = model.step(token)
        out.append(token)
        if token in STOP:
            break
    return {"tokens": out, "restore_s": loaded - start, "decode_s": now() - loaded}


def serve(reader, writer):
    """Use only on a private authenticated channel with a trusted synthetic writer."""
    import decode  # noqa: F401

    writer.write(b"R")
    writer.flush()
    while True:
        command = reader.read(1)
        if not command or command == b"Q":
            return
        if command != b"A":
            raise ValueError("Unexpected command")
        start = now()
        with tempfile.TemporaryDirectory(prefix="paired-") as directory:
            path = Path(directory) / "in.slot"
            token, identity = receive(reader, path)
            rx = now() - start
            result = answer(path, token, identity, writer)
            writer.write(json.dumps(dict(rx_s=rx, **result)).encode() + b"\n")
            writer.flush()


def offload(reader, writer, path, ids, start):
    writer.write(b"A")
    size = send(writer, path, ids)
    if read_exact(reader, 1) != b"D":
        raise ValueError("Missing decoder receipt")
    decoding = now() - start
    result = json.loads(reader.readline(4096))
    return dict(slot_bytes=size, decoding_s=decoding, a_s=now() - start, **result)


def prompt(tk, size, label, value):
    def enc(s):
        return tk.encode(s, parse_special=True)

    head = enc(f"<|im_start|>user\n{label} ledger. Remember the reference.\n")
    data = enc(
        "".join(
            f"Line {i:05d}. Reading {i * 41 % 943} units. Normal.\n"
            for i in range(size // 10)
        )
    )
    tail = enc(
        "\nEnd ledger. Reply only READY.<|im_end|>\n<|im_start|>assistant\n"
        "<think></think>READY<|im_end|>\n<|im_start|>user\n"
        "What was the reference? Reply with just the digits and preserve spaces."
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    intro = head + data[:401] + enc(f"\nIMPORTANT. The reference is {value}.\n")
    ids = intro + data[401 : 401 + size - len(intro) - len(tail)] + tail
    if len(ids) != size:
        raise ValueError("Fixture length")
    return ids


def generate(call, ids, prefill=False):
    mode = "0 prefill=1" if prefill else str(LIMIT)
    out, stats = call(f"GEN {mode} " + ",".join(map(str, ids)), "DONE ")
    if (
        int(stats[8])
        or int(stats[2]) != len(ids)
        or int(stats[14]) != len(ids)
        or int(stats[1]) != len(out)
        or (prefill and out)
    ):
        raise ValueError(f"Unexpected GPU accounting {stats}")
    return out


def trial(call, pool, endpoints, path, a, b, split):
    start = now()
    first = generate(call, a, prefill=split)
    prefill = now() - start
    if split:
        _, saved = call(f"SAVE {path}", "SAVED ")
        if int(saved[1]) != len(a) - 1:
            raise ValueError("Wrong prefill length")
        saved_at = now() - start
        future = pool.submit(offload, *endpoints, path, a, start)
    ready = now() - start
    second = generate(call, b)
    b_s = now() - start
    if split:
        detail = future.result()
        first = detail.pop("tokens")
        detail.update(
            prefill_s=prefill,
            save_s=saved_at - prefill,
            reused=len(a) - 1,
            evaluated=1,
        )
        path.unlink()
    else:
        detail = {"a_s": prefill}
    metrics = dict(**detail, b_start_s=ready, b_s=b_s, pair_s=max(detail["a_s"], b_s))
    return (first, second), metrics


def compare(reader, writer, repeats=3, second_size=32768):
    from split import M, Tokenizer, isolated

    if read_exact(reader, 1) != b"R":
        raise ValueError("Missing CPU reader")
    tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    b = prompt(tk, second_size, "Blue", "3598")
    cases = ("7821", "2976 8531 4602 0734 9730 1508 6249 3461")
    reset = tk.encode("Independent control. " * 30, parse_special=True)
    for name in ("PCC_CHECKPOINT_DIRECTORY", "PCC_CHECKPOINT_BUDGET_BYTES"):
        os.environ.pop(name, None)
    with (
        tempfile.TemporaryDirectory(prefix="paired-") as directory,
        ThreadPoolExecutor(1) as pool,
    ):
        root = Path(directory)
        with isolated(root) as call:
            generate(call, reset, prefill=True)
            call(f"SAVE {root}/reset.slot", "SAVED ")
            for index in range(repeats):
                for j, value in enumerate(cases):
                    a = prompt(tk, 8192, "Red", value)
                    matches = {}
                    row = {
                        "index": index,
                        "a": len(a),
                        "b": len(b),
                        "case": ("short", "copy")[j],
                    }
                    for split in (
                        (False, True) if (index + j) % 2 == 0 else (True, False)
                    ):
                        call(f"RESTORE {root}/reset.slot", "RESTORED ")
                        key = "overlap" if split else "serial"
                        matches[key], metrics = trial(
                            call, pool, (reader, writer), root / "a.slot", a, b, split
                        )
                        row[key] = {k: round(v, 4) for k, v in metrics.items()}
                    control = matches["serial"]
                    row["outputs"] = list(map(len, control))
                    row["match"] = matches["overlap"] == control
                    row["correct"] = all(
                        ids and ids[-1] in STOP and tk.decode(ids[:-1]) == expected
                        for ids, expected in zip(control, (value, "3598"))
                    )
                    print("PAIR", json.dumps(row), flush=True)
                    if not row["match"] or not row["correct"]:
                        raise RuntimeError(f"Unexpected synthetic answers {matches}")
    writer.write(b"Q")
    writer.flush()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--second-size", type=int, choices=(32768, 131072), default=32768
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="command starting the trusted reader"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one paired trial is required")
    if not args.command:
        serve(sys.stdin.buffer, sys.stdout.buffer)
    else:
        with subprocess.Popen(args.command, stdin=-1, stdout=-1) as proc:
            compare(proc.stdout, proc.stdin, args.repeats, args.second_size)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("CPU reader failed")
