"""Read local engine identities and count files without changing live cache state."""

import hashlib
import json
import os
from pathlib import Path
from collections import Counter
import socket
import struct


def codec(path):
    with path.open("rb") as f:
        header = f.read(12)
    if len(header) == 12 and header[:8] == b"STRSESS\x01":
        return "STRSESS-" + str(struct.unpack("<I", header[8:])[0])
    if len(header) == 12 and header[:4] == b"qsgg":
        return "GGSQ-" + str(struct.unpack("<I", header[4:8])[0])
    return "unknown"


def compatible(src, dst):
    # A file header alone never proves state compatibility.
    required = {
        "engine",
        "format",
        "passes",
        "adapter",
        "coda",
        "kv",
        "context",
        "mtp",
        "weights",
        "builds",
    }
    if not (required <= src.keys() and required <= dst.keys()) or src != dst:
        return False
    if (
        not all(src[k] for k in required - {"adapter", "coda", "mtp"})
        or src["mtp"] is None
    ):
        return False
    if src["passes"] > 1 and (not src["adapter"] or not src["coda"]):
        return False
    return (src["engine"], src["format"]) in {
        ("llama.cpp", "GGSQ-4"),
        ("PCC", "STRSESS-1"),
    }


def inspect_files(directory):
    counts = Counter()
    size = 0
    if directory:
        for slot in Path(directory).glob("*.slot"):
            if slot.is_symlink() or not slot.is_file():
                continue
            try:
                fmt = codec(slot)
                size += slot.stat().st_size
            except FileNotFoundError:
                continue
            counts[fmt] += 1
    return dict(files=dict(counts), bytes=size)


def inspect_process(proc):
    if proc.stat().st_uid != os.getuid():
        return
    exe = (proc / "exe").readlink().name
    if exe not in ("pcc-qwen4-q4", "strata", "llama-server"):
        return
    argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")

    def arg(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    cpu = exe == "llama-server"
    if cpu and not arg("--ple") or not cpu and not arg("--loop-passes"):
        return
    env = next(
        (
            line.split(b"=", 1)[1].decode()
            for line in (proc / "environ").read_bytes().split(b"\0")
            if line.startswith(b"PCC_CHECKPOINT_DIRECTORY=")
        ),
        None,
    )
    folder = arg("--slot-save-path") if cpu else env or arg("--conversation-spill-dir")
    adapter = None
    if arg("--loop-adapter"):
        with open(arg("--loop-adapter"), "rb") as file:
            adapter = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(
        processor="cpu" if cpu else "gpu",
        engine="llama.cpp" if cpu else "PCC",
        passes=int(arg("--loop-passes", 1)),
        adapter=adapter,
        coda=arg("--loop-coda"),
        ram_mib=arg("--cache-ram", arg("--conversation-cache-mib", "engine default")),
        disk="native spill"
        if arg("--conversation-spill-dir")
        else "slots"
        if folder
        else "off",
        **inspect_files(folder),
    )


def inventory():
    groups = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            row = inspect_process(proc)
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
        if row:
            groups.append(row)
    result = dict(host=socket.gethostname(), groups=groups)
    if folder := os.environ.get("PCC_LAB_CHECKPOINTS"):
        result["isolated"] = inspect_files(folder)
    return result


if __name__ == "__main__":
    print(json.dumps(inventory()))
