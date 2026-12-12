"""Offline GPU side prefix test. Require the independently trusted case manifest."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

if __package__:
    from . import ranges
else:
    import ranges


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def process(root, action, index=None):
    data = json.loads((root / "cases.json").read_text())
    if index is not None and (
        type(index) is not int or not 0 <= index < len(data["rows"])
    ):
        raise ValueError("Invalid question index")
    base = root / "parent.slot"
    expected = data["sha"] if index is None else data["rows"][index]["individual_sha"]
    part = root / ("child.delta" if index is None else f"question-{index}.delta")
    if action == "pack":
        child = (root if index is None else root / f"question-{index}") / "side.slot"
        dest = part
    elif action == "rebuild":
        dest = root / ("rebuilt.slot" if index is None else f"question-{index}.slot")
    else:
        raise ValueError("Invalid action")
    if digest(base) != data["base_sha"]:
        raise ValueError("Wrong parent")
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "candidate"
        if action == "pack":
            if digest(child) != expected:
                raise ValueError("Wrong child")
            ranges.save(base, child, output)
        else:
            ranges.restore(base, part, output)
            if digest(output) != expected:
                raise ValueError("Wrong child")
        if digest(base) != data["base_sha"]:
            raise ValueError("Parent changed")
        with output.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(output, dest)
        output.unlink()
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pack", "rebuild"])
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    path = process(Path.cwd(), args.mode, args.index)
    print(path.name, path.stat().st_size)
