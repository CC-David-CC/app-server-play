"""Private, host-local cache for compatible worker profiles."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

if __package__:
    from .catalog import codec, compatible
else:
    from catalog import codec, compatible


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def available(path):
    """Check under the catalog lock so a new reader cannot pin during eviction."""
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def generation(slot, data):
    info = slot.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
    ):
        raise ValueError("Expected private checkpoint")
    return (
        slot.absolute(),
        digest(data),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_ctime_ns,
        info.st_mtime_ns,
    )


def reference(record):
    """Only full snapshots can be roots. Descendants always refer to the root."""
    if "base" in record:
        return record["base"]
    return {k: record[k] for k in ("prefix", "length", "sha256")}


class Resident:
    """A serial worker can retain one immutable, verified image, never a live decoder."""

    def __init__(self, limit=3 << 30):
        self.limit = limit
        self.key = self.parent = None


class Store:
    def __init__(self, directory, identity, budget=2 << 30, floor=16 << 30):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if (
            self.dir.is_symlink()
            or self.dir.stat().st_uid != os.getuid()
            or self.dir.stat().st_mode & 0o077
        ):
            raise PermissionError("Use an owner-private checkpoint directory")
        if not compatible(identity, identity):
            raise ValueError("Incomplete or unsupported engine identity")
        self.identity, self.budget, self.floor = identity, budget, floor

    @contextmanager
    def locked(self):
        with (self.dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @staticmethod
    @contextmanager
    def pin(path):
        """Retain the original for re-export. Call during a locked restore."""
        with path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            yield

    def entries(self):
        for manifest in self.dir.glob("*.json"):
            data = json.loads(manifest.read_text())
            if manifest.stem != digest([data["identity"], data["prefix"]]):
                raise ValueError("Invalid checkpoint identifier")
            slot = manifest.with_suffix(".delta" if "base" in data else ".slot")
            if slot.is_file() and not slot.is_symlink():
                yield manifest, slot, data

    def root(self, base, tokens, *, verify):
        n = base["length"]
        if not 4 <= n < len(tokens) or base["prefix"] != digest(tokens[:n]):
            raise ValueError("Incorrect base prefix")
        key = digest([self.identity, base["prefix"]])
        manifest = self.dir / (key + ".json")
        path = manifest.with_suffix(".slot")
        if not manifest.is_file() or manifest.is_symlink() or not path.is_file():
            raise LookupError("Missing base checkpoint")
        record = json.loads(manifest.read_text())
        if (
            "base" in record
            or record["identity"] != self.identity
            or reference(record) != base
            or path.stat().st_size != record["size"]
            or codec(path) != self.identity["format"]
        ):
            raise ValueError("Incorrect base checkpoint")
        stamp = generation(path, record)
        if verify and checksum(path) != base["sha256"]:
            raise ValueError("Base integrity check failed")
        return path, record, stamp

    def save(self, writer, tokens, call, reserve, *, base=None):
        # The caller supplies an upper bound based on the tested KV layout.
        key = digest([self.identity, digest(tokens)])
        with self.locked(), tempfile.TemporaryDirectory(dir=self.dir) as temp:
            if (
                reserve > self.budget
                or shutil.disk_usage(self.dir).free < self.floor + reserve
            ):
                raise OSError("Insufficient checkpoint space")
            # llama-server only accepts plain filenames in the slot directory.
            part = self.dir / (Path(temp).name + ".part")
            try:
                if base is not None:
                    root, record, stamp = self.root(base, tokens, verify=False)
                    ack = call(part.name, root)
                    if generation(root, record) != stamp:
                        raise ValueError("Base changed during save")
                else:
                    ack = call(part.name)
                size = part.stat().st_size
                if base is None and codec(part) != self.identity["format"]:
                    raise ValueError("Unexpected checkpoint format")
                if (
                    size > reserve
                    or size != ack["n_written"]
                    or ack["n_saved"] != len(tokens)
                ):
                    raise ValueError("Incomplete checkpoint")
                data = dict(
                    writer=writer,
                    identity=self.identity,
                    prefix=digest(tokens),
                    length=len(tokens),
                    size=size,
                    sha256=checksum(part),
                    saved=time.time(),
                )
                if base is not None:
                    if not size or ack["encoding"] not in ("cpu-v1", "ranges-v1"):
                        raise ValueError("Invalid extension encoding")
                    data.update(base=base, encoding=ack["encoding"])
                with part.open("rb") as stream:
                    os.fsync(stream)
                meta = Path(temp) / "meta"
                with meta.open("w") as stream:
                    json.dump(data, stream)
                    stream.flush()
                    os.fsync(stream)
                old = sorted(self.entries(), key=lambda x: x[0].stat().st_mtime)
                total = size + sum(s.stat().st_size for m, s, _ in old if m.stem != key)
                dest = self.dir / (key + (".delta" if base is not None else ".slot"))
                dependencies = {}
                for manifest, slot, item in old:
                    if "base" in item and manifest.stem != key:
                        parent = digest([item["identity"], item["base"]["prefix"]])
                        dependencies.setdefault(parent, set()).add(manifest.stem)
                if dependencies.get(key):
                    raise BlockingIOError("Checkpoint has dependent branches")
                previous = next((slot for m, slot, _ in old if m.stem == key), None)
                if previous and not available(previous):
                    raise BlockingIOError("Checkpoint still in use")
                # Remove leaves before their base and never evict this save's base.
                discard = []
                for manifest, slot, item in sorted(
                    old, key=lambda x: "base" not in x[2]
                ):
                    if total <= self.budget:
                        break
                    if (
                        manifest.stem == key
                        or (base is not None and slot == root)
                        or dependencies.get(manifest.stem)
                        or not available(slot)
                    ):
                        continue
                    total -= slot.stat().st_size
                    discard.append((manifest, slot))
                    if "base" in item:
                        parent = digest([item["identity"], item["base"]["prefix"]])
                        dependencies[parent].discard(manifest.stem)
                if total > self.budget:
                    raise BlockingIOError("Checkpoint budget in use")
                for manifest, slot in discard:
                    manifest.unlink()
                    slot.unlink()
                part.replace(dest)
                meta.replace(self.dir / (key + ".json"))
                if previous and previous != dest:
                    previous.unlink()
                fd = os.open(self.dir, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return data
            finally:
                part.unlink(missing_ok=True)

    def restore(
        self, tokens, call, writer=None, *, minimum=1, resident=None, expand=None
    ):
        with self.locked():
            for manifest, slot, data in sorted(
                self.entries(), key=lambda x: -x[2]["length"]
            ):
                n = data["length"]
                if (
                    not compatible(data["identity"], self.identity)
                    or (writer and writer != data["writer"])
                    or n < minimum
                    or n > len(tokens)
                    or data["prefix"] != digest(tokens[:n])
                ):
                    continue
                key = generation(slot, data)
                if "base" in data:
                    if expand is None:
                        raise LookupError("Extension reader required")
                    if (
                        slot.stat().st_size != data["size"]
                        or checksum(slot) != data["sha256"]
                    ):
                        raise ValueError("Extension integrity check failed")
                    root, record, stamp = self.root(
                        data["base"], tokens[:n], verify=True
                    )
                    restored = expand(root, slot, data)
                    if (
                        restored != n
                        or generation(slot, data) != key
                        or generation(root, record) != stamp
                    ):
                        raise ValueError("Extension restore failed")
                    manifest.touch()
                    return data
                if (
                    codec(slot) != self.identity["format"]
                    or slot.stat().st_size != data["size"]
                ):
                    raise ValueError("Checkpoint integrity check failed")
                retain = resident is not None and data["size"] <= resident.limit
                hot = retain and resident.key == key and resident.parent is not None
                if not hot:
                    if checksum(slot) != data["sha256"]:
                        raise ValueError("Checkpoint integrity check failed")
                    if resident is not None:
                        resident.key = resident.parent = None
                if retain:
                    ack = call(slot.name, resident.parent)
                else:
                    ack = call(slot.name)
                if (
                    ack["n_read"] != (0 if hot else data["size"])
                    or ack["n_restored"] != n
                ):
                    raise ValueError("Partial checkpoint restore")
                if generation(slot, data) != key:
                    raise ValueError("Checkpoint changed during restore")
                if retain and not hot:
                    resident.parent = ack["parent"]
                    resident.key = key
                manifest.touch()
                return data
        return None
