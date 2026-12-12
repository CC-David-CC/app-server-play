"""Read one authenticated GPU parent under the native checkpoint directory lock."""

from contextlib import closing
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

HEX = re.compile("[a-f0-9]{64}")
BRANCH_CAPACITY = 1280


@dataclass(frozen=True)
class ReadOnlyBranch:
    """An explicitly selected terminal header followed by the exact saved transcript."""

    tokens: int
    version: str
    history: list[int]
    prepared: dict | None = None

    def matches(self, saved):
        header_end = self.tokens - len(self.history)
        return (len(saved) == self.tokens and header_end > 0 and len(self.history) > 1
                and self.history[0] == 248046 and 248046 not in saved[:header_end]
                and saved[header_end:] == self.history)


def private(info, directory=False):
    if (info.st_uid != os.getuid() or info.st_mode & 0o077
            or not (stat.S_ISDIR(info.st_mode) if directory else
                    stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError("Not a private checkpoint")


class ManagedParent:
    """One serial worker. Revalidate the live file on every hit, including RAM."""

    def __init__(self, directory, catalog, loader, decoder, max_idle=0):
        self.directory = Path(directory)
        self.catalogs = [Path(path) for path in os.fspath(catalog).split(os.pathsep)]
        self.loader = loader
        self.decoder = decoder
        self.max_idle = max_idle
        if max_idle < 0:
            raise ValueError("Invalid idle limit")
        self.retained = None
        self.readonly = None

    imports = None

    def entry(self, scope, kind, *, original=False):
        if not HEX.fullmatch(scope) or kind not in ("automatic", "named"):
            raise ValueError("Invalid checkpoint identity")
        for catalog in self.catalogs:
            private(catalog.parent.lstat(), directory=True)
            try:
                db_info = catalog.lstat()
            except FileNotFoundError:
                continue
            if (not stat.S_ISREG(db_info.st_mode) or db_info.st_uid != os.getuid()
                    or db_info.st_nlink != 1):
                raise ValueError("Invalid checkpoint catalog")
            with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                row = db.execute("SELECT content,tokens FROM copy WHERE scope=? AND kind=?",
                                 (scope, kind)).fetchone()
            if row is not None:
                break
        else:
            if not original and self.imports and kind == "automatic":
                return self.imports.local(scope)[:2]
            raise LookupError("No checkpoint for this conversation")
        name, tokens = row
        if (not HEX.fullmatch(name) or (kind == "automatic") != (name == scope)
                or type(tokens) is not int or not 4 <= tokens <= 321024):
            raise ValueError("Invalid checkpoint record")
        return self.directory / (name + ".slot"), tokens

    def remember_side(self, state, *, readonly=False):
        """Keep at most one shared instruction prefix for the current GPU file."""
        if self.retained is None or state.parent is not self.retained[1]:
            raise ValueError("Stale side prefix")
        stamp, parent, _ = self.retained
        if readonly:
            self.readonly = state
        else:
            self.retained = stamp, parent, state

    def inventory(self, scope, version, instructions):
        """Report this scope's reusable prefixes without loading or touching the LRU."""
        if not HEX.fullmatch(scope):
            raise ValueError("Invalid checkpoint scope")
        cold = dict(parent=0, btw=0, branch=0)
        if self.retained is None:
            return cold
        stamp, parent, side = self.retained
        if stamp[:2] != (scope, "automatic"):
            return cold
        # A cleared, replaced or expired file invalidates even retained RAM.
        try:
            path, n = self.entry(scope, "automatic")
            info = path.lstat()
            private(info)
        except (FileNotFoundError, LookupError, ValueError):
            return cold
        if (stamp[2:] != (path.name, info.st_dev, info.st_ino, info.st_size,
                           info.st_mtime_ns, info.st_ctime_ns)
                or n != parent.n
                or (version and version != f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}")
                or (self.max_idle and time.time() - info.st_mtime >= self.max_idle)):
            return cold
        btw = (side.n - n if side is not None and side.parent is parent
               and instructions and side.ids[n:] == instructions else 0)
        branch = self.readonly
        return dict(parent=n, btw=btw, branch=(
            branch.n - n if branch is not None and branch.parent is parent else 0))

    def restore(self, scope, kind, ids, maximum, boundary=None, branch=None):
        offset = branch.tokens if branch else 0
        if branch and (kind != "automatic" or not branch.version or not boundary
                       or not offset < boundary < offset + len(ids)):
            raise ValueError("Invalid read-only branch")
        if not 1 <= maximum <= 128 or not 4 < offset + len(ids) <= 321024 - maximum:
            raise ValueError("Invalid continuation limits")
        return self._load(scope, kind, ids, maximum, boundary, None, branch)

    def for_preparation(self, scope, expected, suffix, branch=None):
        """Only for a signed prefill order. No decoding or answer is possible here."""
        n, version = expected
        limit = BRANCH_CAPACITY - 129 if branch else 896
        if (type(n) is not int or not 4 <= n <= 321024 - len(suffix) - 1
                or not 0 < len(suffix) <= limit or not version):
            raise ValueError("Invalid preparation bounds")
        return self._load(scope, "automatic", suffix, 1, None, expected, branch)

    def _load(self, scope, kind, ids, maximum, boundary, expected, branch=None):
        # The engine and clear API use an exclusive flock for save, eviction and unlink.
        # Hold a shared lock only for verification and loading, never during decode.
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            private(os.fstat(fd), directory=True)
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            wanted = branch.version if branch else (expected[1] if expected else None)
            pinned = None
            try:
                path, n = self.entry(scope, kind)
                original = path.lstat()
                if wanted and wanted != f"{original.st_dev}-{original.st_ino}-{original.st_ctime_ns}-{original.st_size}":
                    raise LookupError("Checkpoint changed")
            except (FileNotFoundError, LookupError):
                if self.imports and wanted and kind == "automatic":
                    pinned = self.imports.pinned(scope, wanted)
                if not pinned:
                    raise
                path,n,profile = pinned
            capacity = BRANCH_CAPACITY if branch else 1024
            offset = branch.tokens if branch else 0
            if expected is None and not 1 <= offset + len(ids) - n <= capacity - maximum:
                raise LookupError("Checkpoint does not cover the required prefix")
            info = path.lstat()
            private(info)
            version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
            if pinned:
                version = wanted
            prepared = bool(branch and branch.prepared)
            if prepared and (expected or n != boundary or n != offset + branch.prepared["shared"]):
                raise LookupError("Unexpected GPU prefix length")
            if (expected is not None and expected != (n, version)
                    or branch and ((not prepared and branch.tokens != n) or branch.version != version)):
                raise LookupError("The GPU checkpoint changed before preparation")
            if self.max_idle and time.time() - info.st_mtime >= self.max_idle:
                raise LookupError("Expired checkpoint")
            stamp = (scope, kind, path.name, info.st_dev, info.st_ino, info.st_size,
                     info.st_mtime_ns, info.st_ctime_ns)
            hot = self.retained is not None and stamp == self.retained[0]
            if prepared and not hot:
                # The signed receipt should attest the bytes this reader loaded,
                # including when a job falls back to its immutable pin.
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != branch.prepared["prefix"]:
                        raise LookupError("Prepared file differs from GPU proof")
            if hot:
                parent = self.retained[1]
            elif pinned:
                parent = self.loader(path, profile=profile)
            elif self.imports and kind == "automatic":
                try:
                    self.entry(scope, kind, original=True)
                except LookupError:
                    _, _, profile = self.imports.local(scope)
                    parent = self.loader(path, profile=profile)
                else:
                    parent = self.loader(path)
            else:
                parent = self.loader(path)
            side = self.retained[2] if hot else None
            if not hot:
                self.readonly = None
            candidate = self.readonly if branch else side
            if (expected is not None and candidate is not None and candidate.parent is parent
                    and candidate.ids[n:] == ids):
                if branch and not branch.matches(candidate.ids[:n]):
                    raise LookupError("Mismatched preparation history")
                raise FileExistsError("Already prepared")
            use_side = (candidate is not None and candidate.parent is parent
                        and n < candidate.n < offset + len(ids) and candidate.n == boundary
                        and candidate.ids[offset:] == ids[:candidate.n - offset])
            state = candidate.fork() if use_side else self.decoder(parent)
            if (state.n != (candidate.n if use_side else n)
                    or (branch and not branch.matches(state.ids[:offset]))
                    or (expected is None and state.ids[offset:] != ids[:state.n - offset])
                    or path.lstat().st_ctime_ns != info.st_ctime_ns):
                raise LookupError("Mismatched conversation prefix")
            self.retained = stamp, parent, side
            return state, "host_ram" if hot else "local_disk"
        except (FileNotFoundError, LookupError, ValueError):
            self.retained = None
            self.readonly = None
            raise
        finally:
            os.close(fd)
