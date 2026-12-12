"""Read one authenticated GPU parent under the native checkpoint directory lock."""

from contextlib import closing
import fcntl
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

HEX = re.compile("[a-f0-9]{64}")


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

    def entry(self, scope, kind):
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
            raise LookupError("No checkpoint for this conversation")
        name, tokens = row
        if (not HEX.fullmatch(name) or (kind == "automatic") != (name == scope)
                or type(tokens) is not int or not 4 <= tokens <= 321024):
            raise ValueError("Invalid checkpoint record")
        return self.directory / (name + ".slot"), tokens

    def remember_side(self, state):
        """Keep at most one shared instruction prefix for the current GPU file."""
        if self.retained is None or state.parent is not self.retained[1]:
            raise ValueError("Stale side prefix")
        stamp, parent, _ = self.retained
        self.retained = stamp, parent, state

    def restore(self, scope, kind, ids, maximum, boundary=None):
        if not 1 <= maximum <= 128 or not 4 < len(ids) <= 321024 - maximum:
            raise ValueError("Invalid continuation limits")
        return self._load(scope, kind, ids, maximum, boundary, None)

    def for_preparation(self, scope, expected, suffix):
        """Only for a signed prefill order. No decoding or answer is possible here."""
        n, version = expected
        if (type(n) is not int or not 4 <= n <= 321024 - len(suffix) - 1
                or not 0 < len(suffix) <= 896 or not version):
            raise ValueError("Invalid preparation bounds")
        return self._load(scope, "automatic", suffix, 1, None, expected)

    def _load(self, scope, kind, ids, maximum, boundary, expected):
        # The engine and clear API use an exclusive flock for save, eviction and unlink.
        # Hold a shared lock only for verification and loading, never during decode.
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            private(os.fstat(fd), directory=True)
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            path, n = self.entry(scope, kind)
            if expected is None and not 1 <= len(ids) - n <= 1024 - maximum:
                raise LookupError("Checkpoint does not cover the required prefix")
            info = path.lstat()
            private(info)
            version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
            if expected is not None and expected != (n, version):
                raise LookupError("The GPU checkpoint changed before preparation")
            if self.max_idle and time.time() - info.st_mtime >= self.max_idle:
                raise LookupError("Expired checkpoint")
            stamp = (scope, kind, path.name, info.st_dev, info.st_ino, info.st_size,
                     info.st_mtime_ns, info.st_ctime_ns)
            hot = self.retained is not None and stamp == self.retained[0]
            parent = self.retained[1] if hot else self.loader(path)
            side = self.retained[2] if hot else None
            if expected is not None and side is not None and side.ids[n:] == ids:
                raise FileExistsError("Already prepared")
            use_side = (side is not None and side.parent is parent and
                        n < side.n < len(ids) and side.n == boundary and
                        side.ids == ids[:side.n])
            state = side.fork() if use_side else self.decoder(parent)
            if (state.n != (side.n if use_side else n)
                    or (expected is None and state.ids != ids[:state.n])
                    or path.lstat().st_ctime_ns != info.st_ctime_ns):
                raise LookupError("Mismatched conversation prefix")
            self.retained = stamp, parent, side
            return state, "host_ram" if hot else "local_disk"
        except (FileNotFoundError, LookupError, ValueError):
            self.retained = None
            raise
        finally:
            os.close(fd)
