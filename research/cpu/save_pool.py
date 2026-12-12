"""Optional directory guard for trusted older PCC engines without native eviction."""

import fcntl
import os
import re
import shutil
import stat
import uuid


def save(engine, target, budget, floor):
    """Publish only a complete save. Keep RAM and GPU service independent of disk space."""
    directory = target.parent
    match = re.compile("[a-f0-9]{64}\\.slot")
    if not match.fullmatch(target.name) or not 0 < budget or floor < 0:
        raise ValueError("Invalid snapshot budget or name")
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(fd)
        if (info.st_uid != os.getuid() or info.st_mode & 0o077
                or shutil.disk_usage(directory).free < floor + budget):
            raise ValueError("Insufficient private checkpoint space")
        temporary = directory / (".pending-" + uuid.uuid4().hex)
        try:
            result = engine.session_file("save", str(temporary))
            info = temporary.lstat()
            size = info.st_size
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                    or not 0 < size <= budget or shutil.disk_usage(directory).free < floor):
                raise ValueError("Checkpoint refused")
            temporary.chmod(0o600)
            older = []
            for path in directory.iterdir():
                if path != target and match.fullmatch(path.name):
                    info = path.lstat()
                    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                            or info.st_nlink != 1):
                        raise ValueError("Invalid checkpoint")
                    older.append((info.st_mtime_ns, path, info.st_size))
                    size += info.st_size
            for _, path, count in sorted(older):
                if size <= budget:
                    break
                path.unlink()
                size -= count
            temporary.replace(target)
            os.fsync(fd)
            return result
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        os.close(fd)
