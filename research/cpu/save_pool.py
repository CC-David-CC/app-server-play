"""Optional directory guard for trusted older PCC engines without native eviction."""

import fcntl
import os
import re
import shutil
import stat
import uuid


def native_reserve(engine, floor):
    """Strata SAVE checks the exact serialized size before opening the temporary file."""
    args = getattr(getattr(engine, "proc", None), "args", None)
    flag = "--session-min-free-mib"
    if not isinstance(args, (list, tuple)) or "--serve" not in args:
        return False
    options = [arg for arg in args if isinstance(arg, str) and arg.startswith(flag)]
    if options != [flag]:
        return False
    i = args.index(flag) + 1
    return (i < len(args) and isinstance(args[i], str)
            and re.fullmatch("[0-9]{1,10}", args[i]) is not None
            and int(args[i]) * (1 << 20) >= floor)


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
        # The pool limit covers all copies. On older profiles without a verified
        # native floor we still reserve the maximum possible file before SAVE.
        required = 1 if native_reserve(engine, floor) else budget
        if (info.st_uid != os.getuid() or info.st_mode & 0o077
                or shutil.disk_usage(directory).free < floor + required):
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
                if re.fullmatch(r"\.pcc-pin-[0-9a-f]{64}\.slot", path.name):
                    size += path.lstat().st_size
                elif path != target and match.fullmatch(path.name):
                    info = path.lstat()
                    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                            or info.st_nlink != 1):
                        raise ValueError("Invalid checkpoint")
                    older.append((info.st_mtime_ns, path, info.st_size))
                    size += info.st_size
            if size - sum(x[2] for x in older) > budget:
                raise ValueError("Active jobs need the checkpoint space")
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
