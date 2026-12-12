"""Private opt-in checkpoint catalogue for the lab worker. No network or cold fallback."""

import os
from pathlib import Path
import sys
import tempfile
import shutil
import time
from contextlib import ExitStack

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import Store, digest, reference


def profile(owner, config):
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("Expected authenticated owner")
    if config not in ("cuda", "hip", "p4"):
        raise ValueError("Unqualified profile")
    return dict(
        engine="PCC",
        format="STRSESS-1",
        passes=2,
        adapter="072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2",
        coda="universal",
        kv="int8",
        context=400000,
        mtp=True,
        builds=["209be8e612f987e3f1ccb76f74e2dd16368106eb", config, "lab-v1"],
        weights=["377e59cebcf39b2e", "be1483ee32dcf101"],
        owner=digest(owner),
    )


class LocalCache:
    def __init__(self, directory, owner, config, *, budget=None, floor=16 << 30):
        setting = os.environ.get("PCC_TEST_DELTA", "1")
        if setting not in ("0", "1"):
            raise ValueError("Invalid storage setting")
        self.compact = setting == "1"
        self.base = None
        self.direct = False
        # Reserve room for a 128K parent and two independent full-size children.
        if budget is None:
            budget = (
                8 if not self.compact and os.getenv("PCC_TEST_LONG") == "1" else 4
            ) << 30
        self.store = Store(
            Path(directory), profile(owner, config), budget=budget, floor=floor
        )

    def record(self, writer, ids, save):
        if writer not in ("gpu", "cpu") or not 4 <= len(ids) <= 321024:
            raise ValueError("Unsupported state")

        if self.base is not None:
            import ranges

            def write_delta(name, root):
                path = self.store.dir / name
                with tempfile.TemporaryDirectory(dir=self.store.dir) as td:
                    full = Path(td) / "full.slot"
                    tokens, size = save(full)
                    if size != full.stat().st_size or tokens != len(ids):
                        raise ValueError("Invalid export")
                    ranges.save(root, full, path)
                return dict(
                    n_saved=tokens, n_written=path.stat().st_size, encoding="ranges-v1"
                )

            return self._save_delta(
                writer, ids, write_delta, 2 * ((256 << 20) + len(ids) * 18500)
            )

        def write(name):
            path = self.store.dir / name
            tokens, size = save(path)
            return dict(n_saved=tokens, n_written=size)

        return self.store.save(
            writer, ids, write, reserve=(256 << 20) + len(ids) * 18500
        )

    def _save_delta(self, writer, ids, write, scratch):
        if shutil.disk_usage(self.store.dir).free < self.store.floor + scratch:
            raise OSError("Insufficient scratch space")
        start = time.monotonic()
        record = self.store.save(
            writer, ids, write, reserve=min(scratch, 512 << 20), base=self.base
        )
        print(
            "DELTA",
            record["encoding"],
            record["length"],
            record["size"],
            round(time.monotonic() - start, 3),
            file=sys.stderr,
            flush=True,
        )
        return record

    def resume(self, ids, restore, *, minimum, writer=None, resident=None, pins=None):
        if not 4 <= minimum < len(ids):
            raise ValueError("No usable parent")

        def read(name, *parent):
            path = self.store.dir / name
            if parent:
                tokens, size, retained = restore(path, *parent)
                return dict(n_restored=tokens, n_read=size, parent=retained)
            tokens, size = restore(path)
            return dict(n_restored=tokens, n_read=size)

        self.base = None
        self.direct = False
        with ExitStack() as scope:

            def expand(root, slot, data):
                # The CPU's native re-export can read the materialized path again.
                lifetime = scope if pins is None else pins
                lifetime.enter_context(self.store.pin(root))
                lifetime.enter_context(self.store.pin(slot))
                if (
                    shutil.disk_usage(self.store.dir).free
                    < self.store.floor + (256 << 20) + data["length"] * 18500
                ):
                    raise OSError("Insufficient reconstruction space")
                td = lifetime.enter_context(
                    tempfile.TemporaryDirectory(dir=self.store.dir)
                )
                full = Path(td) / "full.slot"
                start = time.monotonic()
                if data["encoding"] == "cpu-v1":
                    import extension

                    extension.restore(root, slot, full, data, ids)
                elif data["encoding"] == "ranges-v1":
                    import ranges

                    ranges.restore(root, slot, full)
                else:
                    raise ValueError("Unknown extension")
                print(
                    "REBUILT",
                    data["encoding"],
                    data["length"],
                    full.stat().st_size,
                    round(time.monotonic() - start, 3),
                    file=sys.stderr,
                    flush=True,
                )
                n, size = restore(full)
                if size != full.stat().st_size:
                    raise ValueError("Incomplete native restore")
                return n

            record = self.store.restore(
                ids[:-1],
                read,
                writer,
                minimum=minimum,
                resident=resident,
                expand=expand,
            )
        if not record:
            raise LookupError(
                "Matching local checkpoint unavailable. Choose another turn or worker."
            )
        if self.compact:
            self.base = reference(record)
            self.direct = "base" not in record
        return record

    def save_gpu(self, call, ids, *, prepared=False):
        # The prepared shared prefix is the new root of every side question.
        if prepared:
            self.base = None
            self.direct = False

        def save(path):
            _, saved = call("SAVE " + str(path), "SAVED ")
            return int(saved[1]), int(saved[2])

        return self.record("gpu", ids, save)

    def restore_gpu(self, call, ids, minimum):
        def restore(path):
            _, loaded = call("RESTORE " + str(path), "RESTORED ")
            return int(loaded[1]), int(loaded[2])

        return self.resume(ids, restore, minimum=minimum)

    def save_cpu(self, model, draft_rows):
        if self.direct:
            import extension

            def write_delta(name, root):
                path = self.store.dir / name
                extension.save(path, self.base, model, draft_rows)
                return dict(
                    n_saved=model.n, n_written=path.stat().st_size, encoding="cpu-v1"
                )

            return self._save_delta("cpu", model.ids, write_delta, 128 << 20)
        from reverse import publish

        def save(path):
            publish(model, draft_rows, path)
            return model.n, path.stat().st_size

        return self.record("cpu", model.ids, save)
