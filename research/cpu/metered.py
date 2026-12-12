"""One CPU-only continuation from a trusted, preselected host-local PCC checkpoint."""

import hashlib
import hmac
import os
import re
import struct
import subprocess
from contextlib import ExitStack
import uuid

SCOPE = re.compile(r"pcc-fork-v1\.([a-f0-9]{64})\.([a-f0-9]{64})")


def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def restore_source(path):
    fs = subprocess.check_output(
        ["stat", "-f", "-c", "%T", "--", str(path)], text=True, timeout=3
    ).strip()
    if fs in {"tmpfs", "ramfs"}:
        return "host_ram"
    if fs in {"ext2/ext3", "xfs", "btrfs", "zfs"}:
        return "local_disk"
    raise ValueError("Unqualified checkpoint filesystem")


def execute(request, ids, directory, profile, minimum, cancelled):
    import worker_meter

    # The caller supplies rendered token IDs after applying the same template as the producer.
    # Only a v2 gateway dispatch can choose an account namespace.
    req = dict(request)
    meter = worker_meter.attach(req)
    if not isinstance(meter, worker_meter.PaidMeter):
        raise ValueError("Signed metering required")
    match = SCOPE.fullmatch(req.get("prompt_cache_key", ""))
    if not match or not hmac.compare_digest(match[2], token_hash(ids)):
        raise ValueError("Wrong scope or input")
    return continue_cpu(
        meter, match[1], req["max_tokens"], ids, directory, profile, minimum, cancelled
    )


def continue_cpu(
    meter,
    namespace,
    maximum,
    ids,
    directory,
    profile,
    minimum,
    cancelled,
    resident=None,
):
    """Called only after verifying the dispatch and exact request against its signature."""
    from local_cache import LocalCache
    from decode import Decoder
    from reverse import Draft

    if type(maximum) != int or maximum != meter.max_output or maximum < 1:
        raise ValueError("Output limit mismatch")
    if any(type(v) != int or v < 0 or v >= 248320 for v in ids):
        raise ValueError("Invalid text tokens")
    if (
        not 4 <= minimum < len(ids) <= 321024
        or len(ids) + maximum > 321024
        or maximum > 1024
    ):
        raise ValueError("Unsupported continuation length")
    if profile != os.environ.get("PCC_TEST_PROFILE", "cuda"):
        raise ValueError("Incompatible engine")
    cache = LocalCache(directory, namespace, profile)
    state = source_kind = None

    def restore(path, *retained):
        nonlocal state, source_kind
        # Hold the catalog entry for the duration of the branch, including export.
        pins.enter_context(cache.store.pin(path))
        os.environ["SLOT"] = str(path)
        parent = retained[0] if retained else None
        hot = parent is not None
        source_kind = "host_ram" if hot else restore_source(path)
        if retained and not hot:
            from snapshot import Parent

            parent = Parent()
        state = Decoder(parent)
        if state.ids != ids[: state.n]:
            raise ValueError("Wrong token prefix")
        if retained:
            return state.n, 0 if hot else path.stat().st_size, parent
        return state.n, path.stat().st_size

    with ExitStack() as pins:
        original = os.environ.get("SLOT")
        try:
            finish = "failed"
            native = uuid.uuid4().hex
            result = []
            meter.authorize(len(ids), maximum)
            try:
                if cancelled(0):
                    finish = "cancelled"
                    return result, finish
                cache.resume(
                    ids,
                    restore,
                    minimum=max(minimum, len(ids) + maximum - 1024),
                    resident=resident,
                    pins=pins,
                )
                meter.resume(source_kind, state.n)
                meter.begin_native(native)
                meter.progress(state.n)
                draft = Draft()
                rows = []
                for pos in range(state.n, len(ids)):
                    if cancelled(0):
                        finish = "cancelled"
                        return result, finish
                    nxt = state.step(ids[pos], predict=pos + 1 == len(ids))
                    meter.progress(pos + 1)
                    rows.append(
                        draft.project(
                            state, ids[pos + 1] if pos + 1 < len(ids) else nxt
                        )
                    )
                for _ in range(maximum):
                    if cancelled(len(result)):
                        finish = "cancelled"
                        return result, finish
                    result.append(nxt)
                    meter.accepted_token(len(ids))
                    if nxt in (248044, 248046):
                        cache.save_cpu(state, rows)
                        finish = "stop"
                        return result, finish
                    if len(result) < maximum:
                        nxt = state.step(nxt)
                        rows.append(draft.project(state, nxt))
                finish = "length"
                return result, finish
            finally:
                meter.close(native, finish, finish == "cancelled")
        finally:
            if original is None:
                os.environ.pop("SLOT", None)
            else:
                os.environ["SLOT"] = original


if __name__ == "__main__":
    import json, sys, shutil, time, tempfile
    from pathlib import Path
    from snapshot import array, load, lib
    from portable_test import verify
    from local_cache import LocalCache
    from worker_meter import paid_db

    os.umask(0o077)
    config = json.loads(input())
    with tempfile.TemporaryDirectory(prefix="pcc-signed-", dir=os.environ["H"]) as td:
        folder = Path(td)
        for k, name in [("key", "key"), ("dispatch", "dispatch-key")]:
            (folder / name).write_bytes(bytes.fromhex(config[k]))
        os.environ.update(
            PCC_METER_DIRECTORY=td,
            PCC_METER_TIER=config["tier"],
            PCC_METER_SLOT=config["slot"],
            PCC_METER_CONTROL_URL=f"http://127.0.0.1:{config['port']}/internal/inference-meter",
        )
        verify()
        source = Path(os.environ["SLOT"])
        load()
        prefix = array(-1, 0, "i").tolist()
        lib.free_state()
        ids = prefix + [248069]
        scope = hashlib.sha256(b"private-synthetic-user").hexdigest()

        def save(path):
            shutil.copyfile(source, path)
            return len(prefix), path.stat().st_size

        LocalCache(folder / "cache", scope, "cuda").record("gpu", prefix, save)
        print(
            json.dumps(
                dict(
                    scope="pcc-fork-v1." + scope + "." + token_hash(ids), count=len(ids)
                )
            ),
            flush=True,
        )
        for line in sys.stdin:
            command = json.loads(line)
            try:
                want = ids if not command.get("tamper") else ids[:-1] + [123]
                tokens, reason = execute(
                    dict(prompt_cache_key=command["binding"], max_tokens=16),
                    want,
                    folder / "cache",
                    "cuda",
                    len(prefix),
                    lambda n: n >= command.get("cancel", 100),
                )
                with paid_db(folder) as db:
                    for _ in range(150):
                        state = db.execute(
                            "SELECT state FROM execution WHERE job=?", (command["job"],)
                        ).fetchone()
                        if state is None or state[0] not in ("active", "ready"):
                            break
                        time.sleep(0.04)
                print(json.dumps(dict(tokens=tokens, outcome=reason)), flush=True)
            except Exception as exc:
                print(json.dumps(dict(error=type(exc).__name__)), flush=True)
