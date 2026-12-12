"""Private PCC snapshot transfers over the existing loopback worker tunnel."""

from contextlib import closing, contextmanager
import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid

if __package__:
    from .managed import HEX, private
else:
    from managed import HEX, private

MAX = 6144 << 20
CHUNK = 1 << 20
PROFILES = ("cuda", "p4")


def version(info):
    return f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"


def check(condition):
    if not condition:
        raise ValueError("Invalid transfer")


def native(path, profile, tokens):
    # The HTTP worker serializes these calls with inference. This is the same
    # checksum, model, text-only and layout check as a real CPU restore.
    from snapshot import lib, load
    try:
        check(load(path, profile=profile) == tokens)
    finally:
        lib.free_state()


class Replicas:
    def __init__(self, cache, key, profile, budget, floor, verify=native):
        self.cache = cache
        self.pool = cache.directory
        self.key, self.profile = key, profile
        self.budget, self.floor = budget, floor
        self.verify = verify
        self.import_lru = os.getenv('PCC_IMPORT_LRU') == '1'
        check(profile in PROFILES and budget > 0 and floor >= 0)
        private(self.pool.lstat(), directory=True)
        self.index = self.pool / ".pcc-imports.sqlite"
        self.cache.imports = self

    @contextmanager
    def lock(self, pool=False, *, wait=False):
        if pool:
            fd = os.open(self.pool, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        else:
            fd = os.open(self.pool / ".pcc-import.lock",
                         os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            private(os.fstat(fd), directory=pool)
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def database(self):
        if self.index.exists() or self.index.is_symlink():
            private(self.index.lstat())
        else:
            try:
                os.close(os.open(self.index, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                private(self.index.lstat())
        with closing(sqlite3.connect(self.index, timeout=2)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS replica(
                scope TEXT PRIMARY KEY, plan TEXT NOT NULL, version TEXT,
                removed INTEGER NOT NULL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS pin(
                job TEXT PRIMARY KEY, scope TEXT NOT NULL, original TEXT NOT NULL, name TEXT NOT NULL,
                stamp TEXT NOT NULL, profile TEXT NOT NULL, tokens INTEGER NOT NULL, expires INTEGER NOT NULL)""")
            if self.import_lru:
                db.execute("CREATE TABLE IF NOT EXISTS accessed(scope TEXT PRIMARY KEY, used INTEGER NOT NULL)")
            yield db

    def touch(self, db, scope):
        if self.import_lru:
            db.execute("INSERT OR REPLACE INTO accessed VALUES(?,?)", (scope, time.time_ns()))

    def room(self, db, size, protected, *, commit=False):
        """Called under both locks. Quotes are read-only. Only evict tracked immutable imports."""
        if not self.import_lru:
            return self.capacity(size)
        check(type(size) is int and 0 < size <= self.budget)
        paths = list(self.pool.glob("*.slot"))
        required = max(sum(x.lstat().st_size for x in paths) + size - self.budget,
                       self.floor + size - shutil.disk_usage(self.pool).free)
        if required <= 0:
            return {"fits": True}
        keep = set(protected)
        keep.update(r[0] for r in db.execute("SELECT DISTINCT scope FROM pin WHERE expires>?", (int(time.time()),)))
        candidates = []
        for scope, stamp, plan, used in db.execute("""
                SELECT r.scope, r.version, r.plan, a.used FROM replica r
                LEFT JOIN accessed a USING(scope) WHERE removed=0 AND version IS NOT NULL"""):
            check(HEX.fullmatch(scope))
            path = self.pool / (scope + ".slot")
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            private(st)
            if stamp != version(st):
                continue
            data = json.loads(plan)
            check(data["scope"] == scope)
            if "delta" in data:
                keep.add(data["delta"]["base_scope"])
            candidates.append((used or st.st_mtime_ns, scope, path, stamp, st.st_size))
        victims = []
        for _, scope, path, stamp, amount in sorted(candidates):
            if scope in keep:
                continue
            victims.append((scope, path, stamp))
            required -= amount
            if required <= 0:
                break
        check(required <= 0)
        if commit:
            for scope, path, stamp in victims:
                check(version(path.lstat()) == stamp)
                path.unlink()
                db.execute("UPDATE replica SET removed=1 WHERE scope=? AND version=?", (scope, stamp))
                db.execute("DELETE FROM accessed WHERE scope=?", (scope,))
            return self.capacity(size)
        return {"fits": True}

    def preflight(self, plan):
        size = plan["bytes"] + plan.get("delta", {}).get("full", 0)
        if not self.import_lru:
            return self.capacity(size)
        with self.lock(), self.lock(pool=True), self.database() as db:
            return self.room(db, size, {plan["scope"], plan.get("delta", {}).get("base_scope")})

    def local(self, scope):
        """Only the exact generation installed by this receiver may be consumed."""
        if not self.index.exists():
            raise LookupError("No imported checkpoint")
        with self.database() as db:
            row = db.execute("SELECT plan,version FROM replica WHERE scope=? AND removed=0",
                             (scope,)).fetchone()
        if not row or not row[1]:
            raise LookupError("No imported checkpoint")
        meta = json.loads(row[0])
        path = self.pool / (scope + ".slot")
        info = path.lstat()
        private(info)
        check(meta["scope"] == scope and version(info) == row[1])
        return path, meta["tokens"], meta["profile"]

    def source(self, p):
        path, n = self.cache.entry(p["scope"], "automatic", original=True)
        check(n == p["tokens"] and self.profile == p["profile"])
        with path.open("rb") as f:
            info = os.fstat(f.fileno())
            private(info)
            check(version(info) == p["version"] and version(path.lstat()) == p["version"]
                  and info.st_size == p["bytes"])
            check(not self.cache.max_idle or time.time() - info.st_mtime < self.cache.max_idle)
            self.verify(path, self.profile, n)
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            check(version(path.lstat()) == p["version"])
        return {"sha": digest}

    def export(self, p, handler):
        path, n = self.cache.entry(p["scope"], "automatic", original=True)
        check(n == p["tokens"] and self.profile == p["profile"])
        with path.open("rb") as f:
            info = os.fstat(f.fileno())
            private(info)
            check(version(info) == p["version"] and info.st_size == p["bytes"])
            handler.send_response(200)
            handler.send_header("Content-Type", "application/octet-stream")
            handler.send_header("Content-Length", str(info.st_size))
            handler.send_header("Connection", "close")
            handler.end_headers()
            shutil.copyfileobj(f, handler.wfile, CHUNK)

    def capacity(self, size, staged=False):
        used = sum(x.lstat().st_size for x in self.pool.glob("*.slot"))
        check(used + size <= self.budget)
        check(shutil.disk_usage(self.pool).free >= self.floor + (0 if staged else size))
        return {"fits": True}

    @staticmethod
    def encode(plan):
        return json.dumps(plan, sort_keys=True, separators=(",", ":"))

    def record(self, db, p):
        row = db.execute("SELECT plan,version,removed FROM replica WHERE scope=?",
                         (p["scope"],)).fetchone()
        if row:
            check(row[0] == self.encode(p))
        return row

    def reconstruct(self, p, name):
        """Check the local base, the received ranges and the complete native file."""
        from pathlib import Path
        if __package__:
            from .. import ranges
        else:
            from checkpoint_sharing import ranges

        d = p["delta"]
        check(HEX.fullmatch(d["base_scope"]) and HEX.fullmatch(d["prefix"]))
        base, n, profile = self.local(d["base_scope"])
        stamp = version(base.lstat())
        check(stamp == d["base_version"] and n == d["base"] and profile == p["profile"])
        check(n < p["tokens"] <= n + 1151)
        with base.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == d["base_sha"])
        part = Path(name)
        output = part.with_suffix(".rebuilt")
        try:
            with part.open("rb") as f:
                header = f.read(ranges.HEADER.size)
                check(len(header) == ranges.HEADER.size)
                _, size, _, sha = ranges.HEADER.unpack(header)
                check(size == d["full"] and sha.hex() == d["prefix"])
            ranges.restore(base, part, output)
            check(version(base.lstat()) == stamp and output.stat().st_size == size)
            output.chmod(0o600)
            with output.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(output, part)
        finally:
            output.unlink(missing_ok=True)

    def receive(self, p, stream):
        scope, size = p["scope"], p["bytes"]
        dest = self.pool / (scope + ".slot")
        # The import lock is shared by every CPU slot on this machine.
        # Never hold the engine's exclusive lock while waiting on the network.
        with self.lock(), self.database() as db:
            check(not self.record(db, p) and not dest.exists())
            for old in self.pool.glob(".pcc-incoming-*"):
                private(old.lstat())
                old.unlink()
            if "delta" in p:
                full = p["delta"]["full"]
                check(size < full <= MAX)
            with self.lock(pool=True) as fd:
                base_scope = p.get("delta", {}).get("base_scope")
                self.room(db, size + p.get("delta", {}).get("full", 0), {scope, base_scope}, commit=True)
                if self.import_lru:
                    os.fsync(fd)
                    db.commit()
            fd, name = tempfile.mkstemp(dir=self.pool, prefix=".pcc-incoming-")
            try:
                with os.fdopen(fd, "w+b") as f:
                    remaining = size
                    while remaining:
                        data = stream.read(min(CHUNK, remaining))
                        check(data and len(data) <= remaining)
                        f.write(data)
                        remaining -= len(data)
                    f.flush()
                    os.fsync(f.fileno())
                    f.seek(0)
                    check(hmac.compare_digest(hashlib.file_digest(f, "sha256").hexdigest(), p["sha"]))
                if "delta" in p:
                    self.reconstruct(p, name)
                    size = p["delta"]["full"]
                self.verify(name, p["profile"], p["tokens"])
                with self.lock(pool=True) as directory:
                    self.capacity(size, staged=True)
                    os.link(name, dest)
                    os.unlink(name)
                    os.fsync(directory)
                    stamp = version(dest.lstat())
                    db.execute("INSERT INTO replica(scope,plan,version) VALUES (?,?,?)",
                               (scope, self.encode(p), stamp))
                    self.touch(db, scope)
                    if base_scope:
                        self.touch(db, base_scope)
                    db.commit()
                return {"accepted": True, "version": stamp}
            finally:
                try:
                    os.unlink(name)
                except FileNotFoundError:
                    pass

    def state(self, operation, p, expected):
        """A recovery probe fences late arrivals if no receipt was committed."""
        path = self.pool / (p["scope"] + ".slot")
        with self.lock(wait=operation == "status"), self.database() as db:
            row = self.record(db, p)
            if operation == "resolve":
                if row is None:
                    with self.lock(pool=True) as directory:
                        # A crash may have occurred between publication and commit.
                        if path.exists():
                            private(path.lstat())
                            path.unlink()
                            os.fsync(directory)
                        db.execute("INSERT INTO replica(scope,plan,removed) VALUES (?,?,1)",
                                   (p["scope"], self.encode(p)))
                return {"accepted": bool(row and row[1]), "version": row[1] if row else None}
            if not row or not row[1] or row[2]:
                return {"present": False}
            with self.lock(pool=True) as directory:
                if not path.exists():
                    return {"present": False}
                info = path.lstat()
                private(info)
                check(row[1] == version(info) == expected)
                if operation == "clear":
                    path.unlink()
                    os.fsync(directory)
                    db.execute("UPDATE replica SET removed=1 WHERE scope=?", (p["scope"],))
                    return {"present": False, "removed": info.st_size}
                return {"present": True}

    def sweep(self, db):
        """Under the pool and import locks, reclaim expired or interrupted snapshots."""
        db.execute("DELETE FROM pin WHERE expires<=?",(int(time.time()),))
        live = {r[0] for r in db.execute("SELECT DISTINCT name FROM pin")}
        for path in self.pool.glob(".pcc-pin-*.slot"):
            if path.name not in live:
                private(path.lstat())
                path.unlink()

    def collect(self):
        if not self.index.exists():
            return
        with self.lock(), self.lock(pool=True), self.database() as db:
            self.sweep(db)

    def pin(self, p, release=False):
        """A private immutable generation shared by jobs for at most 30 minutes."""
        scope, job, original = p["scope"], p["job"], p["version"]
        check(str(uuid.UUID(job)) == job and HEX.fullmatch(scope))
        name = ".pcc-pin-" + hashlib.sha256((scope + "/" + original).encode()).hexdigest() + ".slot"
        path = self.pool / name
        with self.lock(wait=True), self.lock(pool=True, wait=True) as fd, self.database() as db:
            if release:
                db.execute("DELETE FROM pin WHERE job=? AND name=?", (job,name))
                self.sweep(db)
                return {"released":True}
            self.sweep(db)
            check(int(time.time()) < p["expires"] <= int(time.time()) + 1860)
            existing = db.execute("SELECT name FROM pin WHERE job=?", (job,)).fetchone()
            check(not existing or existing[0] == name)
            row = db.execute("SELECT stamp,profile,tokens FROM pin WHERE name=? LIMIT 1",
                             (name,)).fetchone()
            if row:
                private(path.lstat())
                check(row == (version(path.lstat()),p["profile"],p["tokens"]))
            else:
                try:
                    source, n = self.cache.entry(scope,"automatic",original=True)
                    profile = self.profile
                except LookupError:
                    source, n, profile = self.local(scope)
                info = source.lstat()
                private(info)
                check(version(info) == original and n == p["tokens"] and profile == p["profile"]
                      and info.st_size == p["bytes"])
                check(not self.cache.max_idle or time.time() - info.st_mtime < self.cache.max_idle)
                self.room(db, info.st_size, {scope}, commit=True)
                try:
                    with source.open("rb") as src, path.open("xb") as dst:
                        os.fchmod(dst.fileno(), 0o600)
                        check(version(os.fstat(src.fileno())) == original)
                        shutil.copyfileobj(src,dst,CHUNK)
                        dst.flush()
                        os.fsync(dst.fileno())
                        check(version(os.fstat(src.fileno())) == original)
                    check(path.stat().st_size == info.st_size)
                    self.capacity(0, staged=True)
                    os.fsync(fd)
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
            self.touch(db, scope)
            db.execute("INSERT OR IGNORE INTO pin VALUES (?,?,?,?,?,?,?,?)",
                       (job,scope,original,name,version(path.lstat()),p["profile"],p["tokens"],p["expires"]))
            return {"protected":True}

    def pinned(self, scope, expected):
        if not self.index.exists():
            return None
        with self.database() as db:
            row = db.execute("SELECT name,stamp,tokens,profile FROM pin WHERE scope=? AND original=? "
                             "AND expires>? LIMIT 1", (scope,expected,int(time.time()))).fetchone()
        if not row:
            return None
        name,stamp,n,profile = row
        check(re.fullmatch(r"\.pcc-pin-[0-9a-f]{64}\.slot",name))
        path = self.pool / name
        private(path.lstat())
        check(version(path.lstat()) == stamp)
        return path,n,profile

    def handle(self, handler, worker_meter, *, pins=False, status_only=False):
        handler.close_connection = True
        try:
            raw = handler.headers.get("PCC-Transfer", "")
            mac = handler.headers.get("PCC-Signature", "")
            check(0 < len(raw) <= 2048 and HEX.fullmatch(mac))
            check(hmac.compare_digest(mac, worker_meter.sign(self.key, "pcc-transfer-v1", raw)))
            issued, nonce, op, p, expected = json.loads(raw)
            if status_only and op != "status":
                return handler.error(429)
            check(pins == (op in ("pin", "unpin")))
            check(abs(time.time() - issued) <= 30 and HEX.fullmatch(nonce))
            check(isinstance(p, dict) and HEX.fullmatch(p["scope"]))
            check(p["profile"] in PROFILES and type(p["tokens"]) is int and 4 <= p["tokens"] <= 321024)
            check(type(p["bytes"]) is int and 0 < p["bytes"] <= MAX)
            length = str(p["bytes"] if op == "receive" else 0)
            check(handler.headers.get_all("Content-Length") == [length]
                  and not handler.headers.get_all("Transfer-Encoding"))
            if op in ("pin","unpin"):
                check(re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+-[0-9]+", p["version"]))
                result = self.pin(p, op == "unpin")
            elif op in ("export", "describe"):
                check(re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+-[0-9]+", p["version"]))
                if op == "export":
                    return self.export(p, handler)
                result = self.source(p)
            elif op == "capacity":
                result = self.preflight(p)
            else:
                check(HEX.fullmatch(p["sha"]) and str(uuid.UUID(p["job"])) == p["job"])
                if op == "receive":
                    result = self.receive(p, handler.rfile)
                else:
                    check(op in ("resolve", "status", "clear"))
                    result = self.state(op, p, expected)
            proof = worker_meter.sign(self.key, "pcc-transfer-reply-v1", [raw, result])
            return handler.reply(200, {"result": result, "signature": proof})
        except (ConnectionError, TimeoutError):
            raise
        except (KeyError, TypeError, ValueError, OSError, LookupError, sqlite3.Error):
            return handler.error(409)
