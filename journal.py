"""Local turn index. Keep the transcript in the app server."""

import json
import sqlite3
import time
from contextlib import closing, contextmanager

from fleet import ROOT, metrics, receipt


@contextmanager
def journal(root=ROOT):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / "turns.sqlite"
    path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.executescript("""
          CREATE TABLE IF NOT EXISTS turns(
            thread TEXT, turn TEXT, parent TEXT, anchor TEXT, model TEXT,
            ended INTEGER, usage TEXT, PRIMARY KEY(thread,turn));
          CREATE TABLE IF NOT EXISTS preparation(
            parent TEXT, anchor TEXT, cpu TEXT, started INTEGER, state TEXT,
            child TEXT, turn TEXT, cc INTEGER, PRIMARY KEY(parent,anchor,cpu));
        """)
        yield db


def index(threads):
    with journal() as db:
        for thread in threads.values():
            parent = thread.get("forkedFromId")
            inherited = {t["id"] for t in threads.get(parent, {}).get("turns", [])}
            anchor = None
            first = True
            for t in thread["turns"]:
                if t["id"] in inherited:
                    anchor = t["id"]
                elif t["status"] == "completed":
                    db.execute(
                        """INSERT INTO turns (thread,turn,parent,anchor,model,ended)
                      VALUES(?,?,?,?,?,?) ON CONFLICT(thread,turn) DO UPDATE SET
                      parent=excluded.parent,anchor=excluded.anchor,ended=excluded.ended""",
                        (
                            thread["id"],
                            t["id"],
                            parent,
                            anchor if first else None,
                            thread["model"],
                            t["completedAt"],
                        ),
                    )
                    first = False


async def usage(thread, turn):
    with journal() as db:
        row = db.execute(
            "SELECT usage FROM turns WHERE thread=? AND turn=?", (thread, turn)
        ).fetchone()
    if row and row[0]:
        return json.loads(row[0])
    data = await receipt(thread, turn)
    with journal() as db:
        db.execute(
            """INSERT INTO turns(thread,turn,usage) VALUES(?,?,?)
          ON CONFLICT(thread,turn) DO UPDATE SET usage=excluded.usage""",
            (thread, turn, json.dumps(data)),
        )
    return data


def summary(r):
    m = metrics(r)
    return (
        f"{' + '.join(r['workers'])}   {r['elapsed_ms'] / 1000:.2f}s   {r['cc']} CC\n"
        f"{m['input_tokens']:,} input   {m['reuse_pct']}% reused   {r['accepted']:,} generated\n"
        f"{r['resident']:,} resident   {r['host_ram']:,} RAM   {r['local_disk']:,} disk   "
        f"{r['evaluated']:,} new"
    )


def recommend(thread, turn):
    with journal() as db:
        rows = db.execute(
            """SELECT usage FROM turns WHERE parent=? AND anchor=? AND usage IS NOT NULL
                        AND NOT EXISTS (SELECT 1 FROM preparation p WHERE p.child=turns.thread)
                        ORDER BY ended DESC""",
            (thread, turn),
        ).fetchall()
        warm = db.execute(
            "SELECT cpu,state,started,cc FROM preparation WHERE parent=? AND anchor=?",
            (thread, turn),
        ).fetchall()
    result = []
    for model, state, started, cc in warm:
        result.append(
            f"{model} preparation {state}, started {int(time.time() - started)}s ago"
            + (f", {cc} CC" if cc is not None else "")
        )
    seen = {}
    for (raw,) in rows:
        r = json.loads(raw)
        if len(r["workers"]) == 1:
            seen.setdefault(r["workers"][0], r)
    if seen:
        for label, field in [("Fastest", "elapsed_ms"), ("Cheapest", "cc")]:
            name = min(seen, key=lambda k: seen[k][field])
            r = seen[name]
            result.append(
                f"{label} measured here: {name} ({r['elapsed_ms'] / 1000:.2f}s, {r['cc']} CC)"
            )
    elif any(state == "completed" for _, state, _, _ in warm):
        result.append(
            "Try CPU for a short text question if this is still the latest GPU save."
        )
    elif any(state == "running" for _, state, _, _ in warm):
        result.append("Wait for preparation to finish before asking the CPU.")
    else:
        result.append("No measured child answers yet. For a cold start, try GPU.")
    return "\n".join(
        result + ["Past observations only. Another request can evict cached work."]
    )
