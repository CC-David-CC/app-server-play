"""Durable handoff metadata. The app server owns the questions and answers."""

import hashlib
import json
import re
import time

from journal import journal

IDENTITY = ("job", "origin", "target", "source", "through", "model", "sha256", "task")
OUTPUT = ("thread", "turn", "folder", "commit", "branch", "answer_sha256", "receipt")
STATES = (
    "submitted",
    "accepted",
    "starting",
    "running",
    "settling",
    "failed",
    "completed",
)


def digest(obj):
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def identity(data):
    row = {key: data[key] for key in IDENTITY if key != "job"}
    row["job"] = digest(data)[:32]
    return row


def job_id(job):
    if not isinstance(job, str) or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Expected a 32-character job ID from qtree jobs")
    return job


def get(job):
    with journal() as db:
        row = db.execute(
            "SELECT metadata FROM assignments WHERE job=?", (job_id(job),)
        ).fetchone()
    if not row:
        raise LookupError("No assignment on this Surface for that job ID")
    return json.loads(row[0])


def recent(limit=20):
    with journal() as db:
        rows = db.execute(
            "SELECT metadata FROM assignments ORDER BY updated DESC LIMIT ?", (limit,)
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def reserve(base, state):
    """One process may start the job, even with simultaneous SSH deliveries."""
    row = {key: base[key] for key in IDENTITY}
    row["state"] = state
    with journal() as db:
        return (
            db.execute(
                "INSERT OR IGNORE INTO assignments(job,updated,metadata) VALUES(?,?,?)",
                (job_id(row["job"]), time.time_ns(), json.dumps(row)),
            ).rowcount
            == 1
        )


def check(previous, row):
    if any(previous[k] != row.get(k) for k in IDENTITY):
        raise ValueError("Assignment identity mismatch")
    for key in OUTPUT:
        if key in previous and key in row and previous[key] != row[key]:
            raise ValueError(f"Assignment changed its {key}")
    if row.get("state") not in STATES:
        raise ValueError("Unknown assignment state")
    if "answer" in row and digest(row["answer"]) != row.get("answer_sha256"):
        raise ValueError("Changed assignment answer")
    if row["state"] == "completed" and not all(
        row.get(k) for k in ("thread", "turn", "answer_sha256", "receipt")
    ):
        raise ValueError("Incomplete assignment result")
    if "receipt" in row:
        r = row["receipt"]
        if (
            r.get("workers") != [row["model"]]
            or r.get("scope") != "turn"
            or (r.get("thread"), r.get("turn")) != (row["thread"], row["turn"])
            or r.get("pending") != 0
            or type(r.get("cc")) is not int
            or r["cc"] < 0
            or type(r.get("requests")) is not int
            or r["requests"] < 1
            or (row["state"] == "completed" and r["completed"] != r["requests"])
        ):
            raise ValueError("Assignment receipt mismatch")


def remember(row):
    """Never overwrite a settled result with a late progress response."""
    with journal() as db:
        db.execute("BEGIN IMMEDIATE")
        job = job_id(row["job"])
        stored = db.execute(
            "SELECT metadata FROM assignments WHERE job=?", (job,)
        ).fetchone()
        if not stored:
            raise LookupError("Assignment was never submitted")
        current = json.loads(stored[0])
        check(current, row)
        if STATES.index(row["state"]) < STATES.index(current["state"]):
            return current
        current.update({k: row[k] for k in ("state", *OUTPUT) if k in row})
        db.execute(
            "UPDATE assignments SET updated=?,metadata=? WHERE job=?",
            (time.time_ns(), json.dumps(current), job),
        )
        return current
