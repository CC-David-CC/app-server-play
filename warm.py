"""Watch just one selected thread. Prepare CPU siblings only on explicit opt-in."""

import argparse
import asyncio
import time
from pathlib import Path
from fleet import branch, helper, metrics, QCODEX, read_thread, run, session
from journal import journal, summary, usage


async def prepare(thread, max_input, max_chars, ttl):
    parent = thread["id"]
    turn = thread["turns"][-1]
    anchor = turn["id"]
    if turn["status"] != "completed" or thread["modelProvider"] != "ncodex_webos":
        return False
    if sum(len(str(t["items"])) for t in thread["turns"]) > max_chars:
        print("Skipped large transcript", flush=True)
        return False
    gpu_usage = await usage(parent, anchor)
    if len(gpu_usage["workers"]) != 1 or not gpu_usage["workers"][0].endswith("-gpu"):
        return False
    if metrics(gpu_usage)["input_tokens"] + gpu_usage["accepted"] > max_input:
        print("Skipped large GPU turn", flush=True)
        return False
    cpu = gpu_usage["workers"][0][:-3] + "cpu"
    if cpu not in {g["id"] for g in await helper("models", "--json")}:
        return False
    key = (parent, anchor, cpu)
    with journal() as db:
        got = db.execute(
            """INSERT INTO preparation(parent,anchor,cpu,started,state)
             VALUES (?,?,?,?,'running') ON CONFLICT(parent,anchor,cpu) DO UPDATE SET
             started=excluded.started,state='running',child=NULL,turn=NULL,cc=NULL
             WHERE preparation.started<=? AND (preparation.state!='running' OR preparation.started<=?)""",
            (*key, int(time.time()), int(time.time() - ttl), int(time.time() - 1800)),
        ).rowcount
    if not got:
        print("Already requested for this turn", flush=True)
        return False

    def update(state, child=None, turn_id=None, cc=None):
        with journal() as db:
            db.execute(
                "UPDATE preparation SET state=?,child=?,turn=?,cc=? WHERE parent=? AND anchor=? AND cpu=?",
                (state, child, turn_id, cc, *key),
            )

    print("Preparing", cpu, "at", anchor, flush=True)
    child = turn_id = None
    try:
        folder = Path(thread["cwd"])
        async with session(
            folder, [QCODEX, "-m", cpu, "--output-tokens", "16", "--thinking", "off"]
        ) as c:
            child = await branch(c, folder, cpu, parent, anchor, side=True)

            def started(t):
                nonlocal turn_id
                turn_id = t
                update("running", child, t)

            turn_id, _ = await run(c, child, "Use no tools. Reply only READY.", started)
            row = await usage(child, turn_id)
            if row["workers"] != [cpu] or not metrics(row)["input_tokens"]:
                raise RuntimeError("Unverified preparation worker")
            update("completed", child, turn_id, row["cc"])
            print(summary(row), flush=True)
            return True
    except BaseException:
        update("unconfirmed", child, turn_id)
        raise


async def watch(args):
    end = time.monotonic() + args.seconds
    last = None
    count = 0
    async with session(".") as c:
        while count < args.count and time.monotonic() < end:
            data = await read_thread(c, args.thread)
            if data["turns"]:
                t = data["turns"][-1]
                if t["status"] == "completed" and t["id"] != last:
                    last = t["id"]
                    if await asyncio.wait_for(
                        prepare(data, args.max_input, args.max_chars, args.ttl), 1200
                    ):
                        count += 1
            if args.once or count == args.count:
                return
            await asyncio.sleep(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thread")
    p.add_argument("--once", action="store_true", help="Only check the latest turn now")
    p.add_argument(
        "--count", type=int, default=1, help="Maximum paid preparations in this run"
    )
    p.add_argument(
        "--seconds",
        type=int,
        default=600,
        help="Stop starting new work after this time",
    )
    p.add_argument(
        "--max-input",
        type=int,
        default=10000,
        help="Skip turns above this GPU token count",
    )
    p.add_argument("--max-chars", type=int, default=100000)
    p.add_argument("--ttl", type=int, default=3600)
    args = p.parse_args()
    if min(args.count, args.seconds, args.max_input, args.max_chars, args.ttl) < 1:
        p.error("Limits must be positive")
    asyncio.run(watch(args))
