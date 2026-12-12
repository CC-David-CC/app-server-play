"""Watch just one selected thread. Prepare CPU siblings only on explicit opt-in."""

import argparse
import asyncio
import re
import time
from pathlib import Path

from fleet import QCODEX, branch, helper, metrics, read_thread, run, session
from journal import journal, reconcile_preparations, summary, usage


def cpu_group(host):
    if not isinstance(host, str) or not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", host):
        raise ValueError("Choose a destination machine such as r730.")
    return f"qwen4-{host}-cpu"


async def quote(thread, turn, *, saved_branch=False, cpu_host=None):
    options = ["--target", cpu_group(cpu_host)] if cpu_host else []
    row = await helper("prepare-cpu", thread, "--turn", turn, "--json", *options)
    if cpu_host and row["model"] != cpu_group(cpu_host):
        raise ValueError("The quote is for a different CPU. No request sent.")
    if not saved_branch:
        return row
    offer = row.get("branch")
    if (row.get("action") != "quote-cpu" or row["thread"] != thread or row["turn"] != turn
            or not isinstance(offer, dict)
            or not re.fullmatch("[0-9a-f]{64}", str(offer.get("quote")))
            or any(type(offer.get(k)) is not int for k in
                   ("ram_cc", "disk_cc", "hold_cc", "max_new_tokens", "saved_tokens"))
            or offer["saved_tokens"] != row["saved_tokens"] or offer["max_new_tokens"] != 1151
            or not 0 < offer["ram_cc"] <= offer["disk_cc"] <= offer["hold_cc"] <= 2400000):
        raise ValueError("No bounded preparation available for this saved branch")
    return dict(offer, thread=thread, turn=turn, model=row["model"])


def cost(row):
    if "max_new_tokens" in row:
        return (f"up to {row['ram_cc']:,} CC RAM or {row['disk_cc']:,} disk"
                f" · hold {row['hold_cc']:,} CC")
    return (
        f"{row['ram_cc']:,} CC from RAM or {row['disk_cc']:,} from disk"
        f" · hold {row['hold_cc']:,} CC"
    )


def checked_branch_charge(offer, receipt, answer):
    """A completed order is either measured prefill or a verified RAM duplicate."""
    if (receipt.get("requests") != 1 or receipt.get("completed") != 1
            or receipt["pending"] or receipt["workers"] != [offer["model"]]
            or any(type(receipt[k]) is not int or receipt[k] < 0 for k in
                   ("resident", "accepted", "host_ram", "local_disk", "evaluated", "cc"))
            or receipt["resident"] or receipt["accepted"]):
        raise RuntimeError("Unexpected branch preparation receipt")
    fresh, charge = receipt["evaluated"], receipt["cc"]
    ram, disk = receipt["host_ram"], receipt["local_disk"]
    if answer == "PCC branch already prepared." and not (fresh or charge or ram or disk):
        return 0
    if (answer != "PCC branch prepared." or not 0 < fresh <= offer["max_new_tokens"]
            or (ram and disk) or ram + disk != offer["saved_tokens"]
            or not 0 < charge <= offer["ram_cc" if ram else "disk_cc"]):
        raise RuntimeError("Unconfirmed branch preparation")
    return charge


async def prepare(thread, max_input, max_chars, ttl, *, max_cc=None, fork_ready=False,
                  saved_branch=False, client=None, cpu_host=None):
    """Return settled CC, including zero on a verified duplicate. None means skipped."""
    parent = thread["id"]
    turn = thread["turns"][-1]
    anchor = turn["id"]
    if turn["status"] != "completed" or thread["modelProvider"] != "ncodex_webos":
        return
    terminal = thread.get("source") == "cli"
    if cpu_host and not saved_branch:
        raise ValueError("Use --cpu with --branch to select the machine for a saved answer.")
    if saved_branch and (not terminal or fork_ready):
        raise ValueError("Use --branch on a terminal GPU turn without --fork-ready")
    if terminal:
        if fork_ready:
            raise ValueError("For terminal chats use --max-cc to authorize preparation")
        row = await quote(parent, anchor, saved_branch=saved_branch, cpu_host=cpu_host)
        print(row["model"], "saved branch" if saved_branch else "/btw", cost(row), flush=True)
        if max_cc is None:
            flags = " --branch" if saved_branch else ""
            if cpu_host:
                flags += f" --cpu {cpu_host}"
            if row.get("saved_tokens", 0) >= max_input:
                flags += f" --max-input {min(321024, row['saved_tokens'] + 1)}"
            size = sum(len(str(t["items"])) for t in thread["turns"])
            if size > max_chars:
                flags += f" --max-chars {size}"
            print(
                f"Quote only. To prepare, run qtree warm {parent} --once{flags} "
                f"--turn {anchor} --max-cc {row['hold_cc']}",
                flush=True,
            )
            return
        if row["hold_cc"] > max_cc:
            print("Skipped. Hold exceeds remaining budget.", flush=True)
            return
    elif thread.get("source") != "vscode" or not fork_ready or max_cc is not None:
        raise ValueError(
            "Only terminal threads support quotes and CC caps. "
            "Use --fork-ready for a paid read-only qtree fork."
        )
    if sum(len(str(t["items"])) for t in thread["turns"]) > max_chars:
        print("Skipped large transcript", flush=True)
        return
    gpu_usage = await usage(parent, anchor)
    if len(gpu_usage["workers"]) != 1 or not gpu_usage["workers"][0].endswith("-gpu"):
        return
    if metrics(gpu_usage)["input_tokens"] + gpu_usage["accepted"] > max_input:
        print("Skipped large GPU turn", flush=True)
        return
    cpu = cpu_group(cpu_host) if cpu_host else gpu_usage["workers"][0][:-3] + "cpu"
    if terminal and row["model"] != cpu:
        raise RuntimeError("Quoted CPU does not match the GPU turn")
    if cpu not in {g["id"] for g in await helper("models", "--json")}:
        print("CPU unavailable", flush=True)
        return
    key = (parent, anchor, cpu + "/branch" if saved_branch else cpu)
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
        return

    def update(state, child=None, turn_id=None, cc=None):
        with journal() as db:
            db.execute(
                "UPDATE preparation SET state=?,child=?,turn=?,cc=? WHERE parent=? AND anchor=? AND cpu=?",
                (state, child, turn_id, cc, *key),
            )

    print("Preparing", cpu, "at", anchor, flush=True)
    child = turn_id = None

    def started(t):
        nonlocal turn_id
        turn_id = t
        update("running", child, t)

    try:
        if saved_branch:
            child = await branch(client, thread["cwd"], cpu, parent, anchor, side=True,
                                 terminal_cpu=True, preparation=(row["quote"], row["hold_cc"]))
            turn_id, answer = await run(client, child, "Prepare the saved CPU branch.", started)
            data = await usage(child, turn_id)
            charge = checked_branch_charge(row, data, answer)
            update("completed", child, turn_id, charge)
            print(summary(data) if charge else "Already prepared in RAM · 0 CC", flush=True)
            # Only the just-created control turn is hidden from normal browsing.
            try:
                await client.request("thread/archive", dict(threadId=child))
            except (OSError, RuntimeError):
                print("Preparation completed. Its control thread remains visible.", flush=True)
            return charge
        if terminal:
            result = await helper(
                "prepare-cpu",
                parent,
                "--turn",
                anchor,
                "--max-cc",
                str(row["hold_cc"]),
                "--json",
            )
            charge = result["charged_cc"]
            if (
                result["model"] != cpu
                or result["turn"] != anchor
                or result["thread"] != parent
                or type(charge) is not int
                or not 0 <= charge <= row["hold_cc"]
            ):
                raise RuntimeError("Mismatched preparation receipt")
            if result["action"] == "already-prepared" and charge == 0:
                update("completed", cc=0)
                print("Already prepared in RAM · 0 CC", flush=True)
                return 0
            receipt = result["receipt"]
            if result["action"] != "prepared" or receipt["cc"] != charge:
                raise RuntimeError("Unconfirmed preparation")
            update("completed", receipt["thread"], receipt["turn"], charge)
            print(summary(receipt), flush=True)
            return charge
        folder = Path(thread["cwd"])
        async with session(
            folder, [QCODEX, "-m", cpu, "--output-tokens", "16", "--thinking", "off"]
        ) as c:
            child = await branch(c, folder, cpu, parent, anchor, side=True)

            turn_id, _ = await run(c, child, "Use no tools. Reply only READY.", started)
            row = await usage(child, turn_id)
            if row["workers"] != [cpu] or not metrics(row)["input_tokens"]:
                raise RuntimeError("Unverified preparation worker")
            update("completed", child, turn_id, row["cc"])
            print(summary(row), flush=True)
            return row["cc"]
    except BaseException as exc:
        update("unconfirmed", child, turn_id)
        if child and turn_id:
            print(f"Check qcodex turn-usage --thread {child} --turn {turn_id} before retrying.", flush=True)
            if isinstance(exc, Exception):
                result = await reconcile_preparations(parent, anchor, child)
                if result:
                    print(f"Preparation {result[0]} · {result[1]:,} CC. Watcher stopped.", flush=True)
        raise


async def watch(args):
    end = time.monotonic() + args.seconds
    last = None
    count = 0
    remaining = args.max_cc
    saved_branch = getattr(args, "branch", False)
    options = dict(program=[QCODEX, "--timeout", "915"]) if saved_branch else {}
    async with session(".", socket=args.socket, **options) as c:
        while count < args.count and time.monotonic() < end:
            data = await read_thread(c, args.thread)
            if not data["turns"] and args.turn:
                raise ValueError("Thread has no completed turn")
            if data["turns"]:
                t = data["turns"][-1]
                if args.turn and (args.turn != t["id"] or t["status"] != "completed"):
                    raise ValueError(
                        "The selected turn is no longer the latest completed turn"
                    )
                if t["status"] == "completed" and t["id"] != last:
                    last = t["id"]
                    charge = await asyncio.wait_for(
                        prepare(
                            data,
                            args.max_input,
                            args.max_chars,
                            args.ttl,
                            max_cc=remaining,
                            fork_ready=args.fork_ready,
                            saved_branch=saved_branch,
                            client=c,
                            cpu_host=getattr(args, "cpu", None),
                        ),
                        1200,
                    )
                    if charge is not None:
                        count += 1
                        if remaining is not None:
                            remaining -= charge
                            print(f"{remaining:,} CC left in this run", flush=True)
            if (
                args.once
                or args.turn
                or count == args.count
                or (not remaining and not args.fork_ready)
            ):
                return
            await asyncio.sleep(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thread")
    p.add_argument("--socket", help="Read turns from this local app-server Unix socket")
    p.add_argument("--once", action="store_true", help="Only check the latest turn now")
    p.add_argument("--turn", help="Only check this turn, provided it is still latest")
    p.add_argument("--cpu", metavar="HOST", help="Use an already copied parent with --branch")
    p.add_argument("--branch", action="store_true",
                   help="Prepare saved qtree c branches. Default prepares terminal /btw --cpu.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--max-cc",
        type=int,
        help="Authorize terminal preparation up to this total, including holds. Default is a free quote.",
    )
    mode.add_argument(
        "--fork-ready",
        action="store_true",
        help="Authorize a paid READY prompt for read-only qtree forks without a CC cap",
    )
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
    p.add_argument(
        "--ttl",
        type=int,
        default=3600,
        help="Seconds to wait before preparing the same turn again (default 3600)",
    )
    args = p.parse_args()
    if min(args.count, args.seconds, args.max_input, args.max_chars, args.ttl) < 1:
        p.error("Limits must be positive")
    if args.max_cc is not None and not 1 <= args.max_cc <= 2400000:
        p.error("Choose a limit between 1 and 2,400,000 CC")
    try:
        asyncio.run(watch(args))
    except (ValueError, RuntimeError, TimeoutError) as exc:
        p.exit(1, f"{exc or 'Preparation timed out'}\n")
