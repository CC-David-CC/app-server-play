"""Browse Qcodex turns and branch from any completed answer."""

import argparse
import asyncio
import curses
import difflib
import os
import re
import socket as network
import subprocess
import sys
import textwrap
import unicodedata
from collections import defaultdict
from pathlib import Path
from uuid import UUID

import fleet_config
from cache_status import status as cache_status
from fleet import QCODEX, ReceiptPending, branch, helper, read_thread, run, session
from journal import active_controls, index, recommend, reconcile_preparations, summary, usage
from warm import cost, cpu_group, quote


def messages(turn):
    question, answer = [], []
    for item in turn["items"]:
        if item["type"] == "userMessage":
            question.extend(c["text"] for c in item["content"] if c["type"] == "text")
        if item["type"] == "agentMessage":
            answer.append(item["text"])
    return "\n".join(question), "\n".join(answer)


def flatten(threads, controls=()):
    children = defaultdict(list)
    owned = {}
    roots = []
    for tid, t in threads.items():
        parent = t.get("forkedFromId")
        inherited = {v["id"] for v in threads.get(parent, {}).get("turns", [])}
        common = [v["id"] for v in t["turns"] if v["id"] in inherited]
        if common:
            children[common[-1]].append(tid)
        else:
            roots.append(tid)
        owned[tid] = [v for v in t["turns"] if v["id"] not in inherited]
    visited = set()

    def walk(tid, level):
        if tid in visited:
            return
        visited.add(tid)
        t = threads[tid]
        for i, turn in enumerate(owned[tid], 1):
            q, a = messages(turn)
            model = (t.get("model") or "?").removeprefix("qwen4-")
            name = " ".join((t.get("name") or "").split())
            parent_name = threads.get(t.get("forkedFromId"), {}).get("name")
            question = " ".join((q or a).split())[:100]
            if (
                i == 1
                and name
                and name != parent_name
                and not question.startswith(name.rstrip("…"))
            ):
                question = f"{name[:40]} · {question}"
            state = "" if turn["status"] == "completed" else f"[{turn['status']}] "
            if (t.get("forkedFromId"), tid, turn["id"]) in controls:
                state = "[preparation requested · check i on parent] "
            label = f"{'  ' * level}{'└ ' if level else ''}{i:02} {model}  {state}{question}"
            if not state and i == len(owned[tid]):
                label += "  ← latest"
            yield t, turn, label
            for child in children[turn["id"]]:
                yield from walk(child, level + 1)

    for tid in sorted(roots, key=lambda tid: threads[tid]["updatedAt"], reverse=True):
        yield from walk(tid, 0)


async def load(c, root=None, issues=None):
    if issues is not None:
        issues.clear()

    def problem(tid, exc):
        message = f"Could not read {tid} · {exc}"
        if issues is None:
            print(message, file=sys.stderr)
        else:
            issues.append(message)

    params = {"limit": 80, "modelProviders": ["ncodex_webos"], "sortKey": "updated_at"}
    data = {}
    while True:
        page = await c.request("thread/list", params)
        for t in page["data"]:
            try:
                # The list response can omit fork ancestry. In a scoped view
                # discover it without fetching unrelated transcripts.
                if root:
                    response = await c.request(
                        "thread/read", {"threadId": t["id"], "includeTurns": False}
                    )
                    thread = response["thread"]
                else:
                    thread = await read_thread(c, t["id"])
            except RuntimeError as exc:
                problem(t["id"], exc)
                continue
            data[t["id"]] = thread
        if not page.get("nextCursor"):
            break
        params["cursor"] = page["nextCursor"]
    if root:
        ids = {root}
        while (
            more := {tid for tid, t in data.items() if t.get("forkedFromId") in ids}
            - ids
        ):
            ids.update(more)
        selected = {root: await read_thread(c, root)}
        for tid in data:
            if tid in ids and tid != root:
                try:
                    selected[tid] = await read_thread(c, tid)
                except RuntimeError as exc:
                    problem(tid, exc)
        data = selected
    index(data)
    return list(flatten(data, active_controls()))


def worktree(folder, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,60}", name):
        raise ValueError("Use a short branch name with letters, numbers, - or _")
    root = Path(
        subprocess.check_output(
            ["git", "-C", folder, "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    out = root.parent / (root.name + "-" + name)
    subprocess.run(
        ["git", "-C", root, "worktree", "add", "-b", "task/" + name, out, "HEAD"],
        check=True,
        capture_output=True,
    )
    return out


async def ask(c, t, turn, choice, query, folder=None, *, cpu_host=None):
    if turn["status"] != "completed" or not query.strip():
        raise ValueError("Choose a completed turn and enter a question")
    model = t["model"]
    terminal_cpu = choice == "cpu" and t.get("source") == "cli"
    if choice in ("cpu", "gpu"):
        r = await usage(t["id"], turn["id"])
        if len(r["workers"]) != 1:
            raise ValueError("Select a turn that used one named worker")
        if choice == "cpu" and r["workers"][0].endswith("-cpu"):
            raise ValueError(
                "Press f to continue this CPU answer on a separate branch, or g to use the GPU."
            )
        model = r["workers"][0].rsplit("-", 1)[0] + "-" + choice
        if choice == "cpu" and cpu_host:
            if not terminal_cpu:
                raise ValueError("Select a saved terminal GPU turn for remote CPU questions.")
            model = cpu_group(cpu_host)
        if terminal_cpu:
            if t["turns"][-1]["id"] != turn["id"] or not r["workers"][0].endswith(
                "-gpu"
            ):
                raise ValueError(
                    "Choose the latest saved GPU turn. Press f on the older GPU turn to create a separate paid GPU save first."
                )
            current = await quote(t["id"], turn["id"], cpu_host=cpu_host)
            if current["model"] != model:
                raise ValueError("The available CPU has changed. Refresh the tree.")
    if model not in {g["id"] for g in await helper("models", "--json")}:
        raise ValueError("Unknown worker group")
    child = await branch(
        c,
        folder or t["cwd"],
        model,
        t["id"],
        turn["id"],
        side=choice in ("cpu", "gpu"),
        terminal_cpu=terminal_cpu,
    )
    tid, answer = await run(c, child, query)
    try:
        row = await usage(child, tid)
    except ReceiptPending:
        return child, answer, (
            "Answer saved. Worker and CC unconfirmed. Press i on this branch to check again."
            f"\n{child} / {tid}"
        )
    if row["workers"] != [model]:
        raise RuntimeError("Unexpected worker receipt")
    return child, answer, summary(row)


def line(screen, y, s, style=0):
    height, width = screen.getmaxyx()
    if y < height and width > 1:
        try:
            screen.addnstr(
                y,
                0,
                "".join(c if c.isprintable() else " " for c in s),
                width - 1,
                style,
            )
        except curses.error:
            pass


def prompt(screen, label):
    """Keep the full edit buffer when input scrolls past the last column."""
    def cells(ch):
        if unicodedata.combining(ch):
            return 0
        return 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1

    text, cursor = [], 0
    while True:
        h, w = screen.getmaxyx()
        if w < 12 or h < 2:
            raise ValueError("Widen the window to enter text")
        before = label + "".join(text[:cursor])
        start, pos = len(before), 0
        while start and pos + cells(before[start - 1]) <= w - 3:
            start -= 1
            pos += cells(before[start])
        view = ("…" if start else "") + before[start:]
        pos += bool(start)
        room = w - 1 - pos
        for ch in text[cursor:]:
            room -= cells(ch)
            if room < 0:
                break
            view += ch
        screen.move(h - 1, 0)
        screen.clrtoeol()
        line(screen, h - 1, view)
        screen.move(h - 1, pos)
        screen.refresh()
        key = screen.get_wch()
        if key in ("\n", "\r", curses.KEY_ENTER):
            return "".join(text).strip()
        if key == "\x1b":
            return ""
        if key in (curses.KEY_BACKSPACE, "\b", "\x7f") and cursor:
            cursor -= 1
            text.pop(cursor)
        elif key == curses.KEY_DC and cursor < len(text):
            text.pop(cursor)
        elif key == curses.KEY_LEFT:
            cursor = max(0, cursor - 1)
        elif key == curses.KEY_RIGHT:
            cursor = min(len(text), cursor + 1)
        elif key in (curses.KEY_HOME, "\x01"):
            cursor = 0
        elif key in (curses.KEY_END, "\x05"):
            cursor = len(text)
        elif key == "\x15":
            del text[:cursor]
            cursor = 0
        elif isinstance(key, str) and key.isprintable():
            if len(text) >= 4096:
                raise ValueError("Question exceeds 4,096 characters. Nothing sent.")
            text.insert(cursor, key)
            cursor += 1


def detail(screen, s):
    offset = 0
    while True:
        screen.erase()
        h, w = screen.getmaxyx()
        lines = [
            part
            for row in s.splitlines()
            for part in (textwrap.wrap(row, max(1, w - 2)) or [""])
        ]
        for i, row in enumerate(lines[offset : offset + max(1, h - 1)]):
            line(screen, i, row)
        line(screen, h - 1, "↑↓ scroll   PgUp/PgDn   q back", curses.A_REVERSE)
        key = screen.getch()
        if key in [27, 10, ord("q")]:
            return
        offset = max(
            0,
            min(
                max(0, len(lines) - h + 1),
                offset
                + {
                    curses.KEY_UP: -1,
                    curses.KEY_DOWN: 1,
                    curses.KEY_NPAGE: h - 1,
                    curses.KEY_PPAGE: 1 - h,
                }.get(key, 0),
            ),
        )


def launch_preparation(parent, turn, args, socket):
    """Detach so the authorized job can finish even after the user closes qtree."""
    log = Path.home() / ".local/state/number-lab"
    log.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = log / "warm.log"
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("warm.py")),
        parent,
        "--once",
        "--turn",
        turn,
        *args,
    ]
    if socket:
        cmd.extend(["--socket", socket])
    with path.open("a") as out:
        subprocess.Popen(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return path


async def assign(screen, thread, turn):
    from portable import FLEET, display, jobs, prepare, submit

    if turn["status"] != "completed":
        raise ValueError("Choose a completed answer to send")
    targets = sorted(FLEET.clients - {network.gethostname()})
    target = prompt(screen, "Destination " + " / ".join(targets) + " > ")
    if not target:
        return
    if target not in targets:
        raise ValueError("Choose one of the configured destination names")
    models = [entry["id"] for entry in await helper("models", "--json")
              if entry["id"].endswith("-gpu")]
    model = prompt(screen, "GPU host " + " / ".join(m[6:-4] for m in models) + " > ")
    if not model:
        return
    model = "qwen4-" + model + "-gpu"
    if model not in models:
        raise ValueError("Choose an available GPU host")
    question = prompt(screen, "Question for the other Surface (empty cancels) > ")
    if not question:
        return
    repo = prompt(screen, "Destination clone path (empty for a scratch folder) > ") or None
    task = prompt(screen, "New task name (empty cancels) > ") if repo else None
    if repo and not task:
        return
    data = prepare(thread, [turn["id"]], target, model, question, repo, task)
    selected = data["selection"][0]
    path = f"{repo} · task/{task}" if repo else "Private scratch directory"
    detail(screen, f"{target} · {model} · read-only · paid\n{path}\n\n"
           f"Selected question\n{selected['question']}\n\nSelected reply\n{selected['answer']}"
           f"\n\nNew question\n{question}\n\nPress q to review the confirmation.")
    if prompt(screen, f"Send to {target} and spend CC? [y/N] ") == "y":
        line(screen, screen.getmaxyx()[0] - 1, "Assignment " + jobs.identity(data)["job"])
        screen.refresh()
        detail(screen, display(await submit(data)))


async def view_jobs(screen):
    from portable import describe, display, jobs, result

    rows = jobs.recent()
    if not rows:
        detail(screen, "No assignments on this Surface. Press s to send a selected turn.")
        return
    detail(screen, "Recent assignments on " + network.gethostname()
           + "\nPress q, then type a number to retrieve its result.\n\n"
           + "\n".join(f"{i}. {describe(row)}" for i, row in enumerate(rows, 1)))
    number = prompt(screen, "Read result number (empty cancels) > ")
    if number:
        if not number.isdecimal() or not 1 <= int(number) <= len(rows):
            raise ValueError("Choose a listed number")
        detail(screen, display(await result(rows[int(number) - 1]["job"])))


async def ui(screen, c, root, rows, socket=None, issues=None, cpu_host=None):
    pos = 0
    marked = None
    while True:
        if not rows:
            raise ValueError("No stored turns")
        pos = min(pos, len(rows) - 1)
        t, v, _ = rows[pos]
        q, a = messages(v)
        screen.erase()
        h, w = screen.getmaxyx()
        line(
            screen,
            0,
            f"Qcodex · {network.gethostname()}   ↑↓ select   Enter read   i cache   m mark   d compare   r refresh   q quit",
            curses.A_BOLD,
        )
        line(
            screen,
            1,
            f"f fork  c CPU {cpu_host or ''}  g GPU  s send  j jobs  w worktree  p /btw  P warm c  ! issues",
        )
        size = max(1, h - 6)
        first = max(0, min(pos - size // 2, len(rows) - size))
        for i, (_, item, label) in enumerate(rows[first : first + size], first):
            line(
                screen,
                i - first + 3,
                ("* " if marked and item["id"] == marked[0] else "  ") + label,
                curses.A_REVERSE if i == pos else 0,
            )
        line(screen, h - 3, "Answer   " + " ".join(a.split()))
        line(screen, h - 2, t["id"] + " / " + v["id"])
        line(
            screen,
            h - 1,
            (f"! {len(issues)} unavailable  " if issues else "")
            + "Each prompt makes a new branch and spends CC. Your original stays in place.",
        )
        key = screen.getch()
        if key == ord("q"):
            return
        pos = max(
            0,
            min(
                len(rows) - 1,
                pos
                + {
                    curses.KEY_DOWN: 1,
                    curses.KEY_UP: -1,
                    curses.KEY_NPAGE: size,
                    curses.KEY_PPAGE: -size,
                }.get(key, 0),
            ),
        )
        try:
            if key == ord("s"):
                await assign(screen, t, v)
            if key == ord("j"):
                await view_jobs(screen)
            if key == ord("!") and issues:
                detail(screen, "\n\n".join(issues))
            if key in (10, curses.KEY_ENTER):
                detail(screen, q + "\n\n" + a + "\n\n" + t["cwd"])
            if key == ord("m"):
                marked = (v["id"], a)
            if key == ord("d"):
                if not marked:
                    raise ValueError("Press m on the first answer")
                delta = difflib.unified_diff(
                    marked[1].splitlines(),
                    a.splitlines(),
                    fromfile=marked[0],
                    tofile=v["id"],
                    lineterm="",
                )
                detail(screen, "\n".join(delta) or "Answers are identical")
            if key == ord("i"):
                await reconcile_preparations(t["id"], v["id"])
                for child, cv, _ in rows:
                    if (
                        child.get("forkedFromId") == t["id"]
                        and any(x["id"] == v["id"] for x in child["turns"])
                        and cv["status"] == "completed"
                    ):
                        await usage(child["id"], cv["id"])
                detail(
                    screen,
                    summary(await usage(t["id"], v["id"]))
                    + "\n\n"
                    + recommend(t["id"], v["id"])
                    + "\n\n"
                    + await cache_status(t["id"], v["id"]),
                )
            if key == ord("w"):
                name = prompt(
                    screen, "New task name from current Git HEAD (empty cancels) > "
                )
                if name:
                    dest = worktree(t["cwd"], name)
                    detail(
                        screen,
                        "Created "
                        + str(dest)
                        + "\nBranch task/"
                        + name
                        + "\nUncommitted changes stay in the original.",
                    )
            if key in (ord("p"), ord("P")):
                saved_branch = key == ord("P")
                if v["id"] != t["turns"][-1]["id"] or v["status"] != "completed":
                    raise ValueError(
                        "Select the latest completed GPU turn to prepare the CPU"
                    )
                if t.get("source") == "cli":
                    row = await quote(t["id"], v["id"], saved_branch=saved_branch,
                                      cpu_host=cpu_host if saved_branch else None)
                    target = "c" if saved_branch else "/btw"
                    label = f"{target} {row['model']} · {cost(row)}. Prepare? [y/N] "
                    args = [
                        "--max-cc",
                        str(row["hold_cc"]),
                        "--ttl",
                        "1",
                        "--max-input",
                        "321024",
                        "--max-chars",
                        str(sum(len(str(x["items"])) for x in t["turns"])),
                    ]
                    if saved_branch:
                        args.append("--branch")
                        if cpu_host:
                            args.extend(["--cpu", cpu_host])
                elif saved_branch:
                    raise ValueError("Choose the latest saved GPU turn of a Qcodex terminal chat.")
                elif t.get("source") == "vscode":
                    label = "Send one paid READY prompt without a CC cap? [y/N] "
                    args = ["--fork-ready"]
                else:
                    raise ValueError("Choose a Qcodex terminal or read-only qtree chat")
                if len(label) + 2 > w:
                    detail(screen, label.rsplit(" [y/N]", 1)[0])
                    label = "Authorize this CPU preparation? [y/N] "
                    if len(label) + 2 > w:
                        raise ValueError("Widen the window to confirm.")
                if prompt(screen, label) == "y":
                    log = launch_preparation(t["id"], v["id"], args, socket)
                    detail(
                        screen,
                        "Preparation requested. Press i to check status. Log at "
                        + str(log),
                    )
            if key in map(ord, "fcg"):
                choice = {ord("f"): "fork", ord("c"): "cpu", ord("g"): "gpu"}[key]
                label = choice + " · paid prompt (empty cancels) > "
                if choice == "cpu" and t.get("source") == "cli":
                    label = f"{cpu_host or 'Local'} CPU · paid read-only fork · first can take minutes > "
                if choice == "fork" and (t.get("model") or "").endswith("-cpu"):
                    label = "CPU · paid follow-up on a new fork (empty cancels) > "
                if len(label) + 2 > w:
                    detail(screen, label.removesuffix(" > "))
                    label = "Paid prompt > "
                query = prompt(screen, label)
                if query:
                    line(screen, h - 1, "Working …".ljust(w - 1))
                    screen.refresh()
                    child, answer, stats = await ask(c, t, v, choice, query, cpu_host=cpu_host)
                    detail(screen, stats + "\n\n" + answer)
                    rows = await load(c, root, issues)
                    pos = next(
                        (i for i, r in enumerate(rows) if r[0]["id"] == child), pos
                    )
            if key == ord("r"):
                rows = await load(c, root, issues)
        except (
            ValueError,
            LookupError,
            RuntimeError,
            OSError,
            subprocess.CalledProcessError,
        ) as exc:
            detail(screen, str(exc))


async def main(args):
    async with session(".", [QCODEX, "--timeout", "915"], socket=args.socket) as c:
        issues = None if args.list else []
        rows = await load(c, args.root, issues)
        if args.list:
            for t, v, label in rows:
                print(t["id"], v["id"], label)
            return
        screen = curses.initscr()
        try:
            curses.noecho()
            curses.cbreak()
            screen.keypad(True)
            await ui(screen, c, args.root, rows, args.socket, issues, args.cpu)
        finally:
            screen.keypad(False)
            curses.nocbreak()
            curses.echo()
            curses.endwin()


def remote_browser(options):
    # Pass only browser options. The remote qtree keeps its own cwd, credentials,
    # sockets and journal. There is no shell command or prompt argument here.
    if options.expect_host:
        raise ValueError("Nested browser destinations are not supported")
    args = ["--expect-host", options.on]
    if options.root:
        args.extend(["--root", str(UUID(options.root))])
    if options.cpu:
        args.extend(["--cpu", options.cpu])
    if options.socket:
        if not Path(options.socket).is_absolute() or not options.socket.isprintable():
            raise ValueError("Provide an absolute socket path on the remote Surface")
        args.extend(["--socket", options.socket])
    if options.list:
        args.append("--list")
    elif not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Use a terminal for the interactive tree or pass --list")
    return fleet_config.load().ssh(network.gethostname(), options.on, args,
                                   interactive=not options.list)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        prog="qtree", description=__doc__,
        epilog="Use qtree on SURFACE to open another tree. Commands with their own --help include "
               "send, jobs, result, review, cache, warm, quote, storage and locate.",
    )
    p.add_argument("--on", metavar="SURFACE", help="Open the tree on the Surface holding the original chat")
    p.add_argument("--expect-host", help=argparse.SUPPRESS)
    p.add_argument("--root")
    p.add_argument("--cpu", metavar="HOST", help="Select a previously copied checkpoint for c and Shift+P")
    p.add_argument("--list", action="store_true")
    p.add_argument("--socket")
    options = p.parse_args()
    if options.expect_host and options.expect_host != network.gethostname():
        p.error("Unexpected destination Surface")
    if options.cpu is not None:
        if not options.root:
            p.error("--cpu requires the explicit source chat --root THREAD")
        cpu_group(options.cpu)
    if options.on:
        try:
            command = remote_browser(options)
        except ValueError as exc:
            p.error(str(exc))
        os.execvp(command[0], command)
    asyncio.run(main(options))
