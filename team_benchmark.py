"""Isolated synthetic two-GPU locality check with installed qtree APIs and live receipts."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

HOSTS = ("llm-49", "llm-60")
TEXT = (
    "Synthetic lookup. The batch code is PEAR. The quality code is LIME. Reply READY."
)
ASK = (
    ("Return the batch code only.", "PEAR"),
    ("Return the quality code only.", "LIME"),
)


async def measure():
    import team_engine as engine
    import team_store as db

    async def seed(h):
        row = await engine.preview(
            TEXT, gpu=f"qwen4-{h}-gpu", workers=[f"qwen4-{k}-cpu" for k in HOSTS]
        )
        run = engine.Run(db.approve(row["id"], row["proof"]))
        print("Run", h, run.rid, flush=True)
        run.parent, run.anchor = await run.seed(TEXT)
        return run

    async def ask(run, host, phase):
        target = f"qwen4-{host}-cpu"
        for i, (prompt, expected) in enumerate(ASK):
            key = f"{phase}-{i}"
            answer = await run.worker(key, "lookup", target, prompt)
            if answer.strip() != expected:
                raise ValueError("Lookup failed in " + key)
            print(run.rid, key, target, expected, flush=True)

    runs = await asyncio.gather(*(seed(h) for h in HOSTS))
    await asyncio.gather(*(ask(run, h, "local") for run, h in zip(runs, HOSTS)))
    # One WebOS account may reserve one transfer at a time.
    for run, h in zip(runs, reversed(HOSTS)):
        target = f"qwen4-{h}-cpu"
        await run.prepare(target, run.s["workers"][target])
    await asyncio.gather(
        *(ask(run, h, "remote") for run, h in zip(runs, reversed(HOSTS)))
    )
    for run in runs:
        run.save("completed")
        print(
            json.dumps(
                {
                    k: {
                        f: j.get(f)
                        for f in (
                            "target",
                            "seconds",
                            "cc",
                            "resident",
                            "local_disk",
                            "host_ram",
                            "evaluated",
                            "answer",
                            "size",
                        )
                    }
                    for k, j in run.steps.items()
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--send",
        action="store_true",
        help="Authorize two GPU seeds, two copies and eight CPU answers",
    )
    parser.add_argument(
        "--state",
        type=Path,
        required=True,
        help="New private directory outside the normal service journal",
    )
    args = parser.parse_args()
    if not args.send:
        print(
            "Preview only. Two GPU turns, two copies and eight CPU answers on", *HOSTS
        )
        sys.exit()
    os.umask(0o077)
    args.state.mkdir(mode=0o700)
    os.environ["XDG_STATE_HOME"] = str(args.state.resolve())
    sys.path.insert(0, str((Path.home() / ".local/bin/qtree").resolve().parent))
    asyncio.run(measure())
