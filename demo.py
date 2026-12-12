"""Billable synthetic history, fork and CPU preparation test."""

import argparse
import fleet_config
import asyncio
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from benchmark import digest
from fleet import ROOT, session, branch, read_thread, run, metrics
from journal import usage, summary, index
from warm import prepare


async def test(host):
    ROOT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=ROOT, prefix="synthetic-"))
    subprocess.run(["git", "init", "-q", "-b", "main", folder], check=True)
    subprocess.run(
        ["git", "-C", folder, "commit", "-q", "--allow-empty", "-m", "Start lab"],
        check=True,
    )
    gpu = f"qwen4-{host}-gpu"
    cpu = f"qwen4-{host}-cpu"
    numbers = [str(n) for n in secrets.SystemRandom().sample(range(1000, 9999), 3)]
    async with session(folder) as c:
        parent = await branch(c, folder, gpu)
        print("Synthetic thread", parent, folder, flush=True)
        await c.request(
            "thread/name/set", dict(threadId=parent, name="Number Lab · " + host)
        )
        rows = "\n".join(
            f"Record {i:04d}  sample {i * 3 % 57:02d}  status passed"
            for i in range(320)
        )
        anchors = []
        for i, number in enumerate(numbers):
            turn, _ = await run(
                c,
                parent,
                (rows + "\n" if not i else "")
                + f"Set the current code to {number}. Replace any previous code. Reply only READY. No tools.",
            )
            anchors.append(turn)
            print(turn, number, summary(await usage(parent, turn)), flush=True)
        source = await read_thread(c, parent)
        before = digest(source["turns"])

        async def check(i, worker, side):
            start = time.monotonic()
            child = await branch(c, folder, worker, parent, anchors[i], side=side)
            turn, answer = await run(
                c,
                child,
                "What is the current code? Reply only with four digits. No tools.",
            )
            wall = time.monotonic() - start
            row = await usage(child, turn)
            print(
                child, answer, summary(row), round(wall, 3), "wall seconds", flush=True
            )
            assert row["workers"] == [worker] and answer.strip() == numbers[i]
            assert digest((await read_thread(c, parent))["turns"]) == before
            if worker == cpu:
                assert wall < 10 and metrics(row)["reuse_pct"] >= 95
            return await read_thread(c, child)

        warm = asyncio.create_task(prepare(source, 10000, 100000, 3600))
        historical = await check(0, gpu, False)
        assert await warm
        prepared = await check(-1, cpu, True)
        index({t["id"]: t for t in (source, historical, prepared)})
        assert not await prepare(source, 10000, 100000, 3600)
        print("PASS", parent, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=sorted(fleet_config.load().readers))
    asyncio.run(asyncio.wait_for(test(p.parse_args().host), 1800))
