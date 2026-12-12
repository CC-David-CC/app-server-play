"""Read this account's managed disk inventory without generating a turn."""

import argparse
import asyncio
from uuid import UUID

from fleet import helper


async def inventory(thread):
    row = await helper("cache", "--thread", thread)
    if row.get("thread") != thread or row.get("action") != "status":
        raise ValueError("Unexpected cache response")
    return row


def describe(row):
    lines = ["Managed disk copies for this thread"]
    for copy in row["copies"]:
        kind = {"automatic": "Temporary", "named": "Named tip"}[copy["kind"]]
        text = f"{copy['worker']} · {kind} · {copy['bytes'] / (1 << 20):,.1f} MiB"
        if copy.get("tokens"):
            text += f" · {copy['tokens']:,} saved tokens"
        if copy.get("cold_input_cc") is not None:
            text += f" · about {copy['cold_input_cc']:,} CC to reread"
        lines.append(text)
    if not row["copies"]:
        lines.append("No verified disk copies.")
    if row["unavailable"]:
        lines.append("Unavailable · " + ", ".join(row["unavailable"]))
    if row["unsupported"]:
        lines.append("Unmanaged · " + ", ".join(row["unsupported"]))
    if row["busy"]:
        lines.append("A request is still settling.")
    lines.append(f"Storage · {row['storage_cc_per_day']:,} CC/day")
    lines.append(
        "The receipt after a reply confirms actual reuse. A copy may cover a different turn."
    )
    return "\n".join(lines)


async def status(thread):
    try:
        return describe(await inventory(thread))
    except (RuntimeError, OSError, KeyError, ValueError, TypeError):
        return "Disk inventory unavailable. Use Qcodex 0.174.4 or later with a configured WebOS key."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("thread", type=UUID)
    args = parser.parse_args()
    print(asyncio.run(status(str(args.thread))))
