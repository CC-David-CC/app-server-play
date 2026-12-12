"""Number Lab. Run with no flags to preview the handoff without a model call."""

import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile

from lesson import ask, open_thread, worker_id
from transport import Client, connect


async def run_turn(program, model, prompt):
    with tempfile.TemporaryDirectory(prefix="number-lab-") as folder:
        async with connect(program, None, folder) as streams:
            client = Client(*streams, trace=False)
            thread = await open_thread(client, program, folder, model)
            return await ask(client, thread, prompt)


async def handoff(live, model):
    if live:
        model = worker_id(model)
    # Only a validated list of four digits can cross between providers.
    task = "Make a four-digit test case with exactly three distinct digits. " \
           "Reply only with a JSON array of four integers from 0 to 9. No tools."
    print("Python → Codex", task)
    answer = await run_turn("codex", None, task) if live else "[3, 8, 3, 1]"
    digits = json.loads(answer)
    if not (isinstance(digits, list) and len(digits) == 4
            and all(type(n) is int and 0 <= n <= 9 for n in digits)
            and len(set(digits)) == 3):
        raise ValueError("Rejected the first answer before sending anything to Qcodex.")

    task = "Convert this JSON array to one CSV row, preserving order. " \
           "Return only the row, no spaces or tools. " + json.dumps(digits)
    print("Python → Qcodex", task)
    row = await run_turn("qcodex", model, task) if live else "3,8,3,1"
    # Qwen sometimes introduces the answer. Accept exactly one CSV line.
    rows = [line.strip() for line in row.splitlines()
            if re.fullmatch(r"[0-9](?:,[0-9]){3}", line.strip())]
    if rows != [",".join(map(str, digits))]:
        raise ValueError("CSV failed validation.")
    print("Validated CSV", rows[0])
    duplicate = next(n for n in digits if digits.count(n) > 1)
    print("Python verified the row. Repeated digit =", duplicate)
    review = ("Independently review the following digit transformation. "
              "If order and digits are preserved, reply only with the single repeated digit. "
              "Otherwise return INVALID. No tools. Input " + json.dumps(digits) + " CSV " + rows[0])
    verdict = await run_turn("codex", None, review) if live else "3"
    if verdict.strip() != str(duplicate):
        raise ValueError("OpenAI review disagreed with Python.")
    print("Review agrees with Python.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send two OpenAI turns and one Qcodex turn")
    parser.add_argument("--model", help="Qcodex worker ID (defaults to the starred group)")
    args = parser.parse_args()
    if not args.live:
        print("Preview using sample replies. No servers will start.")
    try:
        asyncio.run(asyncio.wait_for(handoff(args.live, args.model), 600))
    except TimeoutError:
        sys.exit("Timed out waiting for the servers.")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
