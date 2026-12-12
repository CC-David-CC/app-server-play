"""Start with: python3 lesson.py codex --trace"""

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from transport import Client, connect


def worker_id(model=None):
    """Select a named CPU/GPU group from this Qcodex installation."""
    groups = json.loads(subprocess.check_output(["qcodex", "models", "--json"]))
    names = {g["id"] for g in groups
             if g.get("worker_group", {}).get("processor") in ("cpu", "gpu")}
    if model is None:
        listing = subprocess.check_output(["qcodex", "models"], text=True)
        model = next((line.split()[1] for line in listing.splitlines()
                      if line.startswith("* ")), None)
    if model not in names:
        raise ValueError("Choose a named CPU/GPU group with --model. See qcodex models.")
    return model


async def open_thread(client, program, folder, model=None):
    # 1. Introduce our Python app once per connection.
    info = await client.request("initialize", {
        "clientInfo": {"name": "number_lab", "title": "Number Lab", "version": "1.0"}
    })
    await client.send({"method": "initialized"})
    print("Connected to", info["userAgent"], flush=True)

    if program == "codex" and model is None:
        models = (await client.request("model/list", {"limit": 100}))["data"]
        model = next((m["model"] for m in models if m.get("isDefault")), None)
        if not model:
            raise RuntimeError("No available default OpenAI model")

    # 2. Open one temporary conversation. No user prompt has been sent.
    settings = {
        "cwd": folder, "ephemeral": True,
        "sandbox": "read-only", "approvalPolicy": "never",
        "config": {"web_search": "disabled", "features.shell_tool": False,
                   "features.apps": False, "features.multi_agent": False},
    }
    if model:
        settings["model"] = model
    result = await client.request("thread/start", settings)
    thread_id = result["thread"]["id"]
    print("Thread  ", thread_id)
    print("Provider", result["modelProvider"])
    print("Model   ", result["model"], flush=True)
    expected = {"codex": "openai", "qcodex": "ncodex_webos"}[program]
    if result["modelProvider"] != expected or (model and model != result["model"]):
        raise RuntimeError("Unexpected provider or model. No prompt sent.")
    if result["sandbox"]["type"] != "readOnly":
        raise RuntimeError("Expected a read-only sandbox. No prompt sent.")

    return thread_id


async def ask(client, thread_id, prompt):
    # 3. Each prompt starts a new turn in that same conversation.
    reply = await client.request("turn/start", {
        "threadId": thread_id,
        "input": [{"type": "text", "text": prompt}],
    })
    turn_id = reply["turn"]["id"]
    print("Turn    ", turn_id, flush=True)
    return await show_answer(client, thread_id, turn_id)


async def show_answer(client, thread_id, turn_id):
    # 4. The reply to turn/start is a receipt. The answer arrives as events.
    last_answer = None
    streamed = set()
    while True:
        event = await client.event()
        method, data = event.get("method"), event.get("params") or {}
        if data.get("threadId") != thread_id:
            continue
        if method == "error" and data.get("turnId") == turn_id and data.get("willRetry"):
            message = (data.get("error") or {}).get("message") or "Transient error"
            print("The app server is retrying the current turn.", message, file=sys.stderr, flush=True)
            continue
        if method == "turn/completed" and data["turn"]["id"] == turn_id:
            turn = data["turn"]
            if turn["status"] != "completed":
                error = turn.get("error") or {}
                raise RuntimeError(error.get("message") or turn["status"])
            if last_answer is None:
                raise RuntimeError("Turn completed without an assistant message.")
            return last_answer
        if data.get("turnId") != turn_id:
            continue
        if method == "item/agentMessage/delta":
            streamed.add(data["itemId"])
            print(data["delta"], end="", flush=True)
        elif method == "item/completed" and data["item"]["type"] == "agentMessage":
            item = data["item"]
            last_answer = item["text"]
            print("" if item["id"] in streamed else item["text"], flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=["codex", "qcodex"])
    parser.add_argument("--model", help="Request a specific model ID in thread/start")
    parser.add_argument("--ask", action="append", help="Send a prompt. Repeat for follow-ups.")
    parser.add_argument("--trace", action="store_true", help="Show requests and incoming event names")
    parser.add_argument("--socket", type=Path, help="Connect to an existing local server by path")
    args = parser.parse_args()
    if args.program == "qcodex" and (args.model or args.ask):
        args.model = worker_id(args.model)
    with tempfile.TemporaryDirectory(prefix="number-lab-") as folder:
        async with connect(args.program, args.socket, folder) as (send, receive):
            async with asyncio.timeout(600):
                client = Client(send, receive, args.trace)
                thread = await open_thread(client, args.program, folder, args.model)
                if not args.ask:
                    print("Stopped before turn/start. Add --ask to send a prompt.")
                for prompt in args.ask or []:
                    await ask(client, thread, prompt)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except TimeoutError:
        sys.exit("Timed out waiting for the server.")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
