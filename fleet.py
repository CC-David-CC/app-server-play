"""App-server requests shared by the controller and the fork benchmark."""
import asyncio
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from transport import Client, connect

ROOT = Path(os.getenv("XDG_STATE_HOME", Path.home()/".local/state")) / "number-lab"
QCODEX = os.getenv("QCODEX_BIN", "qcodex")


async def helper(*args):
    proc = await asyncio.create_subprocess_exec(QCODEX, *args, stdout=-1, stderr=-1)
    out, error = await proc.communicate()
    if proc.returncode:
        raise RuntimeError(error.decode().strip())
    return json.loads(out)


class ReceiptPending(RuntimeError):
    """The exact turn has no confirmed usage yet."""


async def receipt(thread, turn):
    # Only poll the read-only receipt endpoint. Replaying a prompt spends CC.
    transient = tuple(f"Turn receipt unavailable (HTTP {code})."
                      for code in (404, 502, 503, 504))
    for attempt in range(12):
        try:
            row = await helper("turn-usage", "--thread", thread, "--turn", turn)
        except RuntimeError as exc:
            if not str(exc).endswith(transient):
                raise
            if attempt == 11:
                raise ReceiptPending(str(exc)) from exc
        else:
            if row["thread"] != thread or row["turn"] != turn or row["scope"] != "turn":
                raise RuntimeError("Mismatched turn identity")
            if row["pending"] == 0:
                return row
        if attempt < 11:
            await asyncio.sleep(.5)
    raise ReceiptPending("Waiting for settlement")


def metrics(row):
    restored = sum(row[k] for k in ("resident", "host_ram", "local_disk"))
    total = restored + row["evaluated"]
    return dict(input_tokens=total, reused=restored,
                reuse_pct=round(100 * restored / total, 2) if total else None)


@asynccontextmanager
async def session(folder, program="qcodex", socket=None):
    async with connect(QCODEX if program == "qcodex" else program, socket, str(folder)) as streams:
        client = Client(*streams, trace=False)
        await client.request("initialize", {"clientInfo": {"name": "number_lab", "version": "2.0"},
                                             "capabilities": {"experimentalApi": True}})
        await client.send({"method": "initialized"})
        yield client


async def read_thread(client, thread):
    return (await client.request("thread/read", dict(threadId=thread, includeTurns=True)))["thread"]


async def branch(client, folder, model, parent=None, through=None, side=False, program="qcodex",
                 *, terminal_cpu=False, preparation=None):
    command = ""
    if preparation is not None:
        proof, limit = preparation
        if (not terminal_cpu or not isinstance(proof, str) or not re.fullmatch("[0-9a-f]{64}", proof)
                or type(limit) is not int or not 1 <= limit <= 2400000):
            raise ValueError("Expected a bounded read-only preparation quote")
        command = f" prepare {proof} {limit}"
    if terminal_cpu and not (program == "qcodex" and parent and through and side
                             and model and model.endswith("-cpu")):
        raise ValueError("Select a saved GPU turn for a read-only terminal branch")
    params = dict(cwd=str(folder), sandbox="read-only", approvalPolicy="never",
                  config={"web_search":"disabled", "features.shell_tool":False,
                          "features.apps":False, "features.multi_agent":False})
    if model:
        params["model"] = model
    if parent:
        if not through:
            raise ValueError("Select a completed turn for the fork")
        params.update(threadId=parent, lastTurnId=through)
        if terminal_cpu:
            params["deferGoalContinuation"] = True
    reply = await client.request("thread/fork" if parent else "thread/start", params)
    expected = "ncodex_webos" if program == "qcodex" else "openai"
    if reply["modelProvider"] != expected or (model and reply["model"] != model):
        raise RuntimeError(f"Unexpected {reply['modelProvider']} / {reply['model']}")
    if reply["sandbox"]["type"] != "readOnly" or Path(reply["cwd"]).resolve() != Path(folder).resolve():
        raise RuntimeError("Unexpected branch permissions or directory")
    thread = reply["thread"]["id"]
    if parent:
        if thread == parent or reply["thread"].get("forkedFromId") != parent:
            raise RuntimeError("Invalid parent for fork")
        inherited = (await read_thread(client, thread))["turns"]
        if not inherited or inherited[-1]["id"] != through or inherited[-1]["status"] != "completed":
            raise RuntimeError("Fork ended at an unexpected turn")
    if side:
        items = json.loads(Path(__file__).with_name("side_items.json").read_text())
        if terminal_cpu:
            if reply.get("approvalPolicy") != "never":
                raise RuntimeError("Unexpected approval policy for the read-only branch")
            items[1]["content"][0]["text"] += (
                "\n\nThe saved tool definitions are historical context. Return text only. Do not use tools."
                "\n\nQCodex read-only branch v1 " + through + command
            )
        await client.request("thread/inject_items", dict(threadId=thread, items=items))
    return thread


async def run(client, thread, prompt, on_start=None):
    turn = (await client.request("turn/start", dict(threadId=thread, input=[
        {"type":"text","text":prompt} ])))["turn"]["id"]
    if on_start:
        on_start(turn)
    answer = None
    while True:
        msg = await client.event()
        method, data = msg.get("method"), msg.get("params") or {}
        if data.get("threadId") != thread:
            continue
        if method == "turn/completed" and data["turn"]["id"] == turn:
            status = data["turn"]["status"]
            if status != "completed" or answer is None:
                raise RuntimeError(f"{status} {data['turn'].get('error')}")
            return turn, answer
        if method == "item/completed" and data.get("turnId") == turn:
            item = data["item"]
            if item["type"] == "agentMessage":
                answer = item["text"]
