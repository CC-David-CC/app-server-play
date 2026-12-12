"""Carry the same JSON messages over a child process or a Unix socket."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager

LIMIT = 16 * 1024 * 1024


@asynccontextmanager
async def connect(program, socket, folder):
    if socket:
        try:
            from websockets.asyncio.client import unix_connect
        except ImportError:
            raise SystemExit("Socket mode needs websockets. See README.md for setup.")
        async with unix_connect(path=socket, max_size=LIMIT) as ws:
            yield ws.send, ws.recv
        return

    # Leave stderr alone. Both launchers can print diagnostics there.
    child = await asyncio.create_subprocess_exec(
        *(program if isinstance(program, list) else [program]), "app-server", cwd=folder, limit=LIMIT,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )

    async def send(line):
        child.stdin.write((line + "\n").encode())
        await child.stdin.drain()

    async def receive():
        line = await child.stdout.readline()
        if not line:
            raise RuntimeError(f"{program} closed stdout. Check the launcher messages.")
        return line.decode()

    try:
        yield send, receive
    finally:
        child.stdin.close()
        try:
            await asyncio.wait_for(child.wait(), 3)
        except TimeoutError:
            child.terminate()
            await child.wait()


class Client:
    """One outstanding request at a time. Events can arrive before its reply."""

    def __init__(self, send, receive, trace):
        self.send_line = send
        self.receive_line = receive
        self.trace = trace
        self.next_id = 1
        self.pending = []

    async def send(self, message):
        line = json.dumps(message)
        if self.trace:
            print("→", line, file=sys.stderr)
        await self.send_line(line)

    async def read(self):
        while True:
            message = json.loads(await self.receive_line())
            if self.trace:
                # Show the shape of the exchange without dumping unrelated metadata.
                print("←", message.get("method", "reply"), message.get("id", ""), file=sys.stderr)
            if "method" not in message or "id" not in message:
                return message
            # A server request needs a reply. This lesson never grants approvals.
            await self.send({"id": message["id"], "error": {
                "code": -32601, "message": "Unsupported request in this lesson"
            }})

    async def request(self, method, params):
        request_id = self.next_id
        self.next_id += 1
        await self.send({"id": request_id, "method": method, "params": params})
        while True:
            message = await self.read()
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(message["error"]["message"])
                return message["result"]
            if "method" in message:
                self.pending.append(message)

    async def event(self):
        if self.pending:
            return self.pending.pop(0)
        return await self.read()
