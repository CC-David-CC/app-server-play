"""Private loopback transport for one serial PCC session behind an authenticated tunnel."""

import contextlib
import hmac
import json
import select
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(30)
        return conn, addr


@contextlib.contextmanager
def serve(session, port, credential):
    import worker_meter

    busy = threading.Lock()
    key = b"Bearer " + credential.encode()
    if len(credential) < 32:
        raise ValueError("Missing private worker key")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def end_headers(self):
            if getattr(session, "slot", None):
                self.send_header("X-PCC-Slot", session.slot)
            super().end_headers()

        def reply(self, status, body):
            output = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(output)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(output)

        def error(self, status):
            return self.reply(
                status,
                dict(
                    error=dict(
                        type="checkpoint",
                        code=str(status),
                        message="Checkpoint request declined",
                    )
                ),
            )

        def stream_result(self, body, result):
            # Short text completions are finalized before publishing the SSE response.
            base = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()),
                        object="chat.completion.chunk", model=body["model"])
            usage = dict(prompt_tokens=result["inputs"], completion_tokens=result["outputs"],
                         total_tokens=result["inputs"] + result["outputs"])
            chunks = [
                dict(base, choices=[dict(index=0, delta=dict(role="assistant", content=result["answer"]),
                                          finish_reason=None)]),
                dict(base, choices=[dict(index=0, delta={}, finish_reason=result["reason"])]),
                dict(base, choices=[], usage=usage),
            ]
            data = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            output = (data + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(output)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(output)

        def do_POST(self):
            try:
                self.complete()
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def complete(self):
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), key):
                return self.error(401)
            if self.path == "/internal/pcc-pin" and getattr(session, "replicas", None):
                # File-only operations use pool locks, never the native reader.
                return session.replicas.handle(self, worker_meter, pins=True)
            if self.path == "/internal/pcc-transfer" and getattr(session, "replicas", None):
                if not busy.acquire(False):
                    # Other readers on this host can serve a delivered copy
                    # while the first slot is decoding. Only inspect metadata.
                    return session.replicas.handle(self, worker_meter, status_only=True)
                try:
                    return session.replicas.handle(self, worker_meter)
                finally:
                    busy.release()
            inspect = self.path == "/internal/pcc-ram"
            if not inspect and self.path not in ("/chat/completions", "/v1/chat/completions"):
                return self.error(404)
            sizes = self.headers.get_all("Content-Length", [])
            if (
                len(sizes) != 1
                or not sizes[0].isascii()
                or not sizes[0].isdigit()
                or len(sizes[0]) > 9
                or self.headers.get("Transfer-Encoding")
                or self.headers.get_content_type() != "application/json"
            ):
                return self.error(400)
            size = int(sizes[0])
            if not 1 <= size <= (512 if inspect else 16 << 20):
                return self.error(413)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.error(400)
            if not busy.acquire(False):
                return self.error(429)
            try:
                poll = select.poll()
                poll.register(
                    self.connection, select.POLLRDHUP | select.POLLHUP | select.POLLERR
                )

                def cancelled(_):
                    return bool(poll.poll(0))

                if cancelled(0):
                    return
                try:
                    body = json.loads(data)
                    if not isinstance(body, dict):
                        raise ValueError("Invalid body")
                    if inspect:
                        if (body.keys() != {"scope", "version"}
                                or not all(isinstance(s, str) for s in body.values())):
                            return self.error(400)
                        return self.reply(200, session.inventory(body["scope"], body["version"]))
                    result = session.invoke(body, cancelled)
                except worker_meter.InsufficientCredit:
                    return self.error(402)
                except FileExistsError:
                    return self.error(412)
                except LookupError:
                    return self.error(409)
                except (ValueError, TypeError, worker_meter.DuplicateExecution):
                    return self.error(422)
                except Exception:
                    return self.error(503)
                if cancelled(0) or result["reason"] == "cancelled":
                    return
                if body.get("stream"):
                    return self.stream_result(body, result)
                self.reply(
                    200,
                    dict(
                        id="chatcmpl-" + uuid.uuid4().hex,
                        created=int(time.time()),
                        model=body["model"],
                        object="chat.completion",
                        choices=[
                            dict(
                                index=0,
                                message=dict(
                                    role="assistant", content=result["answer"]
                                ),
                                finish_reason=result["reason"],
                            )
                        ],
                        usage=dict(
                            prompt_tokens=result["inputs"],
                            completion_tokens=result["outputs"],
                            total_tokens=result["inputs"] + result["outputs"],
                        ),
                    ),
                )
            finally:
                busy.release()

    with Server(("127.0.0.1", port), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}
        )
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()
