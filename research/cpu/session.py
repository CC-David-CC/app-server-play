"""One isolated PCC worker per processor. Each request has a signed WebOS order."""

import contextlib
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sys
import uuid
import worker_meter
from local_cache import LocalCache
from checkpoints import Resident
from metered import continue_cpu, restore_source
from split import M, Tokenizer, isolated
from serve.frontend import ChatTemplate, openai_to_messages

SCOPE = re.compile(
    r"pcc-session-v1\.(record|prepare|continue)\.([a-f0-9]{64})\.([a-f0-9]{64})"
)


def dispatch(body):
    req = dict(body)
    req.pop("metadata", None)
    req.setdefault("stream", False)
    meter = worker_meter.attach(req)
    if not isinstance(meter, worker_meter.PaidMeter):
        raise ValueError("Signed request required")
    parts = req.pop("prompt_cache_key", "").split(".")
    match = SCOPE.fullmatch(".".join(parts[:4]))
    digest = hashlib.sha256(
        json.dumps(req, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if not match or not hmac.compare_digest(match[3], digest):
        raise ValueError("Input changed")
    if (
        req["model"] != os.environ["PCC_METER_TIER"]
        or req["max_tokens"] != meter.max_output
    ):
        raise ValueError("Wrong target or budget")
    if (
        not 1 <= meter.max_output <= 1024
        or req["temperature"] != 0
        or req.get("stream")
        or req.get("stop") is not None
    ):
        raise ValueError("Unsupported profile")
    if len(parts) != (7 if match[1] == "prepare" else 4):
        raise ValueError("Missing signed preparation limits")
    return req, meter, match[1], match[2], tuple(map(int, parts[4:]))


class Session:
    def __init__(self, folder, call=None):
        self.folder = folder
        self.call = call
        self.fresh = True
        self.resident = (
            Resident() if call is None and os.getenv("PCC_TEST_PARENT") == "1" else None
        )
        self.token = Tokenizer.from_gguf(M / "model/trunk40.gguf")
        self.template = ChatTemplate(M / "model/pack/tokenizer/chat_template.jinja")

    def render(self, req):
        messages, tools, opts = openai_to_messages(req)
        return self.token.encode(
            self.template.render(messages, tools, **opts), parse_special=True
        )

    def plan(self, req, action):
        if action != "prepare":
            return self.render(req)
        if req["max_tokens"] != 1 or req["messages"][-1]["role"] != "user":
            raise ValueError("Invalid preparation")

        def sample(word):
            return self.render(
                dict(
                    req,
                    messages=req["messages"][:-1] + [dict(role="user", content=word)],
                )
            )

        a, b = sample("Alpha"), sample("Zulu")
        # GEN prefill saves n-1. This position is never part of the saved prefix.
        n = next(i for i, (left, right) in enumerate(zip(a, b)) if left != right)
        return a[: n + 1]

    def gpu(self, ids, meter, namespace, action, budget, cancelled):
        cache = LocalCache(self.folder, namespace, "cuda")
        if action == "record" and not self.fresh:
            raise ValueError("A new cold parent requires a fresh isolated engine")
        native = uuid.uuid4().hex
        finish = "failed"
        meter.authorize(len(ids), meter.max_output)
        try:
            if cancelled(0):
                finish = "cancelled"
                return [], finish
            restored = 0
            if action != "record":
                minimum = max(4, len(ids) - (1024 if action == "prepare" else 64))
                if action == "prepare":
                    from prepare_cost import minimum_restore

                    minimum = max(minimum, minimum_restore(len(ids), *budget))
                    if minimum >= len(ids):
                        raise LookupError("Preparation exceeds approved limit")
                entry = cache.restore_gpu(self.call, ids, minimum)
                restored = entry["length"]
            meter.resume(restore_source(self.folder) if restored else "cold", restored)
            if cancelled(0):
                finish = "cancelled"
                return [], finish
            meter.begin_native(native)
            self.fresh = False
            command = (
                "GEN 0 prefill=1 "
                if action == "prepare"
                else f"GEN {meter.max_output} "
            )
            out, stats = self.call(
                command + ",".join(map(str, ids)), "DONE ", cancelled=cancelled
            )
            read = int(stats[14])
            interrupted = stats[5] == "cancel" and cancelled(len(out))
            if (
                (int(stats[8]), int(stats[2]), int(stats[1]))
                != (restored, len(ids), len(out))
                or not 0 <= read <= len(ids) - restored
                or (read != len(ids) - restored and (out or not interrupted))
                or (not interrupted and stats[5] not in ("stop", "length"))
            ):
                raise ValueError("Native counters or status changed")
            meter.progress(restored + read)
            for _ in out:
                meter.accepted_token(len(ids))
            if interrupted or cancelled(len(out)):
                finish = "cancelled"
                return [], finish
            if action == "prepare":
                if out:
                    raise ValueError("Unexpected preparation output")
                cache.save_gpu(self.call, ids[:-1], prepared=True)
            elif not out or out[-1] not in (248046, 248044):
                finish = "length"
                return out, finish
            else:
                cache.save_gpu(self.call, ids + out[:-1])
            finish = "stop"
            return out, finish
        finally:
            meter.close(native, finish, finish == "cancelled")

    def invoke(self, body, cancelled=lambda n: False):
        req, meter, action, namespace, budget = dispatch(body)
        ids = self.plan(req, action)
        if not 4 < len(ids) <= 321024 - meter.max_output:
            raise ValueError("Context outside qualified range")
        if self.call:
            out, reason = self.gpu(ids, meter, namespace, action, budget, cancelled)
        else:
            if action != "continue":
                raise ValueError("Prepared CPU continuations only")
            minimum = max(4, len(ids) - 64, (95 * len(ids) + 99) // 100)
            out, reason = continue_cpu(
                meter,
                namespace,
                meter.max_output,
                ids,
                self.folder,
                "cuda",
                minimum,
                cancelled,
                resident=self.resident,
            )
        answer = self.token.decode(out[:-1] if reason == "stop" and out else out)
        return dict(
            status=200, answer=answer, reason=reason, inputs=len(ids), outputs=len(out)
        )


def emit(record):
    print(json.dumps(record), file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    setup = json.loads(input())
    if not re.fullmatch("api-[a-z0-9_]{8}", setup["run"]):
        raise ValueError("Invalid lab session")
    folder = Path(os.environ["H"]) / setup["run"]
    if (
        folder.is_symlink()
        or folder.stat().st_uid != os.getuid()
        or folder.stat().st_mode & 0o077
    ):
        raise PermissionError("Invalid session directory")
    work = folder / setup["slot"]
    work.mkdir(parents=True, mode=0o700, exist_ok=True)
    for field, name in [("dispatch", "dispatch-key"), ("key", "key")]:
        path = work / name
        secret = bytes.fromhex(setup[field])
        if path.exists() and path.read_bytes() != secret:
            raise ValueError("Meter key changed")
        if not path.exists():
            with path.open("xb") as out:
                out.write(secret)
    os.environ.update(
        PCC_METER_DIRECTORY=str(work),
        PCC_METER_TIER=setup["tier"],
        PCC_METER_SLOT=setup["slot"],
        PCC_METER_CONTROL_URL=f"http://127.0.0.1:{setup['port']}/internal/inference-meter",
    )
    with contextlib.redirect_stdout(sys.stderr), contextlib.ExitStack() as stack:
        worker_meter.recover_pending()
        call = (
            stack.enter_context(isolated(work))
            if setup["tier"].endswith("-gpu")
            else None
        )
        service = Session(folder / "cache", call)
        if "http_port" in setup:
            from http_worker import serve

            stack.enter_context(serve(service, setup["http_port"], setup["credential"]))
        emit(dict(ready=True))
        for line in sys.stdin:
            try:
                emit(service.invoke(json.loads(line)))
            except LookupError:
                emit(dict(status=409))
            except worker_meter.InsufficientCredit:
                emit(dict(status=402))
            except Exception as exc:
                print(
                    "Session fault", type(exc).__name__, str(exc)[:100], file=sys.stderr
                )
                emit(dict(status=422))
