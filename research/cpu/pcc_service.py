"""Loopback PCC CPU worker for signed text continuations of local GPU checkpoints."""

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import threading
import uuid

if __package__:
    from .managed import ManagedParent
else:
    from managed import ManagedParent

KEY = re.compile(r"pcc-read-v1\.([0-9a-f]{64})\.(named|automatic)\.([0-9a-f]{64})")
STOP = (248044, 248046)


def verify(request, tier, maximum):
    key = request.pop("prompt_cache_key", "")
    match = KEY.fullmatch(key)
    digest = hashlib.sha256(json.dumps(
        request, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    if (not match or not hmac.compare_digest(digest, match[3])
            or request.get("model") != tier or request.get("max_tokens") != maximum
            or type(maximum) is not int or not 1 <= maximum <= 128):
        raise ValueError("Invalid CPU authorization")
    return match[1], match[2]


def run(cache, meter, scope, kind, ids, cancelled):
    """Only an exact prefix can start billable work. There is no cold fallback."""
    maximum = meter.max_output
    if any(type(v) is not int or not 0 <= v < 248320 for v in ids):
        raise ValueError("Invalid token sequence")
    if cancelled(0):
        return [], "cancelled"
    job = uuid.uuid4().hex
    output = []
    finish = "failed"
    meter.authorize(len(ids), maximum)
    try:
        try:
            state, source = cache.restore(scope, kind, ids, maximum)
        except (FileNotFoundError, ValueError) as exc:
            raise LookupError("GPU checkpoint unavailable") from exc
        if cancelled(0):
            finish = "cancelled"
            return output, finish
        meter.resume(source, state.n)
        meter.begin_native(job)
        for pos in range(state.n, len(ids)):
            if cancelled(0):
                finish = "cancelled"
                return output, finish
            token = state.step(ids[pos], predict=pos + 1 == len(ids))
            meter.progress(pos + 1)
        while len(output) < maximum:
            if cancelled(len(output)):
                finish = "cancelled"
                return output, finish
            output.append(token)
            meter.accepted_token(len(ids))
            if token in STOP:
                finish = "stop"
                return output[:-1], finish
            if len(output) < maximum:
                token = state.step(token)
        finish = "length"
        return output, finish
    finally:
        meter.close(job, finish, finish == "cancelled")


class Service:
    def __init__(self):
        from decode import Decoder
        from snapshot import M, Parent
        from tools.strata_tokenizer import Tokenizer
        from serve.frontend import ChatTemplate

        self.slot = os.environ["PCC_METER_SLOT"]
        self.tokenizer = Tokenizer.from_gguf(M / "model/trunk40.gguf")
        self.template = ChatTemplate(Path(os.environ["PCC_CHAT_TEMPLATE"]))
        self.cache = ManagedParent(
            os.environ["PCC_CHECKPOINT_DIRECTORY"], os.environ["PCC_GPU_CATALOG"],
            Parent, Decoder, int(os.getenv("PCC_CHECKPOINT_MAX_IDLE_SECONDS", "0"))
        )

    def invoke(self, body, cancelled):
        import worker_meter
        from serve.frontend import openai_to_messages

        req = dict(body)
        if not str(req.get("prompt_cache_key", "")).startswith(worker_meter.PAID_PREFIX):
            raise ValueError("Paid order required")
        meter = worker_meter.attach(req)
        if not isinstance(meter, worker_meter.PaidMeter):
            raise ValueError("Paid meter required")
        scope, kind = verify(req, meter.tier, meter.max_output)
        messages, tools, opts = openai_to_messages(req)
        ids = self.tokenizer.encode(self.template.render(messages, tools, **opts), parse_special=True)
        output, finish = run(self.cache, meter, scope, kind, ids, cancelled)
        print("PCC CPU", finish, meter.counts(), flush=True)
        return dict(answer=self.tokenizer.decode(output), reason=finish,
                    inputs=len(ids), outputs=meter.accepted)


def main():
    import worker_meter
    from http_worker import serve

    folder, _ = worker_meter.configuration()
    worker_meter.recover_pending()
    service = Service()
    slot = os.environ["PCC_METER_SLOT"]
    credential = worker_meter.sign((folder / "key").read_bytes(), "cpu-http-v1", slot)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with serve(service, int(os.environ["PCC_CPU_PORT"]), credential):
        print("PCC CPU ready", slot, flush=True)
        stop.wait()


if __name__ == "__main__":
    main()
