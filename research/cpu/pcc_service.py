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
    from .managed import BRANCH_CAPACITY, ManagedParent, ReadOnlyBranch
else:
    from managed import BRANCH_CAPACITY, ManagedParent, ReadOnlyBranch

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


def side_boundary(request, ids, render, *, question=None):
    """Find where the first side question begins, without dropping any instructions."""
    messages = request["messages"]
    start = next((i + 2 for i, (before, after) in enumerate(zip(messages, messages[1:])) if
        before.get("role") in ("system", "developer")
        and (before.get("content") or "").startswith("<side_conversation>")
        and after.get("role") == "user"
        and (after.get("content") or "").startswith("Side conversation boundary.\n")
    ), None)
    if start is None:
        return None
    if question is None:
        question = next((i for i in range(start, len(messages))
                         if messages[i].get("role") == "user"), None)
    if question is None or not isinstance(messages[question].get("content"), str):
        return None

    def probe(text):
        return render(dict(request, messages=[
            *messages[:question], dict(messages[question], content=text)
        ]))

    # Probe only the template, never the model. Require the actual token sequence
    # to agree too, including any merges across the start of the user content.
    for i, (actual, a, b) in enumerate(zip(ids, probe("Alpha"), probe("Zulu"))):
        if a != b:
            return i
        if actual != a:
            return None
    return None


def terminal_branch(request, plan, render):
    """Keep the saved system header. Match everything after it, including the answer."""
    messages = request["messages"]
    n, i = plan["tokens"], plan["side"]
    if (type(n) is not int or not 4 <= n <= 321024 or not plan["version"]
            or type(i) is not int or not 0 < i < len(messages) - 2
            or messages[i-1].get("role") != "assistant"
            or messages[-1].get("role") != "user" or request.get("tools")
            or request.get("chat_template_kwargs", {}).get("enable_thinking")
            or not (messages[i].get("content") or "").startswith("<side_conversation>")
            or not (messages[i+1].get("content") or "").startswith("Side conversation boundary.\n")):
        raise LookupError("Expected a terminal side fork")
    # Render the inherited conversation separately to locate the assistant's
    # end marker. A GPU checkpoint stops immediately before that marker.
    prefix = render(dict(request, messages=messages[:i]))
    ids = render(request)
    try:
        header = prefix.index(248046)
        cut = len(prefix) - 1 - prefix[::-1].index(248046)
    except ValueError as exc:
        raise LookupError("Missing terminal boundaries") from exc
    # The first answer, if present, was generated in the CPU parent. Keep
    # the question and answer out of the shared prefix on a follow-up fork.
    answer = next((j for j in range(i + 2, len(messages))
                   if messages[j].get("role") == "assistant"), len(messages))
    question = next((j for j in range(answer - 1, i + 1, -1)
                     if messages[j].get("role") == "user"), None)
    if question is None:
        raise LookupError("Missing first CPU question")
    boundary = side_boundary(request, ids, render, question=question)
    if (not boundary or not header < cut < boundary < len(ids) or ids[:cut+1] != prefix[:cut+1]
            or not 1 <= len(ids) - cut <= BRANCH_CAPACITY - request["max_tokens"]
            or n + len(ids) - cut + request["max_tokens"] > 321024):
        raise LookupError("Invalid terminal fork boundaries")
    return ids[cut:], n + boundary - cut, ReadOnlyBranch(n, plan["version"], ids[header:cut], plan.get("prepared"))


def instruction_tokens(profile, render):
    """Isolate the exact side instructions following a completed assistant answer."""
    ids = render(profile)
    end = side_boundary(profile, ids, render)
    if end is None:
        raise ValueError("Missing side boundary")
    # The fixed calibration chat contains one system, user and assistant message.
    # A GPU save stops just before the assistant's end marker.
    markers = [i for i, token in enumerate(ids[:end]) if token == 248046]
    if len(markers) < 3:
        raise ValueError("Invalid calibration chat")
    suffix = ids[markers[2]:end]
    if len(suffix) != 790:
        raise ValueError("Unrecognized terminal instruction profile")
    return suffix


def prepare_side(cache, meter, scope, plan, suffix, cancelled, *, branch=None):
    """Process the verified instructions only. Never run an output head or a tool."""
    n = plan["tokens"]
    if (type(n) is not int or meter.max_output != 1
            or (not branch and len(suffix) != 790)
            or (branch and not 0 < len(suffix) <= BRANCH_CAPACITY - 129)
            or not 4 <= n <= 321024 - len(suffix) - 1
            or any(type(v) is not int or not 0 <= v < 248320 for v in suffix)):
        raise ValueError("Invalid preparation order")
    job = uuid.uuid4().hex
    finish = "failed"
    meter.authorize(n + len(suffix), 1)
    try:
        if cancelled(0):
            finish = "cancelled"
            return finish
        try:
            state, source = cache.for_preparation(scope, (n, plan["version"]), suffix, branch)
        except FileExistsError:
            if not branch:
                raise
            # The streaming app server needs a completed turn for a verified
            # no-op. Close the unused reservation with all counters zero.
            finish = "stop"
            return "duplicate"
        except (FileNotFoundError, ValueError) as exc:
            raise LookupError("Missing preparation parent") from exc
        meter.resume(source, n)
        meter.begin_native(job)
        for token in suffix:
            if cancelled(0):
                finish = "cancelled"
                return finish
            state.step(token, predict=False)
            meter.progress(state.n)
        if cancelled(0):
            finish = "cancelled"
            return finish
        cache.remember_side(state, readonly=branch is not None)
        finish = "stop"
        return finish
    finally:
        meter.close(job, finish, finish == "cancelled")


def run(cache, meter, scope, kind, ids, cancelled, boundary=None, branch=None):
    """Only an exact prefix can start billable work. There is no cold fallback."""
    maximum = meter.max_output
    if any(type(v) is not int or not 0 <= v < 248320 for v in ids):
        raise ValueError("Invalid token sequence")
    if cancelled(0):
        return [], "cancelled"
    job = uuid.uuid4().hex
    output = []
    finish = "failed"
    offset = branch.tokens if branch else 0
    total = offset + len(ids)
    meter.authorize(total, maximum)
    prepared = None
    try:
        try:
            state, source = cache.restore(scope, kind, ids, maximum, boundary, branch)
        except (FileNotFoundError, ValueError) as exc:
            raise LookupError("GPU checkpoint unavailable") from exc
        if cancelled(0):
            finish = "cancelled"
            return output, finish
        if branch and branch.prepared:
            if state.n != boundary or not offset < boundary < total:
                raise LookupError("Expected an exact GPU instruction prefix")
            meter.side_proof = dict(
                mode="question", base=offset, shared=boundary-offset,
                question=total-boundary, prefix=branch.prepared["prefix"],
                move=branch.prepared["move"],
            )
        meter.resume(source, state.n)
        meter.begin_native(job)
        for pos in range(state.n, total):
            if cancelled(0):
                finish = "cancelled"
                return output, finish
            token = state.step(ids[pos-offset], predict=pos + 1 == total)
            meter.progress(pos + 1)
            if pos + 1 == boundary and boundary < total:
                prepared = state.fork()
        while len(output) < maximum:
            if cancelled(len(output)):
                finish = "cancelled"
                return output, finish
            output.append(token)
            meter.accepted_token(total)
            if token in STOP:
                finish = "stop"
                return output[:-1], finish
            if len(output) < maximum:
                token = state.step(token)
        finish = "length"
        return output, finish
    finally:
        meter.close(job, finish, finish == "cancelled")
        if finish in ("stop", "length") and prepared is not None:
            cache.remember_side(prepared, readonly=branch is not None)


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
        self.suffix = None
        if profile := os.environ.get("PCC_SIDE_TEMPLATE"):
            self.suffix = instruction_tokens(json.loads(Path(profile).read_text()), self.render)

    def render(self, payload):
        from serve.frontend import openai_to_messages

        messages, tools, opts = openai_to_messages(payload)
        return self.tokenizer.encode(self.template.render(messages, tools, **opts), parse_special=True)

    def inventory(self, scope, version):
        return self.cache.inventory(scope, version, self.suffix)

    def invoke(self, body, cancelled):
        import worker_meter

        req = dict(body)
        if not str(req.get("prompt_cache_key", "")).startswith(worker_meter.PAID_PREFIX):
            raise ValueError("Paid order required")
        meter = worker_meter.attach(req)
        if not isinstance(meter, worker_meter.PaidMeter):
            raise ValueError("Paid meter required")
        scope, kind = verify(req, meter.tier, meter.max_output)
        if "pcc_prefill" in req:
            if kind != "automatic" or not self.suffix or req.get("stream"):
                raise ValueError("Unsupported preparation")
            plan = req["pcc_prefill"]
            finish = prepare_side(self.cache, meter, scope, plan, self.suffix, cancelled)
            return dict(answer="", reason=finish, inputs=plan["tokens"] + len(self.suffix), outputs=0)
        branch = None
        if "pcc_branch" in req:
            if kind != "automatic":
                raise LookupError("An automatic save is required")
            plan = req.pop("pcc_branch")
            if "prepare" in plan:
                plan = plan["prepare"]
                if (meter.max_output != 1
                        or req["messages"][-1].get("content") != "Prepare the saved CPU branch."
                        or any(m["role"] == "assistant" for m in req["messages"][plan["side"]:])):
                    raise ValueError("Expected a new branch preparation")
                ids, boundary, branch = terminal_branch(req, plan, self.render)
                suffix = ids[:boundary - branch.tokens]
                finish = prepare_side(self.cache, meter, scope, plan, suffix, cancelled, branch=branch)
                if finish == "duplicate":
                    return dict(answer="PCC branch already prepared.", reason="stop", inputs=0, outputs=0)
                return dict(answer="PCC branch prepared.", reason=finish, inputs=boundary, outputs=0)
            ids, boundary, branch = terminal_branch(req, plan, self.render)
        else:
            ids = self.render(req)
            boundary = side_boundary(req, ids, self.render)
        output, finish = run(self.cache, meter, scope, kind, ids, cancelled, boundary, branch)
        print("PCC CPU", finish, meter.counts(), flush=True)
        return dict(answer=self.tokenizer.decode(output), reason=finish,
                    inputs=len(ids) + (branch.tokens if branch else 0), outputs=meter.accepted)


def main():
    import worker_meter
    from http_worker import serve

    folder, _ = worker_meter.configuration()
    worker_meter.recover_pending()
    service = Service()
    slot = os.environ["PCC_METER_SLOT"]
    key = (folder / "key").read_bytes()
    credential = worker_meter.sign(key, "cpu-http-v1", slot)
    if os.environ.get("PCC_TRANSFER_BUDGET_BYTES"):
        from replica import Replicas
        service.replicas = Replicas(
            service.cache, key, os.getenv("PCC_TEST_PROFILE", "cuda"),
            int(os.environ["PCC_TRANSFER_BUDGET_BYTES"]),
            int(os.environ["PCC_TRANSFER_MIN_FREE_BYTES"]),
        )
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with serve(service, int(os.environ["PCC_CPU_PORT"]), credential):
        print("PCC CPU ready", slot, flush=True)
        import sqlite3
        while not stop.wait(60):
            if hasattr(service, "replicas"):
                try:
                    service.replicas.collect()
                except (OSError, ValueError, sqlite3.Error):
                    print("Checkpoint cleanup deferred", flush=True)


if __name__ == "__main__":
    main()
