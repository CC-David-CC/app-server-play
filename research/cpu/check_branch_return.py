"""Exercise compact GPU returns from two isolated forks of a prepared CPU prefix."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import extension
from decode import MAX_TAIL
from managed import BRANCH_CAPACITY
from pcc_service import Service, terminal_branch
from reverse import BranchDecoder, Draft, publish
from snapshot import M, Parent


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def seconds(start):
    return round(time.monotonic() - start, 3)


def check_bounds():
    if MAX_TAIL != BRANCH_CAPACITY or MAX_TAIL != 1280:
        raise RuntimeError("Reader and export length limits disagree")
    for count in (1, 1024, 1025, 1279, 1280):
        if extension.layout(838, 838 + count)[0] != ("<i4", 838 + count):
            raise RuntimeError("Wrong exported token count")
    for start, end in ((838, 838), (838, 2119), (3, 4), (321024, 321025)):
        try:
            extension.layout(start, end)
        except ValueError:
            continue
        raise RuntimeError("Unsupported branch accepted")


def exercise(parent_path, root):
    digest = sha(parent_path)
    parent = Parent(parent_path)
    svc = Service()
    draft = Draft()
    base = {"length": parent.n, "sha256": digest}
    plan = {"tokens": parent.n, "version": "synthetic", "side": 2}
    req = json.loads(Path(os.environ["PCC_SIDE_TEMPLATE"]).read_text())
    req["max_tokens"] = 16
    messages = req["messages"]
    messages[0]["content"] = (
        "Number lab. Our test word is MANGO. "
        + "Count one two three four five. " * 114
        + "Reply only MANGO."
    )
    messages[1]["content"] = "MANGO"
    # Match the length of the current terminal fork with synthetic padding.
    messages[-2]["content"] += " ok" * 214
    ready = BranchDecoder(parent, draft)
    questions = [
        "What is the test word from the very first question? Please reply with the single word in uppercase and nothing else.",
        "Instead of the test word, repeat only the following single word in uppercase, without any other text or punctuation. LEMON",
    ]
    previous = None
    for i, question in enumerate(questions):
        messages[-1]["content"] = question
        ids, boundary, branch = terminal_branch(req, plan, svc.render)
        count = boundary - parent.n
        if (
            count != 1004
            or not branch.matches(ready.ids[: parent.n])
            or len(ids) <= 1024
        ):
            raise ValueError("Unexpected synthetic prefix or question")
        if i == 0:
            start = time.monotonic()
            for j, token in enumerate(ids[:count]):
                ready.step(token, predict=False)
                if (j + 1) % 200 == 0:
                    print("prepared", j + 1, seconds(start), flush=True)
            print("instructions", count, seconds(start), flush=True)
        if (
            ready.ids != svc.render(req)[:boundary]
            or ready.n != boundary
            or len(ready.rows) != count - 1
            or ids[count] == previous
        ):
            raise ValueError("Missing fork boundary or repeated first token")
        previous = ids[count]
        start = time.monotonic()
        state = ready.fork()
        for j in range(count, len(ids)):
            token = state.step(ids[j], predict=j == len(ids) - 1)
        answer = []
        while token not in (248044, 248046) and len(answer) < req["max_tokens"]:
            answer.append(token)
            token = state.step(token)
        rows = state.completed_rows(token)
        decode_s = seconds(start)
        if not answer or state.ids != svc.render(req) + answer:
            raise ValueError("Incorrect CPU frontier")
        text = svc.tokenizer.decode(answer)
        print("CPU", i, repr(text), "tokens", state.n, "seconds", decode_s, flush=True)
        prefix = root / f"child-{i}"
        full, delta, rebuilt = (
            prefix.with_suffix(ext) for ext in (".full", ".delta", ".slot")
        )
        start = time.monotonic()
        extension.save(delta, base, state, rows)
        save_s = seconds(start)
        start = time.monotonic()
        extension.restore(
            parent_path, delta, rebuilt, {"base": base, "length": state.n}, state.ids
        )
        restore_s = seconds(start)
        publish(state, rows, full)
        if (
            sha(full) != sha(rebuilt)
            or sha(parent_path) != digest
            or len(ready.rows) != count - 1
        ):
            raise ValueError("Rebuilt state or shared prefix changed")
        full.unlink()
        result = {
            "index": i,
            "original": parent.n,
            "prepared": count,
            "new": len(ids) - count,
            "decoded": len(answer),
            "answer": text,
            "stop": token,
            "saved": state.n,
            "delta_bytes": delta.stat().st_size,
            "slot_bytes": rebuilt.stat().st_size,
            "decode_s": decode_s,
            "save_s": save_s,
            "restore_s": restore_s,
            "identical": True,
        }
        print(json.dumps(result), flush=True)
        with prefix.with_suffix(".json").open("x") as output:
            json.dump({"result": result, "ids": state.ids, "sha": sha(rebuilt)}, output)
        rebuilt.unlink()


def verify_gpu(parent_path, root):
    # A separate invocation reopens the compact children without the CPU process.
    # Keep the isolated engine entirely outside the service's managed directory.
    for key in ("PCC_CHECKPOINT_DIRECTORY", "PCC_CHECKPOINT_BUDGET_BYTES"):
        os.environ.pop(key, None)
    from split import Tokenizer, isolated

    tokenizer = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    more = tokenizer.encode(
        "<|im_end|>\n<|im_start|>user\nRepeat the last assistant reply exactly. No other text."
        "<|im_end|>\n<|im_start|>assistant\n<think></think>",
        parse_special=True,
    )
    digest = sha(parent_path)
    passed = True
    with isolated(root) as call:
        for i, expected in enumerate(("MANGO", "LEMON")):
            prefix = root / f"child-{i}"
            data = json.loads(prefix.with_suffix(".json").read_text())
            result, ids = data["result"], data["ids"]
            original, saved = result["original"], result["saved"]
            if (
                saved != len(ids)
                or not 1024 < saved - original <= 1280
                or result["stop"] != 248046
            ):
                raise ValueError("Unexpected branch state")
            restored = prefix.with_suffix(".reopened")
            record = {"base": {"length": original, "sha256": digest}, "length": saved}
            start = time.monotonic()
            try:
                extension.restore(
                    parent_path, prefix.with_suffix(".delta"), restored, record, ids
                )
                if sha(restored) != data["sha"]:
                    raise ValueError("Reopened file changed")
                _, receipt = call("RESTORE " + str(restored), "RESTORED ")
            finally:
                restored.unlink(missing_ok=True)
            restore_s = seconds(start)
            command = "GEN 32 " + ",".join(map(str, ids + more))
            answer, usage = call(command, "DONE ")
            elapsed = seconds(start)
            call("RESTORE " + str(parent_path), "RESTORED ")
            control, baseline = call(command, "DONE ")
            if (
                int(receipt[1]) != saved
                or int(usage[8]) != saved
                or int(usage[14]) != len(more)
                or int(baseline[8]) != original
                or int(baseline[14]) != len(ids + more) - original
            ):
                raise RuntimeError("Unexpected GPU reuse")
            text = tokenizer.decode(answer).removesuffix("<|im_end|>")
            match = answer == control
            passed &= match and result["answer"] == text == expected
            print(
                json.dumps(
                    {
                        "index": i,
                        "gpu_reused": saved,
                        "new": len(more),
                        "control_new": int(baseline[14]),
                        "gpu": text,
                        "control": tokenizer.decode(control).removesuffix("<|im_end|>"),
                        "same_tokens": match,
                        "restore_s": restore_s,
                        "total_s": elapsed,
                    }
                ),
                flush=True,
            )
    if not passed:
        raise ValueError("Check the unmodified CPU, GPU and control answers")


if __name__ == "__main__":
    os.umask(0o077)
    check_bounds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="reopen the saved siblings in an isolated GPU",
    )
    run = verify_gpu if parser.parse_args().gpu else exercise
    run(Path(os.environ["SLOT"]).resolve(), Path.cwd())
