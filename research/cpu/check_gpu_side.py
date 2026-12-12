"""Lab only. GPU prepares a shared side prefix, CPU questions use rebuilt children."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def gpu(root, template, large, individual, tokens=131072):
    import split

    # The CPU reader may point at an alias for the same trunk.
    split.M = (split.M / "model/trunk40.gguf").resolve().parents[1]
    tokenizer = split.Tokenizer.from_gguf(split.M / "model/trunk40.gguf")
    items = json.loads(template.read_text())
    base = (
        "<|im_start|>system\nAnswer briefly.<|im_end|>\n<|im_start|>user\n"
        "The batch code is PEAR. The quality code is LIME. "
        + "Count one two three four five. " * 320
        + "Reply READY.<|im_end|>\n<|im_start|>assistant\n<think></think>READY"
    )
    setup = "".join(
        "<|im_end|>\n<|im_start|>" + x["role"] + "\n" + x["content"][0]["text"]
        for x in items
    )
    setup += "<|im_end|>\n<|im_start|>user\n"
    parent = tokenizer.encode(base, parse_special=True)
    if large:
        facts = tokenizer.encode(
            "The batch code is PEAR. The quality code is LIME. "
            "The desk code is MANGO. The room code is RAIN. Reply READY."
            "<|im_end|>\n<|im_start|>assistant\n<think></think>READY",
            parse_special=True,
        )
        padding = tokenizer.encode(
            "Count one two three four five. ", parse_special=True
        )
        parent = (
            parent[:32]
            + (padding * (tokens // len(padding) + 1))[: tokens - 32 - len(facts)]
            + facts
        )
        if len(parent) != tokens:
            raise ValueError("Unexpected tokenizer padding")
    prefix = parent + tokenizer.encode(setup, parse_special=True)
    questions = [
        "What is the batch code? Reply only with the uppercase word.",
        "Give just the quality code in uppercase.",
    ]
    expected_answers = ["PEAR", "LIME"]
    if large:
        questions += [
            "Give only the uppercase desk code.",
            "What is the room code? Uppercase only.",
        ]
        expected_answers += ["MANGO", "RAIN"]
    tails = [
        tokenizer.encode(
            q + "<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True
        )
        for q in questions
    ]
    with split.isolated(root) as call:
        path = split.save_step(call, root, parent + [prefix[len(parent)]])
        path.rename(root / "parent.slot")
        start = time.monotonic()
        call("RESTORE " + str(root / "parent.slot"), "RESTORED ")
        # Leave the last common token to each reader. The draft path requires
        # a lookahead token. No specific question belongs to the shared save.
        path = split.save_step(call, root, prefix)
        elapsed = time.monotonic() - start
        common = prefix[:-1]
        rows = []
        for tail, expected in zip(tails, expected_answers):
            call("RESTORE " + str(root / "parent.slot"), "RESTORED ")
            answer, stats = call("GEN 16 " + ",".join(map(str, prefix + tail)), "DONE ")
            text = tokenizer.decode(answer).removesuffix("<|im_end|>").strip()
            if int(stats[8]) != len(parent) or text != expected:
                raise ValueError("Bad GPU control " + text)
            rows.append(
                {"suffix": prefix[-1:] + tail, "tokens": answer, "answer": text}
            )
        if individual:
            for i, (tail, row) in enumerate(zip(tails, rows)):
                call("RESTORE " + str(path), "RESTORED ")
                destination = root / f"question-{i}"
                destination.mkdir()
                start = time.monotonic()
                full = split.save_step(call, destination, prefix + tail)
                row["seconds"] = time.monotonic() - start
                row["individual_sha"] = sha(full)
                row["individual_ready"] = len(prefix + tail) - 1
        result = {
            "parent": len(parent),
            "ready": len(common),
            "sha": sha(path),
            "rows": rows,
            "base_sha": sha(root / "parent.slot"),
            "gpu_seconds": elapsed,
        }
        (root / "cases.json").write_text(json.dumps(result))
        print(
            "Prepared",
            len(common) - len(parent),
            "in",
            round(elapsed, 3),
            "s",
            flush=True,
        )


def cpu(root, index, individual):
    from decode import Decoder
    from snapshot import Parent

    record = json.loads((root / "cases.json").read_text())
    if index is not None:
        if index < 0 or index >= len(record["rows"]):
            raise ValueError("Choose an existing question")
        record["rows"] = [record["rows"][index]]
    if individual:
        if index is None:
            raise ValueError("Choose one prepared question with --index")
        row = record["rows"][0]
        record.update(sha=row["individual_sha"], ready=row["individual_ready"])
        row["suffix"] = row["suffix"][-1:]
    rebuilt = root / (f"question-{index}.slot" if individual else "rebuilt.slot")
    if sha(rebuilt) != record["sha"] or sha(root / "parent.slot") != record["base_sha"]:
        raise ValueError("Reconstruction or base mismatch")
    start = time.monotonic()
    parent = Parent(rebuilt, profile="cuda")
    if parent.n != record["ready"]:
        raise ValueError("Wrong shared prefix length")
    print(
        "Verified",
        parent.n,
        "tokens. Load seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )
    for row in record["rows"]:
        start = time.monotonic()
        model = Decoder(parent)
        suffix = row["suffix"]
        for i, t in enumerate(suffix):
            token = model.step(t, predict=i + 1 == len(suffix))
        answer = [token]
        while answer[-1] not in (248046, 248044) and len(answer) < 16:
            answer.append(model.step(answer[-1]))
        if answer != row["tokens"]:
            raise ValueError(f"Token mismatch {answer} vs {row['tokens']}")
        print(
            json.dumps(
                {
                    "answer": row["answer"],
                    "restored": parent.n,
                    "new": len(suffix),
                    "same_tokens": True,
                    "seconds": round(time.monotonic() - start, 3),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["gpu", "cpu"])
    parser.add_argument("--template", type=Path, default=Path("side_items.json"))
    parser.add_argument(
        "--large",
        action="store_true",
        help="Build a 128K GPU parent and four questions",
    )
    parser.add_argument(
        "--individual", action="store_true", help="Save or use per-question GPU prefill"
    )
    parser.add_argument(
        "--index", type=int, help="CPU question index, defaults to all shared questions"
    )
    parser.add_argument(
        "--tokens",
        type=int,
        choices=[131072, 320000],
        default=131072,
        help="Synthetic parent length with --large",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "gpu":
        gpu(Path.cwd(), args.template, args.large, args.individual, args.tokens)
    else:
        cpu(Path.cwd(), args.index, args.individual)
