"""Exercise independent siblings, GPU re-entry and a GPU-only control on llm-60."""

import json
import os
from pathlib import Path
import tempfile
import time
from decode import Decoder
from reverse import Draft, publish
from snapshot import M, array, load, lib
from split import Tokenizer, isolated, save_step


QUESTIONS = [
    ("copy", "Reply with just the word ORBIT.", "ORBIT"),
    (
        "csv",
        "Format this list as CSV with no spaces and no other text. [3,8,3,1]",
        "3,8,3,1",
    ),
    (
        "json",
        "Return only compact JSON with one key n and integer value 37. No markdown.",
        '{"n":37}',
    ),
    (
        "sort",
        "Sort these words alphabetically, separated by one space, lowercase only. zebra plum apple",
        "apple plum zebra",
    ),
    (
        "code",
        "Write a single line Python assignment to variable result with the list [2, 4, 6]. Only code, no fences.",
        "result = [2, 4, 6]",
    ),
    (
        "repeat",
        "Respond only with the following exact sequence, preserving spaces. 2976 8531 4602 0734",
        "2976 8531 4602 0734",
    ),
]


def main():
    os.umask(0o077)
    parent = Path(os.environ["SLOT"])
    tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    load()
    base = array(-1, 0, "i").tolist()
    lib.free_state()
    if len(base) != 7510 or tk.decode(base[-1:]) != "READY":
        raise RuntimeError("Expected synthetic READY parent")

    def user(q):
        return tk.encode(
            "<|im_end|>\n<|im_start|>user\n"
            + q
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>",
            parse_special=True,
        )

    draft = Draft()
    with tempfile.TemporaryDirectory(prefix="qualify-", dir=os.environ["H"]) as d:
        folder = Path(d)
        with isolated(folder) as call:
            for name, q, expected in QUESTIONS:
                ids = base + user(q)
                call("RESTORE " + str(parent), "RESTORED ")
                path = save_step(call, folder, ids)
                os.environ["SLOT"] = str(path)
                start = time.monotonic()
                model = Decoder()
                if model.ids != ids[:-1]:
                    raise ValueError("Prefix mismatch")
                tok = ids[-1]
                output = []
                draft_rows = []
                for _ in range(32):
                    tok = model.step(tok)
                    draft_rows.append(draft.project(model, tok))
                    if tok in (248044, 248046):
                        break
                    output.append(tok)
                elapsed = time.monotonic() - start
                result = tk.decode(output)
                control, stats = call("GEN 32 " + ",".join(map(str, ids)), "DONE ")
                baseline = tk.decode([v for v in control if v not in (248044, 248046)])
                row = dict(
                    task=name,
                    input=len(ids),
                    cpu_reused=model.n - len(draft_rows),
                    seconds=round(elapsed, 3),
                    cpu=result,
                    gpu=baseline,
                    exact=result == expected,
                    match=result == baseline,
                )
                if tok == 248046:
                    dest = folder / "reply.slot"
                    publish(model, draft_rows, dest)
                    more = user(
                        "Repeat the last assistant reply exactly. No other text."
                    )
                    follow = model.ids + more
                    call("RESTORE " + str(dest), "RESTORED ")
                    cont, after = call("GEN 32 " + ",".join(map(str, follow)), "DONE ")
                    dest.unlink()
                    call("RESTORE " + str(path), "RESTORED ")
                    reference, original = call(
                        "GEN 32 " + ",".join(map(str, follow)), "DONE "
                    )
                    if (
                        int(after[8]) != model.n
                        or int(after[14]) != len(more)
                        or int(original[8]) != len(ids) - 1
                    ):
                        raise RuntimeError("Unexpected replay")
                    row.update(
                        gpu_reused=model.n,
                        repeat_match=cont == reference,
                        repeat=tk.decode(cont),
                    )
                print("RESULT " + json.dumps(row), flush=True)
                del model


if __name__ == "__main__":
    main()
