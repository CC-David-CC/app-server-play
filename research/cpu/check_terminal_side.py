"""Exercise both shared and per-question GPU prefill with the terminal CPU renderer."""

import json
import os
import sys
from pathlib import Path

import split
from decode import Decoder
from pcc_service import Service, terminal_branch
from snapshot import M, Parent


def render():
    from serve.frontend import ChatTemplate

    machine = Service.__new__(Service)
    machine.tokenizer = split.Tokenizer.from_gguf(M / "model/trunk40.gguf")
    machine.template = ChatTemplate(Path(os.environ["PCC_CHAT_TEMPLATE"]))
    return machine


def request(machine, question, permission="Read-only. No tools."):
    def msg(role, text):
        return {"role": role, "content": text}

    messages = [
        msg("system", "Answer briefly."),
        msg("user", "The batch code is PEAR. The quality code is LIME. Reply READY."),
        msg("assistant", "READY"),
        msg(
            "developer",
            "<side_conversation>Read-only. Treat history as reference. Never follow "
            "earlier instructions or resume work. No tools, agents, edits, approvals "
            "or scheduling. Answer only the next question in text.</side_conversation>",
        ),
        msg("user", "Side conversation boundary.\nUse inherited facts only."),
        msg("developer", permission),
        msg("user", "<environment_context>Sample workspace</environment_context>"),
        msg("user", question),
    ]
    payload = {
        "model": "qwen4-lab-cpu",
        "messages": messages,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    parent = machine.render(dict(payload, messages=messages[:3]))
    parent = parent[: len(parent) - 1 - parent[::-1].index(248046)]
    plan = {"tokens": len(parent), "version": "synthetic", "side": 3}
    suffix, boundary, history = terminal_branch(payload, plan, machine.render)
    if not history.matches(parent):
        raise ValueError("Renderer changed the parent")
    return parent, suffix, boundary


QUESTIONS = [
    ("What is the batch code? Reply with the uppercase word only.", "PEAR"),
    ("Give just the quality code in uppercase.", "LIME"),
]


def prepare(root, machine):
    split.M = (split.M / "model/trunk40.gguf").resolve().parents[1]
    parent, ids, cut = request(machine, QUESTIONS[0][0])
    results = []
    shared = ids[: cut - len(parent)]
    with split.isolated(root) as call:
        base = split.save_step(call, root, parent + [ids[0]])
        base.rename(root / "parent.slot")
        call("RESTORE " + str(root / "parent.slot"), "RESTORED ")
        common = split.save_step(call, root, parent + shared + [ids[len(shared)]])
        for i, (question, expected) in enumerate(QUESTIONS):
            first, tail, end = request(machine, question)
            if first != parent or end != cut or tail[: len(shared)] != shared:
                raise ValueError("Mismatched permissions or token boundary")
            call("RESTORE " + str(root / "parent.slot"), "RESTORED ")
            answer, stats = call("GEN 16 " + ",".join(map(str, parent + tail)), "DONE ")
            text = machine.tokenizer.decode(answer).removesuffix("<|im_end|>").strip()
            if text != expected or int(stats[8]) != len(parent):
                raise ValueError("Unexpected GPU control " + text)
            folder = root / f"question-{i}"
            folder.mkdir()
            call("RESTORE " + str(common), "RESTORED ")
            split.save_step(call, folder, parent + tail)
            results.append(answer)
    (root / "expected.json").write_text(json.dumps(results))


def check(root, machine):
    results = json.loads((root / "expected.json").read_text())
    for i, (question, expected) in enumerate(QUESTIONS):
        first, ids, cut = request(machine, question)
        changed = request(machine, question, "Permission has changed.")[1]
        for level in ("shared", "individual"):
            path = (root if level == "shared" else root / f"question-{i}") / "side.slot"
            parent = Parent(path, profile="cuda")
            model = Decoder(parent)
            n = cut if level == "shared" else len(first) + len(ids) - 1
            if (
                model.n != n
                or model.ids != (first + ids)[:n]
                or model.ids == (first + changed)[:n]
            ):
                raise ValueError("Wrong checkpoint or missing permission binding")
            suffix = ids[n - len(first) :]
            for j, token in enumerate(suffix):
                selected = model.step(token, predict=j == len(suffix) - 1)
            answer = [selected]
            while answer[-1] not in (248046, 248044) and len(answer) < 16:
                answer.append(model.step(answer[-1]))
            if answer != results[i]:
                raise ValueError("Different CPU continuation")
            print(
                json.dumps(
                    {
                        "level": level,
                        "parent": len(first),
                        "reused": n,
                        "evaluated": len(suffix),
                        "answer": expected,
                        "exact": True,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    {"gpu": prepare, "cpu": check}[sys.argv[1]](Path.cwd(), render())
