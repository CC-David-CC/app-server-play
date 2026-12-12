"""Private round-trip test for the llm-60 two-pass synthetic Qcodex side fixture."""

import ctypes as ct
import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from decode import MAX_TAIL, Decoder, norm, rope, sigmoid, silu
from snapshot import GGUF, M, lib, load


class Draft(GGUF):
    def __init__(self):
        directory = Path.home() / ".local/share/qwen4-drafts/1207/rt"
        for name, digest in [
            (
                "dense.txt",
                "0783d54a4d1627f8e01e880b65478b6c354c9f4ebb361757ed5e4436f7164197",
            ),
            (
                "dense.bin",
                "fa66b5de96f09ff0bddf25d37d61f9a8318dee7636433536440d6076d0ef6694",
            ),
        ]:
            with (directory / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("Unexpected draft")
        self.mem = np.memmap(directory / "dense.bin", mode="r", dtype="u1")
        self.start = 0
        self.weights = {}
        for line in (directory / "dense.txt").read_text().splitlines():
            key, typ, r, c, offset, _ = line.split()
            self.weights[key.removesuffix(".weight")] = (
                [int(c), int(r)],
                {"q8_0": 8, "bf16": 30, "f32": 0}[typ],
                int(offset),
            )

    def project(self, model, next_token):
        e = norm(model.w.row("token_embd", next_token)) * self.vec(
            "pre_fc_norm_embedding"
        )
        h = norm(model.hidden.ravel()) * self.vec("pre_fc_norm_hidden")
        z = np.stack([self.mv("fc_hidden", v) for v in h.reshape(4, 2048)]) + self.mv(
            "fc_embedding", e
        )
        prefix = "attn_hyper_connection."
        x = (norm(z) * self.vec(prefix + "hc_norm").reshape(4, 2048)).ravel()
        gates = self.mv(
            prefix + "input_mix_weight_up",
            silu(self.mv(prefix + "input_mix_weight_down", x) * 0.25),
        )
        mixed = (x * sigmoid(gates)).reshape(4, 2048).mean(axis=0)
        k = self.mv("self_attn.k_proj", mixed).reshape(2, 256)
        v = self.mv("self_attn.v_proj", mixed).reshape(2, 256)
        return rope(norm(k) * self.vec("self_attn.k_norm"), model.n - 1), v


class BranchDecoder(Decoder):
    """Optional lab decoder for forking a prepared prefix and returning replies to a GPU."""

    def __init__(self, parent, draft):
        super().__init__(parent)
        self.draft = draft
        self.rows = []

    def fork(self):
        state = super().fork()
        state.rows = self.rows.copy()
        return state

    def _row(self, next_token):
        if self.n != self.parent.n + len(self.rows) + 1:
            raise ValueError("Missing CPU draft history")
        row = self.draft.project(self, next_token)
        for tensor in row:
            tensor.setflags(write=False)
        return row

    def step(self, tok, *, predict=True):
        # Each draft row needs the NEXT token. The last instruction's successor
        # is unknown until the question arrives, and can differ between siblings.
        row = self._row(tok) if self.n > self.parent.n else None
        token = super().step(tok, predict=predict)
        if row is not None:
            self.rows.append(row)
        return token

    def completed_rows(self, stop):
        if stop not in (248044, 248046):
            raise ValueError("A completed text reply is required")
        return [*self.rows, self._row(stop)]


def payload(model, draft_rows, start):
    """Produce the exact buffers that the native writer appends to a parent."""
    end = model.n
    if not 0 < end - start == len(draft_rows) <= MAX_TAIL:
        raise ValueError("Invalid output or suffix")
    values = np.array(
        [(k[start:end], v[start:end]) for k, v, _ in model.kv]
        + [tuple(zip(*draft_rows))],
        dtype="f",
    )
    if values.shape != (15, 2, end - start, 2, 256):
        raise ValueError(values.shape)
    blocks = values.reshape(-1, 64)
    scale = (np.max(abs(blocks), axis=1, keepdims=True) / 127).astype("e")
    quant = (
        np.rint(blocks / np.where(scale == 0, 1, scale).astype("f"))
        .clip(-127, 127)
        .astype("i1")
    )
    pools = np.array(
        [pool[start // 4 : end // 4] for _, _, pool in model.kv], dtype="f"
    )
    data = [
        np.array(model.ids, "i"),
        model.states,
        model.history,
        model.tails,
        quant,
        scale,
        pools,
    ]
    for a in [*data, values]:
        if not a.flags.c_contiguous or not np.isfinite(a).all():
            raise ValueError("Invalid data")
    return data


def extend(path, data):
    if path.exists():
        raise FileExistsError(path)
    end = len(data[0])
    lib.extend_state.argtypes = [ct.c_char_p, ct.c_int] + [ct.c_void_p] * 7
    code = lib.extend_state(os.fsencode(path), end, *(a.ctypes.data for a in data))
    if code:
        raise ValueError(code)


def publish(model, draft_rows, path):
    try:
        start = model.parent.clone() if model.parent is not None else load()
        extend(path, payload(model, draft_rows, start))
    finally:
        lib.free_state()


def main():
    from split import Tokenizer, isolated

    os.umask(0o077)
    run = Path(tempfile.mkdtemp(prefix="reverse-", dir=os.environ["H"]))
    print(run, flush=True)
    tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    model = Decoder()
    draft = Draft()
    start = model.n
    if start != 8322 or model.ids[-1] != 248068:
        raise ValueError("Expected synthetic side fixture")
    draft_rows = []
    tok = 248069
    for _ in range(16):
        tok = model.step(tok)
        draft_rows.append(draft.project(model, tok))
        if tok == 248046:
            break
    answer = tk.decode(model.ids[start + 1 :])
    print("CPU", start, model.n, answer, flush=True)
    if answer != "7389" or tok != 248046:
        raise ValueError("Wrong CPU answer")
    path = run / "cpu.slot"
    before = time.monotonic()
    publish(model, draft_rows, path)
    print("CPU saved", model.n, round(time.monotonic() - before, 3), flush=True)
    suffix = tk.encode(
        "<|im_end|>\n<|im_start|>user\nRepeat your last answer. Only four digits.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        parse_special=True,
    )
    ids = model.ids + suffix
    with isolated(run) as call:
        _, restored = call("RESTORE " + str(path), "RESTORED ")
        result, stats = call("GEN 16 " + ",".join(map(str, ids)), "DONE ")
        print("GPU continuation", tk.decode(result), flush=True)
        if (
            int(restored[1]) != model.n
            or int(stats[8]) != model.n
            or int(stats[14]) != len(suffix)
        ):
            raise RuntimeError("CPU suffix replayed")
        call("RESTORE " + os.environ["SLOT"], "RESTORED ")
        control, base = call("GEN 16 " + ",".join(map(str, ids)), "DONE ")
        print("GPU control", tk.decode(control), flush=True)
        if (
            int(base[8]) != start
            or result != control
            or tk.decode(result).removesuffix("<|im_end|>") != answer
        ):
            raise RuntimeError("Bad control or mismatched answer")
        print("PASS", flush=True)


if __name__ == "__main__":
    main()
