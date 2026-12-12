"""Diagnostic one-token CPU continuation for a bounded Qwen4 PCC Loop profile."""

import copy
import os
import time

import numpy as np
from snapshot import GGUF, M, adapter, array, lib, load, many

# A read-only terminal fork also carries the new permissions and environment.
# Keep the native extend_state bound in native.cpp aligned with this buffer.
MAX_TAIL = 1280


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def silu(x):
    return x * sigmoid(x)


def norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)


def rope(x, pos):
    y = x.copy()
    theta = (pos * 1e7 ** (-np.arange(32) / 32)).astype("f")
    c, s = np.cos(theta), np.sin(theta)
    a, b = x[..., :32], x[..., 32:64]
    y[..., :32] = a * c - b * s
    y[..., 32:64] = a * s + b * c
    return y


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


class AttentionPages:
    """Keep the frozen prefix quantized, expanding only rows selected by the indexer."""

    def __init__(self, layer, part, n, cells, parent):
        self.n = n
        self.parent, self.layer, self.part = parent, layer, part
        if parent is None:
            self.q = array(layer, part, "i1").reshape(cells // 4, 2, 4, 4, 64)
            self.scale = array(layer, part + 2, "e").reshape(cells // 4, 2, 4, 4, 1)
        self.tail = np.empty((MAX_TAIL, 2, 256), "f")

    def fork(self, end):
        if self.parent is None or not self.n <= end <= len(self):
            raise ValueError("Expected a retained GPU parent and bounded CPU tail")
        pages = copy.copy(self)
        pages.tail = np.empty_like(self.tail)
        used = end - self.n
        pages.tail[:used] = self.tail[:used]
        return pages

    def __len__(self):
        return self.n + len(self.tail)

    def __setitem__(self, pos, value):
        if not self.n <= pos < len(self):
            raise IndexError(pos)
        self.tail[pos - self.n] = value

    def __getitem__(self, rows):
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if start >= self.n and step == 1:
                return self.tail[start - self.n : stop - self.n]
            rows = np.arange(start, stop, step)
        frozen = rows < self.n
        indices = rows[frozen]
        out = np.empty((len(rows), 2, 256), "f")
        if self.parent is not None:
            out[frozen] = self.parent.rows(self.layer, self.part, indices)
        elif indices.size:
            page, cell = np.divmod(indices, 4)
            out[frozen] = (
                self.q[page, :, cell] * self.scale[page, :, cell].astype("f")
            ).reshape(-1, 2, 256)
        out[~frozen] = self.tail[rows[~frozen] - self.n]
        return out


class Decoder:
    def __init__(self, parent=None):
        self.parent = parent
        if parent is None:
            self.w = GGUF(M / "model/trunk40.gguf")
            self.ple = GGUF(M / "engram/BF16.gguf")
            self.a = adapter()
            try:
                self.n = load()
                self._restore()
            finally:
                lib.free_state()
        else:
            self.w, self.ple, self.a = parent.w, parent.ple, parent.a
            self.n = parent.n
            self._restore()

    def _restore(self):
        def read(i, part, dtype="f"):
            return array(i, part, dtype, parent=self.parent)

        self.ids = read(-1, 0, "i").tolist()
        self.states = read(-1, 1).reshape(42, -1)
        self.history = read(-1, 2).reshape(8192, 9)
        self.tails = read(-1, 3).reshape(14, 3, 128)
        self.kv = []
        for i in range(14):
            fmt, cells, heads, dim, page, nblocks, idx = read(i, -1, "<i8")
            if (fmt, heads, dim, page, idx) != (
                1,
                2,
                256,
                4,
                128,
            ) or not self.n <= cells < self.n + 4:
                raise ValueError("Unexpected KV layout")
            if nblocks != self.n // 4 + 1:
                raise ValueError("Bad indexer rows")
            buffers = [
                AttentionPages(i, j, self.n, cells, self.parent) for j in range(2)
            ]
            pooled = np.empty(((self.n + MAX_TAIL) // 4, 128), "f")
            pooled[:nblocks] = read(i, 4).reshape(-1, 128)
            self.kv.append((*buffers, pooled))
        self.closed = 248069 in self.ids

    def fork(self):
        """Share the immutable GPU pages and weights. Copy every mutable CPU buffer."""
        if self.parent is None:
            raise ValueError("Only a retained parent can be forked")
        branch = copy.copy(self)
        branch.ids = self.ids.copy()
        branch.states = self.states.copy()
        branch.history = self.history.copy()
        branch.tails = self.tails.copy()
        if hasattr(self, "hidden"):
            branch.hidden = self.hidden.copy()
        branch.kv = []
        for keys, values, pool in self.kv:
            index = np.empty_like(pool)
            blocks = self.n // 4
            index[:blocks] = pool[:blocks]
            branch.kv.append((keys.fork(self.n), values.fork(self.n), index))
        return branch

    def ple_step(self, h, tok):
        cfg = self.w.config
        history = [tok, *self.ids[-2:][::-1]]
        m = cfg["qwen4exp.ple.layer_multipliers"]
        codes = [a * b for a, b in zip(history, m)]
        mixed = codes[0] ^ codes[1]
        rows = []
        for i, (base, vocab) in enumerate(
            zip(cfg["qwen4exp.ple.head_offsets"], cfg["qwen4exp.ple.head_vocab_sizes"])
        ):
            if i == 8:
                mixed ^= codes[2]
            rows.append(self.ple.row("per_layer_token_embd", base + mixed % vocab))
        values = np.concatenate(rows)

        def normalized(x, k):
            return norm(x.reshape(4, 2048)) * self.w.vec("blk.1.ple_norm_" + k).reshape(
                4, 2048
            )

        key = normalized(self.w.mv("blk.1.ple_key", values), "key")
        score = (key * normalized(h, "query")).sum(axis=1, keepdims=True) / np.float32(
            2048**0.5
        )
        gated = sigmoid(
            np.sign(score) * np.sqrt(np.maximum(abs(score), 1e-6))
        ) * self.w.mv("blk.1.ple_value", values)
        new = normalized(gated, "conv").ravel()
        taps = np.column_stack((self.history[:, ::3], new))
        output = silu(
            (taps * self.w.vec("blk.1.ple_conv1d").reshape(-1, 4)).sum(axis=1)
        )
        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1] = new
        return h + gated + output.reshape(4, 2048)

    def hc(self, h, key):
        x = norm(h).ravel() * self.w.vec(key + "norm")
        gate = self.w.mv(key + "up", silu(self.w.mv(key + "down", x) * 0.25))
        value = (x * sigmoid(gate)).reshape(4, -1).mean(axis=0)
        if key == "output_hc_":
            return value
        inject = 2 * sigmoid(self.w.mv(key + "inject", x) * 0.25)
        return value, inject[:, None]

    def gdn(self, slot, k, x):
        mem = self.states[slot]
        state = mem[:524288].reshape(128, 32, 128)
        hist = mem[524288:].reshape(8192, 3)
        raw = self.w.mv(k + "attn_qkv", x)
        taps = self.w.vec(k + "ssm_conv1d").reshape(8192, 4)
        conv = silu((hist * taps[:, :3]).sum(axis=1) + raw * taps[:, 3])
        hist[:, :-1] = hist[:, 1:]
        hist[:, -1] = raw
        qk = conv[:4096].reshape(2, 16, 128)
        q, kvec = np.tile(
            qk / np.sqrt((qk * qk).sum(axis=2, keepdims=True) + 1e-6), (1, 2, 1)
        )
        v = conv[4096:].reshape(32, 128)
        gate = self.w.mv(k + "ssm_alpha", x) + self.w.vec(k + "ssm_dt.bias")
        decay = np.exp(self.w.vec(k + "ssm_a") * np.logaddexp(0, gate))
        beta = sigmoid(self.w.mv(k + "ssm_beta", x))
        state *= decay[None, :, None]
        delta = (v - np.einsum("ihj,hi->hj", state, kvec)) * beta[:, None]
        state += kvec.T[:, :, None] * delta[None, :, :]
        z = np.einsum("ihj,hi->hj", state, q) * np.float32(128**-0.5)
        y = (norm(z) * self.w.vec(k + "ssm_norm")).ravel() * sigmoid(
            self.w.mv(k + "attn_gate", x)
        )
        return self.w.mv(k + "ssm_out", y)

    def qsa(self, slot, k, x):
        pos = self.n
        keys, values, pool = self.kv[slot]
        qgate = self.w.mv(k + "attn_q", x).reshape(16, 512)
        query = rope(norm(qgate[:, :256]) * self.w.vec(k + "attn_q_norm"), pos)
        keys[pos] = rope(
            norm(self.w.mv(k + "attn_k", x).reshape(2, 256))
            * self.w.vec(k + "attn_k_norm"),
            pos,
        )
        values[pos] = self.w.mv(k + "attn_v", x).reshape(2, 256)
        ik = self.w.mv(k + "indexer.k_proj", x).astype("e").astype("f")
        if pos % 4 == 3:
            mean = (self.tails[slot].sum(axis=0) + ik) * 0.25
            pool[pos // 4] = rope(
                norm(mean) * self.w.vec(k + "indexer.k_norm"), pos - 3
            )
        else:
            self.tails[slot, pos % 4] = ik
        blocks = (pos + 1) // 4
        if blocks > 512:
            iq = rope(
                norm(self.w.mv(k + "indexer.q_proj", x).reshape(4, 128))
                * self.w.vec(k + "indexer.q_norm"),
                pos,
            )
            # A nonfinite score can influence page selection even if the
            # final logits look valid. Reject it before choosing any pages.
            with np.errstate(over="raise", invalid="raise"):
                scores = np.maximum(iq @ pool[:blocks].T, 0).sum(axis=0)
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite attention scores")
            chosen = np.argpartition(scores, -512)[-512:]
            cells = np.concatenate(
                (
                    (4 * chosen[:, None] + np.arange(4)).ravel(),
                    np.arange(4 * blocks, pos + 1),
                )
            )
        else:
            cells = slice(0, pos + 1)
        a = keys[cells].transpose(1, 2, 0)
        b = values[cells].transpose(1, 0, 2)
        p = softmax((query.reshape(2, 8, 256) @ a) * (1 / 16))
        y = (p @ b).reshape(16, 256) * sigmoid(qgate[:, 256:])
        return self.w.mv(k + "attn_output", y)

    def moe(self, k, x):
        scores = self.w.mv(k + "ffn_gate_inp", x)
        ids = np.argpartition(scores, -8)[-8:]

        def expert(s, idx):
            gate = silu(self.w.mv(k + "ffn_gate_" + s, x, idx))
            up = self.w.mv(k + "ffn_up_" + s, x, idx)
            return self.w.mv(k + "ffn_down_" + s, gate * up, idx)

        result = sigmoid(self.w.mv(k + "ffn_gate_inp_shexp", x)) * expert("shexp", None)
        weights = softmax(scores[ids])
        if many is not None:
            gate = self.w.experts(k + "ffn_gate_exps", x, ids)
            up = self.w.experts(k + "ffn_up_exps", x, ids)
            projected = self.w.experts(k + "ffn_down_exps", silu(gate) * up, ids)
            for f, value in zip(weights, projected):
                result += f * value
        else:
            for i, f in zip(ids, weights):
                result += f * expert("exps", i)
        return result

    def step(self, tok, *, predict=True):
        if self.n >= len(self.kv[0][0]):
            raise ValueError("Suffix too long")
        self.closed |= tok == 248069
        h = np.tile(self.w.row("token_embd", tok), (4, 1))
        for j in range(56):
            il = j if j < 28 else j - 16
            k = f"blk.{il}."
            if il == 1:
                h = self.ple_step(h, tok)
            if j == 12:
                anchor = h.copy()
            if j == 28:
                prev, h = h, anchor
            repeat = 28 <= j < 44
            if repeat:
                key = f"mixers.{il}."
                u = norm((prev - h).ravel()) * (1 + self.a[key + "norm.weight"].ravel())
                delta = self.a[key + "mix_b.weight"] @ silu(
                    self.a[key + "mix_a.weight"] @ u
                )
                h += (sigmoid(self.a[key + "gate.weight"].ravel()) * delta).reshape(
                    4, 2048
                )
            for layer in ["attn", "ffn"]:
                x, inject = self.hc(h, k + "hc_" + layer + "_")
                if layer == "ffn":
                    out = self.moe(k, x)
                elif il % 4 == 3:
                    out = self.qsa(il // 4 + (7 if repeat else 0), k, x)
                else:
                    out = self.gdn(il - il // 4 + (21 if repeat else 0), k, x)
                if j >= 28:
                    key = (
                        ("core_lora.pass_1." if repeat else "coda_lora.universal.")
                        + str(il)
                        + "."
                        + ("attn" if layer == "attn" else "mlp")
                    )
                    coeff = 0.25 * (
                        self.a["meta.cd_omega"][il - 28]
                        if not repeat and self.closed
                        else 1
                    )
                    out += coeff * (
                        self.a[key + "_b.weight"] @ (self.a[key + "_a.weight"] @ x)
                    )
                h += inject * out
        self.hidden = h
        self.ids.append(tok)
        self.n += 1
        # Teacher-forced input already supplies the next token. Keep the
        # hidden state for the draft projection and skip the vocabulary head.
        if not predict:
            return None
        scores = self.w.mv("output", self.hc(h, "output_hc_"))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        if os.getenv("PCC_TEST_SCORES") == "1" and not hasattr(self, "first_margin"):
            second, first = np.partition(scores.ravel(), -2)[-2:]
            self.first_margin = float(first - second)
            print("CPU first logit margin", self.first_margin, flush=True)
        return int(scores.argmax())


if __name__ == "__main__":
    import json
    import sys

    from tokenizers import ByteLevelBPETokenizer

    root = M / "model/pack/tokenizer"
    vocab = json.loads((root / "vocab.json").read_text())
    decoder = {v: k for k, v in vocab.items()}
    enc = ByteLevelBPETokenizer(str(root / "vocab.json"), str(root / "merges.txt"))

    def fmt(ids):
        return "".join(decoder.get(i, f"[{i}]") for i in ids)

    t = time.monotonic()
    model = Decoder()
    print(
        "loaded", len(model.ids), fmt(model.ids[-16:]), time.monotonic() - t, flush=True
    )
    suffix = [
        248046,
        198,
        248045,
        *enc.encode("user\n" + sys.argv[1]).ids,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
        248069,
    ]
    print(fmt(suffix), flush=True)
    start = time.monotonic()
    for tok in suffix:
        answer = model.step(tok)
        print(
            tok,
            decoder.get(answer, answer),
            round(time.monotonic() - start, 3),
            flush=True,
        )
    output = []
    for i in range(16):
        if answer == 248046:
            break
        output.append(answer)
        answer = model.step(answer)
    print("reply", fmt(output), "seconds", time.monotonic() - start, flush=True)
