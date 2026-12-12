"""Isolated test of direct two-pass PCC GPU to CPU continuation."""

import contextlib
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from snapshot import M, load, array, lib

sys.path.insert(0, str(M / "two-pass-mtp2-off/terminal"))
from tools.strata_tokenizer import Tokenizer


@contextlib.contextmanager
def isolated(run, text_only=False):
    candidates = []
    for pid in Path("/proc").glob("[0-9]*"):
        try:
            if (
                pid.stat().st_uid != os.getuid()
                or (pid / "exe").readlink().name != "pcc-qwen4-q4"
            ):
                continue
            argv = (pid / "cmdline").read_bytes().decode().strip("\0").split("\0")
            if "--serve" in argv and str(M / "model/trunk40.gguf") in argv:
                candidates.append(argv)
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    (args,) = candidates
    if text_only:
        args.remove("--vision")
    if "--loop-passes" not in args or args[args.index("--loop-passes") + 1] != "2":
        raise ValueError("Expected two-pass worker")
    mem = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    if mem < 35000:
        raise RuntimeError("Insufficient GPU room for isolated test")
    args[args.index("--conversation-cache-mib") + 1] = "0"
    env = dict(
        os.environ,
        STRATA_OFFLINE="1",
        STRATA_DATA_DIR=str(run),
        STRATA_REPORT_REUSE_SOURCE="1",
    )
    with (run / "gpu.log").open("w") as log:
        p = subprocess.Popen(
            args, stdin=-1, stdout=-1, stderr=log, env=env, text=True, cwd=run
        )

    def request(command, tag, *, cancelled=None):
        if cancelled is None:
            return exchange(command, tag)
        if tag != "DONE " or not command.startswith("GEN "):
            raise ValueError("Only generation can be interrupted")
        done = threading.Event()

        def stop_on_disconnect():
            while not done.wait(0.025):
                if cancelled(0):
                    # The engine resets STOP at GEN entry. Repeat until DONE
                    # in case the first signal arrived before command dispatch.
                    try:
                        print("STOP", file=p.stdin, flush=True)
                    except BrokenPipeError:
                        return

        print(command, file=p.stdin, flush=True)
        watcher = threading.Thread(target=stop_on_disconnect)
        watcher.start()
        try:
            return exchange(None, tag)
        finally:
            done.set()
            watcher.join()

    request.logprobs = []

    def exchange(command, tag):
        request.logprobs.clear()
        if command:
            print(command, file=p.stdin, flush=True)
        output = []
        while True:
            line = p.stdout.readline().strip()
            if not line and p.poll() is not None:
                raise RuntimeError(f"GPU exited {p.returncode}")
            if line.startswith(("ERR", "SERR", "FATAL")):
                raise RuntimeError(line)
            if line.startswith("LP "):
                request.logprobs.append(line.split()[1:])
            if line.startswith("T "):
                output.append(int(line.split()[1]))
            if line.startswith(tag):
                print(line[:210], flush=True)
                return output, line.split()

    try:
        request(None, "READY ")
        yield request
    finally:
        p.stdin.close()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()


def save_step(call, run, ids):
    t = time.monotonic()
    _, counts = call("GEN 0 prefill=1 " + ",".join(map(str, ids)), "DONE ")
    if int(counts[1]) != 0 or int(counts[2]) != len(ids):
        raise RuntimeError("GPU generated output during prefill")
    path = run / "side.slot"
    _, saved = call("SAVE " + str(path), "SAVED ")
    if int(saved[1]) != len(ids) - 1:
        raise RuntimeError("Unmatched GPU state")
    print("GPU suffix prefill and save", round(time.monotonic() - t, 3), flush=True)
    return path


def decode(path, ids, tokenizer):
    from decode import Decoder

    os.environ["SLOT"] = str(path)
    t = time.monotonic()
    model = Decoder()
    if model.ids != ids[: model.n] or model.n != len(ids) - 1:
        raise RuntimeError("Unmatched CPU prefix")
    loaded = time.monotonic() - t
    out = []
    tok = ids[-1]
    for _ in range(16):
        tok = model.step(tok)
        if tok in (248046, 248044):
            break
        out.append(tok)
    print(
        json.dumps(
            dict(
                reused=len(ids) - 1,
                evaluated=1,
                output=len(out),
                answer=tokenizer.decode(out),
                load_s=loaded,
                total_cpu_s=time.monotonic() - t,
            )
        ),
        flush=True,
    )
    return out


if __name__ == "__main__":
    os.umask(0o077)
    run = Path(tempfile.mkdtemp(prefix="split-", dir=os.environ["H"]))
    print(run, flush=True)
    tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    load()
    prefix = array(-1, 0, "i").tolist()
    lib.free_state()
    items = json.loads(Path(__file__).resolve().parents[2].joinpath("side_items.json").read_text())
    messages = [(v["role"], v["content"][0]["text"]) for v in items]
    messages.append(
        (
            "user",
            "Extract the batch number stated in the inherited records. Reply with only four digits.",
        )
    )
    tail = "".join(f"<|im_end|>\n<|im_start|>{role}\n{text}" for role, text in messages)
    tail += "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    ids = prefix + tk.encode(tail, parse_special=True)
    with isolated(run) as call:
        call("RESTORE " + os.environ["SLOT"], "RESTORED ")
        path = save_step(call, run, ids)
        control, _ = call("GEN 16 " + ",".join(map(str, ids)), "DONE ")
        print("GPU", tk.decode(control), flush=True)
    result = decode(path, ids, tk)
    assert tk.decode(result) == "6716"
    assert result == [i for i in control if i not in (248046, 248044)]
