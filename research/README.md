# Checkpoint experiments

These files are optional. The Python app-server lessons and qtree can run
without model weights, SSH access to any GPU, or a compiled reader.

| Component | What to inspect |
|---|---|
| `catalog.py`, `checkpoints.py` | Reader compatibility, private owner namespaces, verified restores and eviction |
| `ranges.py`, `stream_state.py` | Rebuild an extension from the exact original and changed byte ranges |
| `cpu/local_cache.py`, `cpu/extension.py` | Store a compact CPU continuation and materialize it for a native reader |
| `cpu/session.py`, `cpu/http_worker.py` | Verify a signed order, enforce a reuse threshold and stop on disconnect |
| `meter/prepare.py`, `meter/proof.py` | Prepare a side prefix and verify a destination receipt |

Run `python3 -m unittest -q` from the repository root for small synthetic tests.
They cover mismatched owners, corruption, pinning, eviction, transfer math,
compact reconstruction, authenticated local HTTP and cancellation. They do
not run a model.

The native CPU experiments use the two-pass Qwen4 PCC profile and trusted
local text checkpoints. Build on the target CPU. In `research/cpu`, set
`M` to a compatible model workspace with the Strata source under `engine`,
and `H` to a build workspace with GGML headers in `source/ggml/include` and
libraries in `build/bin`. Use `bash build.sh` with a C++20 compiler and OpenMP.
The optional `bash build_q81.sh` kernel requires AVX2 and F16C. Set
`PCC_TEST_Q81=1` to use it. The Python reader needs NumPy, the matching
trunk, engram, adapter, and the path of a trusted snapshot in `SLOT`.

The scripts that compare hardware require the corresponding model pack,
draft, tokenizer and synthetic test fixtures. The signed session harness also
requires the [PCC meter and terminal adapter](https://github.com/CC-David-CC/Private_Context_COW/tree/qwen4/metered-worker/native/qwen4_q4)
and an isolated WebOS test gateway. Runtime files, operational deployment
scripts and credentials stay outside this project.

The [PCC checkpoint experiments](https://github.com/CC-David-CC/Private_Context_COW/tree/qwen4/checkpoint-sharing/native/qwen4_q4/checkpoint_sharing)
describe compatibility and benchmark conditions. Reader compatibility and
worker availability are separate. Never submit a file supplied by an untrusted
client to the native decoder.
