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


## Preparing terminal CPU side questions

Generate the synthetic calibration input with the matching Qcodex launcher
source. The command reads the local model catalog and needs no login.

```bash
PYTHONPATH=/path/to/codex/qcodex python3 -m research.meter.prepare > /path/to/side-template.json
```

Set `PCC_SIDE_TEMPLATE` on the CPU service to that file. The worker renders it
once at startup. It requires the expected 790-token suffix. Only the suffix
after the assistant answer and before the new question is retained. The paid
preparation checks the owner, file identity, turn and token count through the
gateway and worker. On each real question the worker compares the exact input IDs
and forks the mutable CPU buffers before it decodes. If the side instructions
differ, only a verified GPU parent can still be used. Missing or changed
parents cannot trigger a full prompt replay.

Run `python3 research/cpu/check_fork.py` with `D` set to the trusted native
fixture directory containing `prefix.slot`, `8326.json` and `8328.json`. Two sibling
branches must match independent CPU decodes byte for byte and leave the
prepared parent unchanged. This checks CPU fork isolation. The GPU and CPU
can still make different floating-point decisions.

## Persistent terminal forks

A terminal and a restricted app-server client can have different tool lists.
For an explicit read-only CPU fork, the gateway resolves the authenticated
account, GPU turn, physical slot and current file version. It removes the
routing marker and callable tools before signing the request. The worker
uses the GPU checkpoint's original tool header as history. The new
permissions, environment and question are still processed. The child can
return text only.

The worker checks every token after the first system header through the
saved answer. It rejects a changed answer or an expired, replaced or
wrong-owner file. It retains separate instruction prefixes for terminal
side questions and read-only forks. The first actual question and all
answers are outside these shared prefixes. A short CPU follow-up can reuse
the same prefix after resolving its original GPU turn within the account.
The read-only continuation limit is 1,280 tokens including output.
The lab extension writer supports the same limit after a native rebuild.

## PCC startup and disk checks

The Linux CPU reader runs as a systemd user service. Each instance has its
own loopback port and meter identity. Enable it on the user's default target
and enable lingering for the service account so boot can start it before login.
For a shared table built in RAM, require the table service and order the
readers after it. Confirm that the source weights survive reboot.

[Example storage drop-in](cpu/startup.conf.example) shows how to wait for a
late disk. Replace the mount path with the actual filesystem that holds the
private checkpoint directory. The service supplies the weights path in
`M` and an existing directory in `PCC_CHECKPOINT_DIRECTORY`. The pre-start
checks run before the worker binds its port. If one fails, systemd retries
in 15 seconds. A failed mount still needs to be fixed. The checks never
create a cache on the underlying root filesystem.

Run this read-only check as the service account after installation or a restart.
Substitute the expected CPU slot count and the specific old units on that host.

```bash
python3 research/cpu/check_startup.py --slots 1 --retired old-cpu.service old-meter.service
```

The check verifies persistent enablement, lingering, restart policy, running
processes, unique ports and worker identities. Each reader must reject a
credential-free request with HTTP 401. It also verifies that each listed
retired unit is inactive and persistently masked. It cannot prove a physical
boot or a successful inference. Test the latter by asking a CPU question
about a newly saved GPU response and checking its disk token count.

If the machine rebuilds its model table in RAM on boot, add
`--table qwen4-table.service` using the name of its oneshot service.
The check requires both `Requires=` and `After=` on each reader and a
successful, still active table service. It leaves the current table alone.

For older Strata engines using [the Python checkpoint pool](cpu/save_pool.py),
the whole pool's capacity and the amount of free disk to preserve are
separate settings. A compatible engine started with
`--session-min-free-mib 16384` calculates the exact serialized size before
writing and reserves 16 GiB beyond that file. The Python wrapper checks the
remaining free space again before publishing. Without a matching native
setting it requires room for the maximum possible file. Eviction still uses
the configured pool limit. A disk refusal can leave a usable GPU answer
without a CPU checkpoint. Check `/cache` before asking a side question.

## Returning prepared CPU answers to a GPU in the lab

The optional [branch decoder](cpu/reverse.py) keeps draft attention data
alongside the CPU answer. The final instruction needs the first token of
the eventual question. Each branch supplies that token independently.
The native extension writer now accepts up to 1,280 added tokens, including
the instructions, question and evaluated answer. Rebuild `pcc_cpu.so`
before testing longer branches. The format on disk is unchanged.

[The hardware check](cpu/check_branch_return.py) uses an isolated two-pass
engine and two synthetic questions. Use a private scratch directory and
an owned copy of the 838-token GPU save for the exact first user message
constructed by `exercise`, with the assistant answer MANGO. The matching
Qcodex side template is padded with harmless synthetic text to test the
1,004-token instruction length. This is a length test and does not require
a terminal transcript.

Set `SLOT` to that private copy and `PCC_SIDE_TEMPLATE` to the calibration
file. Use the reader's Python environment, tokenizer, draft weights and
`PCC_CHAT_TEMPLATE`. Provide a dummy `PCC_METER_SLOT`, a private empty
`PCC_CHECKPOINT_DIRECTORY` and a scratch `PCC_GPU_CATALOG` path for the
local renderer. No API key or live catalog is needed. The GPU check uses
the isolated runner in `split.py`, which needs the matching running engine
and enough spare VRAM for a second process. Run the two passes from the
same empty working directory, with the code directory on the path given
below.

```bash
python3 /path/to/research/cpu/check_branch_return.py
python3 /path/to/research/cpu/check_branch_return.py --gpu
```

On llm-60, preparing once took 163.2 seconds. The CPU then answered in
5.63 and 5.69 seconds before saving. Both compact files rebuilt exactly
the same bytes as full native exports. Only the parent, the two compact
files and their test metadata were needed to reopen the branches.
A fresh GPU process restored 1,874 and 1,875 tokens respectively. Both
follow-ups read 23 new tokens. Replaying from the original GPU parent read
1,059 and 1,060 tokens. The returned tokens matched each corresponding
replay. These are two examples on one CUDA profile. The live CPU readers
still keep shared instructions in memory and do not export answer files.
