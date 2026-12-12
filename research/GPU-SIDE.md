# Can a GPU prepare work for multiple CPU writers?

**Yes, for the tested PCC two-pass CUDA profile and synthetic text.**
The GPU extended a parent with shared side instructions. We rebuilt the
child on a different host using a verified parent and a file of changed
regions. Four independent CPU processes then wrote four short answers.
Every answer matched its own GPU control through the stop token.
The [recorded measurements](side-results.json) separate deployed API runs
from isolated experiments.

## What passed

| GPU | CPU | Input | CPU processes | Required check | Result |
|---|---|---:|---:|---|---|
| llm-60 | llm-60 | 2,276 | 2 | Shared instructions, then different questions | 2/2 exact |
| llm-60 | r730 | 2,276 | 2 | Rebuilt shared instructions | 2/2 exact |
| llm-60 | llm-60 | 2,276 | 2 | GPU also prefills each question | 2/2 exact |
| llm-60 | r730 | 2,276 | 2 | Separate per-question updates | 2/2 exact |
| llm-60 | llm-60 | 131,072 | 2 | Same-machine shared instructions | 2/2 exact |
| llm-60 | r730 | 131,072 | 4 | Rebuilt shared instructions | 4/4 exact |
| llm-60 | r730 | 320,000 | 4 | Rebuilt shared instructions | 4/4 exact |

The 128K parent grew by 667 tokens to 131,739. The GPU held back the
last common token because its draft path requires lookahead. Every CPU
started from the same file and processed only its own remaining input.

| CPU on r730 | New input tokens | Expected and actual |
|---|---:|---|
| 1 | 21 | PEAR |
| 2 | 16 | LIME |
| 3 | 15 | MANGO |
| 4 | 20 | RAIN |

The reference answers came from fresh GPU restores of the original
parent with the complete suffix. The CPU decoder received token IDs for
its own suffix. Expected outputs were used only for comparison. These
lookups test state integrity and isolation. They do not establish the
quality of long-form writing, code review, other models or other profiles.

## What traveled

| Parent tokens | Parent bytes | Full prepared child bytes | Changed-region bytes |
|---:|---:|---:|---:|
| 2,276 | 225,223,216 | 236,999,576 | 196,871,343 |
| 131,072 | 2,497,184,656 | 2,508,961,016 | 197,901,925 |
| 320,000 | 5,829,874,576 | 5,841,650,936 | 199,413,409 |

The 320K update was 3.41% of its full child, the 128K update was 7.89% and the small update was 83.07%. Adding 667 tokens can change substantial recurrent state.
The encoding reuses verified identical ranges, so the update size is
larger than the change in file length. Independently prefilling two
questions needed 197,224,135 and 197,153,567 bytes against the original
small parent. Those readers needed just one new input token each.

A first attempt to reuse earlier ancestor records was rejected because
their lengths differed. The successful path uses `ranges.save`, verifies
each proposed common range, and transmits changed state including ancestor
records. After all readers finished, both the base and child SHA-256
digests still matched for each case. In disposable copies on r730, a
single flipped byte in the update and a single flipped byte in the parent
were each rejected before publication. Automated tests cover incomplete
input, the right prefix with the wrong parent, an internally consistent
but unexpected child, and attempts to overwrite an existing result.

The test sent synthetic files over SSH through a Surface. Concurrent
transfers shared the link. The 128K experiment took 288 seconds for the
one-time parent delivery, 21 seconds for the update and 9 seconds to
rebuild. Four readers each opened and verified a file independently.
Their group finished in 108 seconds including startup. These single
observations are environment-specific. A future pool should measure
queue delay, successful answers per parent and total cost separately.

## Live controller checks

The live WebOS API transfers GPU parents. It does not yet issue a GPU
side-prefill order or register the reconstructed side prefix. No extra
tariff was deployed. In a separate live test, llm-49 and llm-60 each
prepared a fresh synthetic turn concurrently. Each CPU answered twice
from its own host and twice from the other GPU. All eight exact-string
checks passed. Each cross-host delivery cost 215 CC. No same-host
delivery was charged. This checks both directions without assuming a
single preferred machine.

In a separate restart test the home coordinator was restarted while
two of three CPU branches were still working. The controller recovered
five completed requests for five steps, matching the ledger at 11,582 CC.
Two r730 investigations shared one verified parent delivery and one
215 CC transfer charge. A separate OpenAI-led run checked three local
findings, investigated one additional question and produced the expected
answer. Its WebOS charges totaled 5,283 CC. OpenAI usage is separate.

## Reproduce the isolated lab

Use trusted, matched two-pass engines and the CPU build and runtime
described in [the lab guide](README.md). Choose new private directories
for each experiment. Keep the live checkpoint pool separate. Set
`PYTHONPATH` to the CPU implementation and matching engine dependencies.
The GPU script needs a running compatible engine to identify its launch
arguments and enough spare memory for an isolated second process.
Run from a fresh private scratch directory on the sender with `LAB`
pointing to this research directory.

```bash
umask 077
python3 "$LAB/cpu/check_gpu_side.py" gpu --large --template "$LAB/../side_items.json"
python3 "$LAB/side_delta.py" pack
```

Deliver `cases.json` via a trusted channel and copy `parent.slot` once.
For a receiver with the verified parent, send only `child.delta` plus
the test manifest. From the matching private directory on the receiver,
run the following. Adjust CPU affinity to match the host if needed.

```bash
python3 "$LAB/side_delta.py" rebuild
for i in 0 1 2 3; do
    python3 "$LAB/cpu/check_gpu_side.py" cpu --index "$i" >"reader-$i.log" &
done
wait
cat reader-*.log
```

Omit `--large` for the short two-question case. To prefill each question,
add `--individual` to the GPU command. Pack and rebuild each question
with `--index 0` or `--index 1` and pass `--individual --index N` to
the CPU check. For same-host direct reads give the CPU a private copy
of `side.slot` named `rebuilt.slot`, or of `question-N/side.slot` named
`question-N.slot`. The native reader rejects hard links.

The [live locality experiment](../team_benchmark.py) uses an installed
[qtree](https://github.com/CC-David-CC/qtree) controller. Running it
without `--send` prints a preview. With `--send` it creates two GPU
turns, two deliveries and eight CPU requests. Use a new private
`--state` directory for its standalone journal. It has no recovery daemon.
If interrupted, inspect WebOS jobs before any new run.

## 320K and terminal branch checks

For a 320,000-token parent add `--tokens 320000` to the GPU command with
`--large`. Use file-backed scratch space on the sender. Holding an extra
5.83 GB in tmpfs tripped the native minimum available RAM check on the
first attempt. We retained the memory floor. On SSD the GPU saved 320,667
tokens. The CPU readers on r730 each evaluated only their own 15–21
remaining tokens. All four answers matched the GPU controls exactly.

Transferring through the test relay took 477.185 seconds for the parent
including the case file and 25.459 seconds for the update. Packing took
6.756 seconds and reconstruction 18.891 seconds. The [engine measurements](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4/checkpoint-sharing/native/qwen4_q4/checkpoint_sharing/RESULTS.md)
cover the separate signed-store replay and estimated charges.

A second test exercised the CPU terminal renderer on llm-60 with a synthetic
permission and environment message. From a fresh private directory with the
worker's tokenizer, chat template and model environment, run the following.

```bash
python3 "$LAB/cpu/check_terminal_side.py" gpu
python3 "$LAB/cpu/check_terminal_side.py" cpu
```

The shared prefix covered 144 tokens of two inputs. Their tails were 20 and
15 tokens. Per-question prefill left one token each. All four answers
matched their own GPU control including stop. Altered permissions changed
the prefix and failed the identity comparison.

## Deployment boundary

The live service uses verified parent transfers and CPU-side warming.
The signed preparation store, synthetic terminal renderer and long-context
runs above are isolated tests. A live GPU preparation path still needs
metered GPU dispatch, signed delivery and deduplication across restarts,
and end-to-end checks against the exact Qcodex runtime request before
offering that choice in a paid preview.
