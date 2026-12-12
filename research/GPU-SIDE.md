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

## Live Qcodex acceptance tests, 2026-12-12

A separate opt-in route now runs on llm-60 GPU and r730 CPU under
[WebOS](https://github.com/CC-David-CC/WebOS/blob/webos/chat-cache/scripts/webos_inference/fleet.md).
The 128K and 320K measurements above are still lab results. The live
requests below used small synthetic projects, ordinary Qcodex forks,
the actual billing ledger and production workers.

### Same parent, same two questions

A project home on naked-builder had a completed text turn on llm-60.
r730 already held a verified 225,780,504-byte copy. From a Surface,
a user can select the registered project and type the following,
substituting an actual completed team run for RUN_ID.

```text
/project field-guide
/fanout --gpu-prepare --checks 2 --on r730 --from RUN_ID Quote the current approved batch and quantity. Exclude superseded records. Give two short lines only.
```

Review the preview and approve once. The parent copy showed 0 CC.
The test closed the terminal while the request was queued. Reopen
`/result RUN_ID` using the new ID on any linked Surface. For the control,
use the original parent ID and omit `--gpu-prepare`. Both runs returned
the same two quotations from the approved records and excluded the retired
record. The actual questions, answers, token limits and rates matched.

| Measured step | Existing path | GPU preparation |
|---|---:|---:|
| Original parent tokens | 2,305 | 2,305 |
| Shared instructions evaluated on GPU | 0 | 195 |
| First CPU, restored + evaluated | 2,305 + 233 | 2,500 + 38 |
| Second CPU, restored + evaluated | 2,500 + 40 | 2,500 + 40 |
| Accepted output per CPU | 19 | 19 |
| GPU preparation | 0 CC | 529 CC |
| Changed data | 0 CC | 180 CC |
| CPU charges | 299 + 137 CC | 237 + 237 CC |
| Preparation, delivery and CPU checks | 436 CC | 1,183 CC |
| Time for these steps | 174.13 s | 56.34 s |
| Entire workflow including lead and citations | 16,252 CC | 15,807 CC |

The original reader computed the instructions and then handled both
questions in sequence, reusing its RAM for the second. Two distinct
r730 processes used the GPU prefix in parallel. The GPU read the original
from disk, emitted no answer tokens, and sent 188,552,659 bytes of changed
ranges through the gateway. The receiver verified the parent, rebuilt
229,174,588 bytes, checked the full SHA-256 and loaded the native format.
The question counts include each turn's template ending.

Timings sum preparation (2.11 s), delivery (11.18 s) and the interval
between the first reader submission and last reader completion (43.05 s).
The comparison excludes queueing, planning, review and source selection.
The preparation path cost 747 CC extra for these steps. The lead consumed
different amounts of work across the two runs, which reversed the totals.
This single comparison does not predict a fixed speedup or a cost saving.
A further cold-load verification run used two different role prompts,
evaluated 32 and 31 new tokens, and returned the same two source lines.

### Interruption and code delivery

The number-lab project started from a fixed Git revision. A controlled
restart of the qtree coordinator occurred after both CPU orders had
active executions. The recovered job retained the original child and
turn IDs. Each CPU reused 2,545 tokens and evaluated its own 43 or 45
tokens. Three enrolled writers returned one isolated task commit each
through box-git. The integration commit passed four tests again in a
fresh export and additional checks for input sizes 0 through 20.
Both main branches remained at the approved base. The workflow cost
31,042 CC, including three writer proposals.

For both workloads, replaying the same approval and delivery returned
the same IDs and charges. An independent audit checked each worker HMAC
and receipt digest against the settled order, worker, counters, turn
and ledger posting. The terminal report had six signed executions and
one delivery. The code run had nine signed executions and two deliveries.
All holds cleared. The result summaries matched across surface16-1,
surface16-2, surface13-8 and naked-builder. No secrets, conversation IDs
or live receipt bodies are included here.

The first live attempt rejected a temporary SAVE path. That step charged
zero CC and dispatched no CPU questions. The corrected exporter uses a
managed content key. A later reader hit its 128-token output limit in
a separate test. The result view flags this condition and the project
home checks selected lines against Git. A successful transfer cannot
establish that the model's answer is correct.

### Repeating the checks

Use the [qtree workflow](https://github.com/CC-David-CC/qtree/blob/main/TEAMS.md#prepare-shared-instructions-on-the-gpu)
with a project and approved test data you control. Preserve the run ID.
Compare `qtree result --json RUN_ID` on linked clients. Check each reader's
receipt digest, shared prefix digest, parent length and evaluated count.
An operator with access to the private meter can also validate each
signature and the corresponding posting under the original order ID.
Keep private ledger exports off public Git hosts. Reopening results is
free. New approvals can create new charges.

### Optional eviction for imported checkpoints

Set `PCC_IMPORT_LRU=1` in each reader sharing the same pool to let a new
import or temporary reader pin reclaim older imports. The default keeps
the earlier refusal behavior. The import and pool locks serialize
admission. A capacity probe plans eviction without removing files.
Actual admission checks the byte limit and free-space floor again.
It can remove a cold copy before a later network failure, so a preview
does not promise future residency.

Only private, tracked imports matching their recorded file generations
are candidates. Active pin sources, the base being reconstructed,
parents of present changed-region copies, and other files are excluded.
Import and pin use update recency in the private index. Existing entries
start with their file modification times. A cache miss leaves the original
payment receipt intact. The API must confirm presence separately before
offering reuse. Get a new quote for a missing copy.

To roll back, drain the readers, remove the setting and restart every
reader on the pool. The optional recency table is ignored by older
versions. No file reconstruction or database rollback is needed.
