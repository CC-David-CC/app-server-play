# App Server Play · Number Lab

Learn how to start Codex or Qcodex from Python, fork a conversation, and
compare the answers from different workers. The `qtree` client adds a local
conversation browser and explicit transfers between machines.

See [GPU-prepared side branches](research/GPU-SIDE.md) for the four-writer
experiment and [qtree teams](https://github.com/CC-David-CC/qtree/blob/main/TEAMS.md)
for the deployed controller.

Use Linux, Python 3.11 or later and Git for worktrees. The offline tests and
handoff preview need no model or API key.

```bash
python3 -m unittest -q
python3 handoff.py
```

For a live session, install and sign in to [Codex](https://github.com/openai/codex)
or [Qcodex](https://github.com/CC-David-CC/codex/tree/qcodex/worker-placement/qcodex).
WebOS-specific commands require Qcodex and a working WebOS account. Use
`qcodex models --json` to check enabled groups before running a paid example.

## Example fleet

[fleet.example.toml](fleet.example.toml) gives sample client names, a relay
and the processors that can read a particular synthetic checkpoint. The
example is the fallback when no local file is installed. To customize it, run

```bash
mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/qtree"
cp -n fleet.example.toml "${XDG_CONFIG_HOME:-$HOME/.config}/qtree/fleet.toml"
```

You can also set `QTREE_CONFIG` to the path of your own TOML file. List only
trusted SSH aliases. Configure the addresses and identities in your own SSH
config. A relay requires a working SSH connection from that relay to the target.
Install qtree at both ends. The destination alias must match its hostname.
No SSH connection runs on install. The GPU and CPU reader list describes an
offline format test. Qcodex checks live service availability separately.

## 1. Watch two real app servers start

```bash
python3 lesson.py codex --trace
python3 lesson.py qcodex --trace
python3 lesson.py qcodex --model qwen4-llm-49-gpu
```

These commands stop before sending a prompt. Check the **Provider**, **Model** and **Thread** lines. Each run opens its own temporary thread. Qcodex talks to the WebOS fleet through api.ksu.codes. Codex uses the OpenAI provider on this installation.

Read [lesson.py](lesson.py) first. [transport.py](transport.py) handles the connection and message IDs.

| What Python sends or receives | What it means |
|---|---|
| → `initialize` and ← reply | Introduce this app once per connection |
| → `initialized` | Signal that the connection is ready |
| → `thread/start` and ← reply | Choose a working directory and get a conversation ID and resolved model |
| → `turn/start` and ← reply | Submit one prompt on the thread and get a turn ID |
| ← `item/agentMessage/delta` | Display a piece of the answer |
| ← `item/completed` | Collect a complete message |
| ← `turn/completed` | Check whether the turn succeeded, failed or was interrupted |

## 2. Try two turns in one thread

The following examples send real prompts and can consume usage or CC. Use toy inputs. Tracing prints outgoing prompts. These examples use an empty temporary folder and request a read-only sandbox. The lesson declines server requests for extra capabilities.

```bash
python3 lesson.py qcodex --model qwen4-llm-49-gpu --trace \
  --ask 'Convert [3,8,3,1] to CSV. No tools.' \
  --ask 'Which digit appeared twice?'
```

Compare the single thread ID with the two turn IDs. To try OpenAI, use `python3 lesson.py codex --ask 'Convert [3,8,3,1] to CSV. No tools.'`

## 3. Let Python manage a handoff

```bash
python3 handoff.py
```

This preview uses sample answers offline. Read [handoff.py](handoff.py) to see what moves between providers. In live mode OpenAI proposes four digits, Python validates and re-encodes them, then Qcodex formats them. Python checks the exact result. In an everyday app Python can handle CSV conversion directly. The point here is to make the messages easy to check.

```bash
python3 handoff.py --live --model qwen4-llm-49-gpu
```

If only the last review needs another try, use the input array and validated
CSV from that run. For example, this command checks the pair locally, then
requests just the OpenAI review. It makes no Qcodex request.

```bash
python3 handoff.py --live --review-only '[4,7,4,2]' 4,7,4,2
```

Use `--openai-model NAME` to choose a different available reviewer. For a
saved Surface assignment, see `qtree review` below.

## 4. Connect to a server that stays running

By default Python starts a child process and speaks JSON over its standard input and output. A Unix socket lets other local clients connect to an existing server. Codex uses WebSocket framing on that socket. These optional commands use a private runtime directory.

In one terminal run

```bash
mkdir -m 700 -p "${XDG_RUNTIME_DIR:?}/number-lab"
qcodex app-server --listen "unix://$XDG_RUNTIME_DIR/number-lab/q.sock"
```

In a second terminal in this project run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'websockets>=14,<17'
.venv/bin/python lesson.py qcodex --socket "$XDG_RUNTIME_DIR/number-lab/q.sock" --trace
```

Repeat the last command. The server stays up while each client requests a new thread. Stop the server with Ctrl+C in the first terminal. For OpenAI use `codex` in both commands and a different socket filename.

## 5. Think about the machines separately

- The client machine runs the UI or Python controller.
- The app-server machine owns its chats and runs local tools in the chosen directory. A thread fork copies conversation history. To edit independently, give the child its own Git branch and worktree.
- An inference worker runs a model. Choosing `qwen4-llm-49-gpu` changes where Qwen processes a turn. The project stays on the app-server machine.
- A Git server can exchange commits between clones. A second independent app server needs its own thread and enough task context to continue.

Plain `/btw What tests are missing?` inherits the current model. On Qcodex, `/btw --gpu` and `/btw --cpu` select the corresponding processor on the same host when available. For a short text continuation, start on the GPU and check that it saved a compatible checkpoint first.

## 6. Browse a conversation and fork it

Run `./install.sh` to install the local `qtree` wrapper. It requires a configured Qcodex launcher. Run `qtree` or `qtree --root THREAD_UUID`.

| Key | Action |
|---|---|
| Up, Down, Enter | Select a turn and read it |
| i | Fetch usage, measured first replies and current thread disk copies |
| f | Fork at the selected turn and ask a question |
| g, c | Start a separate GPU or CPU side question |
| s | Preview one selected turn and send it to another Surface after confirmation |
| j | List recent assignments and retrieve the saved result and charge |
| p | Review preparation for terminal /btw or the read-only app-server exercise |
| Shift+P | Review preparation for saved CPU branches from this terminal GPU turn |
| m, d | Mark one answer and compare another with it |
| w | Create a separate task branch and directory from the repository’s current committed HEAD |
| r, q | Refresh or exit |
| ! | Inspect unavailable histories if the browser shows a warning |

Forking leaves the original thread intact. The Git worktree starts at the current commit even if you selected an earlier chat turn. These examples use read-only turns. Generation can spend CC.

### Keep a terminal side answer in the tree

After a Qcodex GPU answer, open `qtree --root THREAD_UUID` on the same
client. Select the latest saved GPU turn and press `c`. Enter a short text
question. The new read-only CPU branch appears below that turn and survives
an app-server restart. Select the GPU turn again and press `c` for another
independent answer. Press `m` on one answer and `d` on the other to compare.

Press `f` on the saved CPU answer to ask a short follow-up on its own fork
while the original GPU turn is still current and its checkpoint is available.
Press `g` to ask the GPU about a CPU answer. A GPU return can reread part of
the conversation and has its own charge. Check the receipt using `i`.
If a receipt is delayed, qtree retries the lookup. You can still read a
completed answer while its charge is unconfirmed. Press `i` on the new
branch to check again without submitting another paid question.

For an older GPU turn, press `f` to start a separate paid GPU branch there.
Check its automatic save with `i` before asking the CPU. Selecting an older
turn never silently reruns the GPU. A missing or changed parent stops a CPU
request. No CPU request buys a replacement GPU save.

The first `c` question on a terminal chat can take minutes. To do that work
ahead of time, press **Shift+P** on the latest saved GPU turn. Review the
maximum cost and wallet hold. Enter `y` to start the background job. Press
`i` to see its status, charge and current CPU memory. Use `c` on that same
GPU turn for each independent question.

Lowercase **p** prepares `/btw --cpu` in the original terminal. The saved
`c` branch has extra read-only permissions and environment instructions.
Both sets can coexist in CPU RAM. A changed directory, date or permission
profile may require new work. The receipt confirms how much was reused.
If you supply an existing socket for a slow worker, start that Qcodex server
with `--timeout 915` to allow for the first reply.

### Pick up a chat from another Surface

Run this on surface13-8 to open the tree that lives on surface16-1.

```bash
qtree on surface16-1 --root THREAD_UUID
```

The heading identifies the Surface running the app server. Keyboard input
and display go over SSH. The chat ID, project, account, receipt journal and
worker selection stay on the hosting Surface. Press **f** on an older answer
to continue it on a new branch. You can use **c** on a compatible GPU turn.
Press **w** to create a worktree on the hosting Surface. Add `--list` for a
read-only listing or `--socket /absolute/path` to use an existing socket on
that host. Opening the tree spends no CC.

The example configuration routes both directions between surface13-8 and
surface16-1 through surface16-2. Both SSH hops require working credentials
and known host keys. Use only trusted relays because they handle the
terminal session. The controller disables agent forwarding. If you already
have a private configuration, add the reverse relay there if needed.

### Give a task to a different Surface

Press **s** on one completed turn, choose a destination and a GPU, type the
new question and optionally supply the absolute path to an existing clone.
Review the selected text, then confirm with **y**. The receiving app server
starts a separate read-only Qcodex thread. A fresh text handoff needs a GPU
because the CPU service requires a compatible saved parent. Generation uses
the destination's WebOS account. A fresh thread can incur the full input
charge.

For example, from surface13-8 open the tree on surface16-1, then press
**s** to assign a question to surface16-2. Press **j** in that same tree
to check for the answer. To open the resulting conversation directly, run
`qtree on surface16-2 --root DESTINATION_THREAD_UUID`.

To preview the selected text from the source machine's command line, run

```bash
qtree send surface13-8 THREAD_UUID TURN_UUID --model qwen4-llm-60-gpu --prompt 'Extract the batch number.'
```

List additional turn IDs in chronological order for a multi-turn selection.
Review the text for sensitive information before adding `--send`. Include
`--repo PATH --task NAME` together to create `task/NAME` from the current
HEAD of the destination clone. The result includes the actual commit.
Worktree contents are never synchronized by this command. Use Git to
exchange commits separately.

The source records a job ID before connecting. If you lose the connection,
use these commands on the source or destination.

```bash
qtree jobs
qtree result JOB_ID
```

The list shows the last known state of up to 20 jobs. Retrieving a result
checks the exact saved turn and its receipt. It never sends a new prompt.
Add `--json` for scripts. Both hosts store job metadata in their local
`turns.sqlite` files. The app server keeps the text. Retrieving a reply
requires that the destination still has that thread.

With the journals intact, repeating an identical send looks up the existing
job. Changing the question, selected turns, destination, worker or worktree
creates a different job. Use `--send --new` only for a deliberate additional
paid run. Choose a new task name if you need another worktree. If a connection
failed before the receiver recorded a job, confirm its absence there before
starting again. The controller never merges or pushes a branch.

### Ask OpenAI to review a Qcodex result

Use a completed assignment ID from `qtree jobs`. Provide the reference
information the reviewer needs. For example, if the task was to identify
the repeated digit, first preview the review with

```bash
qtree review JOB_ID --expect 1 \
  --question 'Which digit occurs twice in [1,2,5,1]? Reply PASS if the answer is correct, otherwise FAIL.'
```

The controller retrieves the exact settled turn and checks its saved answer
digest. The optional `--expect` runs a local exact text comparison. A
mismatch stops before opening Codex. The preview prints the review prompt.
It contains your review question and the Qcodex reply. Check both for
sensitive content.

Add `--send` to start an ephemeral read-only OpenAI Codex review in a
temporary directory. Use `--model NAME` to choose a specific available
OpenAI model. The command does not include the original chat, worktree,
receipt or checkpoint in the review prompt. Each explicit review can use
your OpenAI allowance. Retry a review without generating the Qcodex answer
again. You need a signed-in Codex installation on the machine that runs
`qtree review`.

### Use another machine's CPU for this GPU chat

Requires Qcodex 0.174.8 and a WebOS account with checkpoint transfers enabled.
The chat stays on the original Surface. Only the model state is copied to the
selected machine. Get the thread ID from `/cache` in the GPU chat and
request a free quote in another terminal on the same Surface.

```bash
qcodex copy THREAD_UUID --to r730
```

The quote covers the full automatic text checkpoint from the latest GPU
turn. At 1 CC per MiB rounded up once, a 188.61 MiB checkpoint costs 189 CC.
Review the price and run the printed command with its confirmation and
`--max-cc` within five minutes. If the client disconnects, look up the
original receipt with `qcodex copy THREAD_UUID --status JOB_UUID`. A held
order is still waiting for verification. An existing copy costs zero to
keep using until it expires. The original stays in place.

```bash
qtree --root THREAD_UUID --cpu r730
```

Select the latest GPU turn. Press **i** to see both machines' disk and
memory status. Press **c** for a paid read-only CPU branch on r730.
**Shift+P** offers optional preparation of that branch's instructions.
A first branch can take minutes when the CPU must process those instructions.
Preparation moves this wait earlier and incurs a separate charge. For the
same preparation quote from the command line, run the following command.

```bash
qtree warm THREAD_UUID --branch --once --cpu r730
```

Without `--cpu`, **c** uses the GPU machine's local CPU. Lowercase **p**
continues to prepare local terminal side questions. A missing destination
copy never triggers a paid transfer. The current transfer supports GPU text
parents and CPU answers. It does not copy the app server, terminal history,
images, tool access, or project files. `/cache clear` includes verified
temporary LAN copies. If a worker is busy, check again after the turn.

For a checkpoint transfer cost preview, use `qtree quote llm-60 r730 --bytes 5829874588`. This shows the one-time LAN fee separately from inference. `qtree send` is a text handoff and does not transfer a model checkpoint.

See the [app-server protocol](https://learn.chatgpt.com/docs/app-server), [Git worktrees](https://git-scm.com/docs/git-worktree), [Qcodex commands](https://github.com/CC-David-CC/codex/blob/qcodex/worker-placement/qcodex/README.md) and [measured worker handoffs](https://github.com/CC-David-CC/WebOS/blob/webos/metered-inference/deploy/INFERENCE-PRICING.md).

## Check temporary storage

Run `qtree cache THREAD_UUID` to view a chat’s managed disk copies.
In Qcodex, use `/cache` for this chat or `/cache clear` for a confirmation
menu. Clearing keeps the transcript and named tips. A later reply can rebuild
from available history and may cost additional input CC. A working copy in
engine memory can still be reused. The llm-49, llm-60 and r730 GPUs report managed disk
copies for new requests. Disk storage currently has no daily charge.

Two separate lab commands give read-only estimates.

```bash
qtree storage --days 30
qtree locate r730 --worker cpu --fixture branch
```

The storage example counts one parent and ten children. Change the hypothetical
CC rates with `--parent-rate`, `--compact-rate` or `--full-rate`. The locator
checks verified copies of the 128K synthetic exercise by SSH. It checks peers
only on a local miss. Time estimates cover bytes on the wire only. Neither
command moves data, prepares a worker or spends CC.

## Ask a short CPU question about GPU work

Start on the GPU with thinking off. After the reply finishes, use `/cache` to
check that the GPU saved a copy. Try `/btw --cpu Repeat just the project code.`
in the same Qcodex conversation. The selected CPU must be on the same machine.
The worker verifies the saved tokens before it starts. A missing, cleared,
expired or mismatched checkpoint stops the request. Continue on the GPU to
create a fresh save. Each successful continuation has its own CC receipt.

In this deployment the CPU accepts short text continuations with greedy
decoding and at most 128 output tokens. Its new input and output together
must fit within 1,024 tokens for an ordinary continuation or 1,280 for a
read-only terminal fork. The whole request must fit within 321,024 tokens.
The worker preserves the side conversation instructions. These can add
hundreds of new tokens even for a one-line question. A high reuse percentage
alone does not predict a fast reply. The CPU returns text once decoding
finishes. Use a GPU for new chats, tool use, images, thinking and long answers.

### Prepare a terminal question or saved branch in advance

In Qcodex 0.174.5 or later, run `/cache` after the GPU answers. Copy the
thread ID into a second terminal. These commands show a free quote.

```bash
qcodex prepare-cpu THREAD_UUID
qtree warm THREAD_UUID --once
qtree warm THREAD_UUID --once --branch
```

The first two commands prepare for `/btw --cpu` when authorized. The third
prepares for `c` in qtree. Review the RAM price, disk price and wallet hold.
To proceed, run the
command printed with the quote. It pins the selected turn and includes
`--max-cc`. The hold must fit within the limit. Only the measured work is
charged. In `qtree`, pressing `p` and confirming with `y` starts one preparation
in the background. Press `i` for the last local preparation status. Then ask
`/btw --cpu` in the original terminal so the tool settings match.

For a saved branch, the quote covers up to 1,151 instruction tokens. The
service measures the actual prefix on a separate read-only fork, stops
before the question and generates zero model tokens. The client archives
that control fork after verifying the receipt. Real answers remain visible.
The preparation and each question have separate charges. A duplicate on
the same prepared worker costs zero. If interrupted, the job can still cost
CC for completed work. The watcher stops. Use `i` on the GPU parent to
check settlement before deciding whether to try again.

An optional watcher example for terminal chats follows. **This can spend CC.**

```bash
qtree warm THREAD_UUID --max-cc 5000 --count 2 --seconds 600 --max-input 10000
```

The watcher checks the current turn immediately, then checks for a new completed
turn every three seconds while idle. It starts up to two preparations within ten
minutes. It deducts each settled charge from the 5,000 CC budget before checking
the next hold. An in-flight job can finish later. Each run has a separate budget.
The default limits are 10,000 GPU tokens and 100,000 transcript characters.
A watcher skips the same turn for an hour by default (`--ttl` in seconds).
An explicit `p` confirmation can retry sooner, for example after a worker restart.
Use `--socket PATH` to read turns from a local app server. The watcher only runs when you start it.
Add `--branch` to use the same limits for saved branches. The two types of
preparation track their cooldowns separately.

A terminal preparation reuses the automatic GPU save on the same machine,
evaluates 790 side instruction tokens and generates no output. The first real
side question can also leave these instructions in RAM for siblings. A duplicate
already in the selected CPU worker’s RAM costs 0 CC. New turns, a worker restart,
eviction or clearing the GPU save can invalidate this reuse. Each actual question
still has its own CC charge. For the separate read-only app-server exercise,
`--fork-ready` sends a paid READY prompt without a CC limit. It uses different
instructions and cannot prepare a terminal chat.

The optional [CPU service](research/cpu/pcc_service.py) expects an authenticated
[WebOS gateway](https://github.com/CC-David-CC/WebOS/tree/webos/chat-cache/scripts/webos_inference),
a matching PCC model, tokenizer, chat template and compiled kernels.
[ManagedParent](research/cpu/managed.py) checks the current private catalog
and file identity before each RAM hit. [save_pool.py](research/cpu/save_pool.py)
provides a size-limited save path for older GPU workers without native eviction.
These files are for the inference hosts. The qtree installer only installs
the client.
