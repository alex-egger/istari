# istari

Local agents that run on your own machine, with a benchmark that decides what
that machine can actually serve. v0.1.

I built it so the configuration comes from measurements instead of defaults:
which weights fit, how many slots a server should have, how much context a step
needs, and what a model does when a read does not fit.

Six commands, and the measurements that constrain them:

- **bench** measures what this machine can serve: which weights fit, which
  models actually call tools, how throughput scales with slots, threads and
  concurrency, and whether one wide server beats several narrow ones.
- **agent** is a langchain ReAct loop that runs on the configuration those
  measurements justify. It reads a repository, reports through a typed
  artifact, and has that artifact checked by a validator that does not trust
  the model. It never writes, runs commands, or touches the network.
- **build** is the same loop with a charter that permits change. It works in a
  git worktree of its own, and its account of what it changed is checked
  against what git sees before anything is committed or merged.
- **swarm** runs several tasks at once on one shared server, keeping every slot
  busy and refusing work that will not fit in one.
- **tui** drives one agent or a whole swarm from a terminal, over the same
  harness the other commands use.
- **tune** is the question set a fine-tune would be measured against: questions
  about this repository whose answers are checkable facts, with a key that says
  what a correct answer must cite, contain and avoid, and a linter that checks
  the keys against the checkout rather than against a copy.

Local is the default and needs no key. OpenAI and Anthropic are wired to the
same code path, but they have not been exercised against the live APIs from
this repo.

## What exists, and what does not

| exists | not yet |
|---|---|
| weight fetch, hardware fit, tool-calling gate, throughput and topology sweeps, ranking | long-running agents that survive a growing transcript |
| one ReAct agent over a local repository, with a deterministic validator | a swarm of builders: a worktree per task, merged on a verdict |
| a builder that changes a repository in its own worktree, checked against git and merged on a verdict | the Django app |
| a scheduler that keeps four slots busy on one shared server | a re-run of the tests after each merge |
| a Textual TUI: an agent pane and a swarm pane over one shared server | |
| a timeout and retries on every request, so a hung server ends a run | |
| worktrees, an append-only journal, and a merge queue that never moves your branch | |
| opt-in trajectory capture for every front end, with secrets withheld and the withholding recorded | a training run: no SFT, DPO or GRPO has been done |
| a 78-question set about this repository, with deterministic answer keys and a linter for them | a judge for the answers a key cannot decide |
| 377 tests, CI on 3.13, 3.14 and 3.15, ruff and ty clean | |

## Install

```
uv sync
```

Python 3.13+, and a recent llama.cpp build on PATH: the harness starts
`llama-server` with `--metrics`, `--no-webui` and `-ctk/-ctv`, and
`istari bench raw` needs `llama-bench`. Weights are not downloaded
implicitly - run `istari bench fetch` first. They go to `weights/`, or
`$ISTARI_WEIGHTS_DIR`; `weights/manifest.json` records what was fetched and is
committed. Bench cells and run records go to `bench-results/`, or
`$ISTARI_RESULTS_DIR`.

## Measure

```
istari bench fetch --set lean
istari bench fit
istari bench verify --model occ-4b --slots 4
istari bench bench --model occ-4b --slots 4 --concurrency 1,2,4 \
    --threads 12 --ctx-per-slot 4096 --requests 4 --repeats 1 --warmup 1
istari bench scale --model occ-4b --topology "1x4,2x2,4x1,2x2@12" --concurrency 4
istari bench report
```

Four results from this machine (Ryzen AI 9 HX 370, 12 physical cores, 62.6 GB
RAM, no discrete GPU) set the defaults:

| measured | consequence |
|---|---|
| 24 threads is ~13x slower than 12 (19.5 -> 1.48 tok/s) | threads default to physical cores |
| one 4-slot server beats 2x2 and 4x1 by 2-3x at equal load | a swarm is one wide instance |
| a ~3,000-token prompt costs ~20s cold, 0.2-0.5s cached | the charter is byte-identical on every step |
| six 8 KB reads overflow an 8192-token slot | a read defaults to 2 KB |

`istari bench report` ranks occ-4b as the fastest usable model here, at 40.0
out tok/s. Raw cells are in `bench-results/`, with paths relative to the repo.

## Run an agent

```
istari agent "Which module defines the artifact contract?" --root .
```

It starts its own llama-server unless you pass `--base-url`, prints each step
as it happens, and ends with a verdict. A real run on this machine:

```
  tool_call: search({'pattern': 'class.*Artifact'})
    -> search: {"ok":true,...,"path":"src/istari/agent/schema.py","line":17,...}
  tool_call: read_file({'path': 'src/istari/agent/schema.py'})
    -> read_file: {"ok":true,...}
  tool_call: Artifact({'summary': 'The Artifact contract is defined in ...', ...})

stopped: answered
  PASS  produced             structured artifact returned
  PASS  summary_nonempty     173 characters
  PASS  confidence_in_range  confidence=1.0
  PASS  files_exist          1 paths exist
  PASS  paths_inside_root    no path escapes
verdict: PASS
```

`--steps` sets the tool-call budget and `--ctx-per-slot` the context per
slot; both defaults come from the measurements above. `--timeout` bounds one
request (300s) and `--retries` the retries inside it (2), so a server that
stops answering ends the run as an error instead of hanging it; a timed-out
call is retried too, so the worst case is (retries + 1) x timeout.

A bare question is the `ask` command. The others are `chat` (the same loop,
repeatedly, against one running server), `tools` (what an agent is given for a
root, and what the builder adds) and `show` (the records earlier runs left
behind):

```
istari agent tools --root .
istari agent show --last 3
```

## Run a swarm

```
istari swarm "Which module defines the artifact contract?" \
            "What does the merge queue do with a failed verdict?" --root .
```

One llama-server, started once with `--slots` slots, and a scheduler that keeps
that many agents in flight. A task is a prompt and a root; a runner turns it
into an outcome, so the queue knows nothing about agents and the same scheduler
can run builders later. A task whose prompt, charter and scratchpad cannot fit
a slot is refused before it runs rather than dying as a context overflow
halfway through, and one agent failing does not stop the others. Every task is
journalled: queued, started, and how it ended.

## Drive it from a terminal

```
istari tui
```

A Textual app with two tabs over the same harness the commands drive, so the
server starts once and is shared. **Agent** takes one question and shows every
step, the answer and the verdict. **Swarm** takes one task per line, runs them
`--slots` at a time, and fills a table as each one starts and finishes.
`ctrl+r` runs the swarm and `ctrl+q` leaves, stopping the server.

## Change a repository

```
istari build "make tests/test_calc.py pass by changing src/calc.py" --root . \
    --test-cmd "python3 -m pytest -q"
```

The agent gets a git worktree of its own on a new branch, reads and writes files
there, and reports through a typed artifact. Then the harness decides:

- the artifact's `files_changed` is compared with what git actually sees, so a
  report that overstates or understates the diff fails;
- `--test-cmd`, if given, runs once in the worktree. The model never runs a
  command and never chooses one;
- only a passing verdict is committed, and only a committed branch is queued.

A real run on this machine, occ-4b against a two-file repository with a
failing test: it read the test, read the module, made one edit, re-read it, and
reported `files_changed: ["calc.py"]`. All eight checks passed, the harness
committed, and the queue integrated it into a scratch branch. `main` did not
move.

The merge queue integrates into a scratch branch in its own worktree and prints
its name. Your checkout and `main` are never moved: merging the integration
branch stays your decision. A run that fails leaves its worktree in place so you
can read what the agent did.

## Keep what a run did

A run record is a verdict with the evidence trimmed: tool results are cut to 500
characters and the transcript is dropped. That is the right shape for a results
file and the wrong shape for anything that wants to learn from a run, so
`--trajectory` writes a second file beside it:

```
istari agent "Which module defines the artifact contract?" --root . --trajectory
```

One JSONL file per run, under `bench-results/trajectories/` or
`$ISTARI_TRAJECTORY_DIR`: the charter and the tool schemas the model was shown,
every message the loop saw with nothing truncated, how the run ended, and the
verdict that judged it. It is append-only and fsynced per entry, so a run that
dies still leaves the steps before it died, and a cancelled run gets its end
entry written on the way out. `agent`, `build`, `swarm` and `tui` all take the
flag; a front end that is not given it writes exactly the bytes it wrote before.

A trajectory keeps whole tool results, so it is a copy of whatever the agent
read. That is why it is opt-in, gitignored and redacted: content read from a
dotenv, a private key or a `.pem`/`.key`/`.p12`/`.pfx` file is replaced with a
placeholder, search hits inside one are dropped, and values written into one are
withheld from the tool call that carried them. What was withheld is recorded
rather than silent - the entry lists the paths, and the end of the run lists
every path it touched - so a run that touched secrets can be recognised and kept
out of a training set. The model still sees those files; only the record is
withheld.

## The question set

```
istari tune tasks
istari tune tasks --check --root .
```

78 questions about this repository whose answers are facts a reader can check:
what the default tool-call budget is, which directories a search skips, why the
charter is byte-identical on every step - and four whose answer is that there is
no such thing, which is the only way to measure a model that invents one.

Each question carries a key: the paths an answer must cite, the strings it must
contain, alternatives it must match one of, strings it must avoid, and whether it
has to say there is none. `check_answer` judges an artifact against a key without
reading a file or calling a model, so the same answer scores the same on every
machine. `--check` runs the other half and lints every key against the checkout,
so a key that names a file this repository no longer has, or requires a string no
cited file contains, fails before anything is measured with it. Matching folds
case, underscores and whitespace and matches whole words: an identifier may be
written the way a sentence writes it, while `8` is still not satisfied by `8192`.

## How the agent is built

- `langchain.agents.create_agent` with `system_prompt` set to our charter, so
  the prompt prefix is byte-identical on every step and stays in the server's
  prefix cache.
- `ToolStrategy(Artifact)`: the report is a tool call, so the answer arrives as
  a validated pydantic model instead of prose to be parsed.
- `ToolCallLimitMiddleware(exit_behavior="end")`: the tool-call budget is
  enforced by the harness, not by hoping the model stops. If the loop ends
  without a report, the agent asks for the artifact over the transcript it
  already has.
- Tools are coroutines that close over the repository root. The root is never an
  argument the model can influence, every path is resolved and checked before it
  is opened, and errors come back as data so the model can correct itself.
- `validate_artifact` checks the cited paths against the filesystem. Parsing is
  not validating.

## Providers

`local` is the default. `openai` and `anthropic` read their keys from the
environment; `.env.example` lists every variable. A gitignored `.env.toml` at
the repo root is read at startup and maps `or_url` onto `OPENAI_BASE_URL` and
`personal` onto `OPENAI_API_KEY`, so an OpenAI-compatible gateway such as
OpenRouter needs no flags. A variable already exported in your shell always
wins over the file, and no key is ever read from source.

## Tests

```
uv run pytest -q
uv run ruff check src tests
uv run ty check src tests
```

`ty` type-checks against Python 3.13, the oldest version this package supports,
so the result does not depend on which interpreter happens to be active.

The benchmark suite runs against a fake llama-server whose timings are known, so
it asserts the harness reports what the server did rather than what the client
hoped for. The agent suite runs the real loop, tools and validator against a
scripted model. The front ends run against a fake harness, so the TUI is tested
without a model, a server or a terminal, and the timeout and retry tests run
against the fake llama-server over a real socket. The trajectory suite runs the
real loop against a scripted model and reads the file back, including the runs
that die or are cancelled; the question-set suite lints the shipped set against
this repository, so a key that goes stale fails here rather than in a measurement.

## Known limits

- The Django app is not built, and the scheduler runs investigators only: a
  swarm of builders, one worktree per task, is the next slice.
- The TUI shows steps as the harness reports them. It does not stream tokens,
  and leaving abandons a run that is still in flight.
- Nothing re-runs the tests after a merge, so two changes that each pass can
  still fail together. `--test-cmd` checks the agent's worktree, not the result.
- A builder agent may change any file in its worktree. The charter, the diff
  check and the test command are the only limits on it.
- Agent, build and swarm records are gitignored: they contain file contents
  from the run. They are written to `bench-results/`, or `$ISTARI_RESULTS_DIR`.
  Trajectories are gitignored for the same reason and written to
  `bench-results/trajectories/`, or `$ISTARI_TRAJECTORY_DIR`.
- Trajectory redaction is by path, not by pattern: a secret the model copies out
  of a redacted file and into its own summary is still in the trajectory.
- The question set covers this repository only, and 78 questions is a small
  yardstick. It is the thing a later training step is measured against, not a
  benchmark in its own right.
- A long task will exhaust the slot. The run stops as `context_exhausted`
  instead of failing obscurely, but nothing trims or summarises the transcript
  yet; raise `--ctx-per-slot` for longer work.
- Absolute throughput is noisy: occ-4b at one 4-slot server and concurrency 4
  has measured between 31.8 and 40.0 tok/s across runs.
- The throttle flag misfires on the first cell of a model, because boost decay
  outlasts the settle window.
- The memory model is off at the extremes: a 35B MoE was over-predicted by 7 GB.
- lfm2.5 reasons unconditionally, so its throughput row measures reasoning
  tokens, not an artifact.
- Everything here was measured on one CPU-only machine.

## Roadmap

From the original brief: agent swarm architecture, deterministic validation of
agent tasks (done), long-running agents that finish long abstract tasks without
drift, git worktrees for N-agent concurrency (done), psutil-driven scaling to N
local agents, and two front ends - a textual TUI (done) and a Django app.

Deferred items, each with what would make it worth building: [BACKLOG.md](BACKLOG.md).
