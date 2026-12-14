# Plan: the four features the audit ranked

Features 8, 2, 1 and 3 are built, and so is the pass over the TUI and the
harness's hot paths that was inserted between them and the rest; feature 1 is
opt-in, for the reason its status gives. Each section says what existed when it
was planned (with file:line), what would be built, the decisions that change
the outcome, the tests, and what would count as done - followed by a status
line once it has been built. Sizes are working estimates on this machine, not
commitments.

## Order

| order | feature | why here | size | status |
|---|---|---|---|---|
| 1 | 8 - a fake OpenAI/Anthropic server | smallest; it is what makes the streaming work testable against hosted shapes, and the only way to drop "never exercised" without spending a key | 1-2 days | built |
| 2 | 2 - token streaming and liveness | small; its hosted tests need 8 | 2 days | built |
| 3 | 1 - a context strategy for long runs | medium; needs a measured slice before it can default on | 3-5 days, plus the slice | built, opt-in |
| 4 | 3 - a builder swarm | largest; it starts by extracting the pipeline the single builder already runs | 1-2 weeks | built |

The order has changed since: a pass over the TUI and the harness's hot paths
came next, before 1 and 3. It is done; what it measured and changed is under
"The TUI and harness pass" below.

Features 1 and 3 do not depend on the first two. 3 can start while a
measurement slice for 1 runs: it is mostly git and scheduling code that no
model sees.

## Decisions for you

Each has a recommendation; none blocks the start.

1. **Checkpointing by default (feature 1).** Off behind `--checkpoint` until
   a slice shows the key pass rate does not fall; then on. Recommended: off
   first. The alternative, on immediately, changes what every run does on a
   measurement nobody has made yet. Measured: the key pass rate fell from 3/8
   to 2/8 and the slice took 12% longer, so it stays off (Feature 1, Status).
2. **Conflict policy (feature 3).** Report the conflict, keep the worktree,
   exit 1, carry on with the other tasks. Recommended for the first slice.
   Alternatives: stop the swarm at the first conflict, or retry the task once
   on the new integration head (a follow-up, not the first slice). Built as
   recommended.
3. **Post-merge tests (feature 3).** After each merge, in the integration
   worktree; a failure resets the integration branch to the commit before that
   merge and marks the branch `tests_failed`. Recommended. The alternative,
   once after all merges, is cheaper and a failure then names no culprit. Built
   as recommended.
4. **A live smoke test (feature 8).** An opt-in `ISTARI_LIVE=1` test that runs
   one small question through each hosted provider with the credentials in
   `.env.toml`, against a scratch repository rather than this checkout.
   Recommended: yes, opt-in and skipped by default. A hosted run sends
   whatever the agent reads to that provider, and it costs tokens.

## Feature 8 - a fake OpenAI and Anthropic server

**Why.** The README says OpenAI and Anthropic "have not been exercised against
the live APIs from this repo" (README.md:31-33), and every test of the hosted
path stops at `build_model` (tests/test_provider.py). The hosted path differs
from the local one in ways a scripted model cannot show: the request the
langchain client builds, the response shape it parses, how usage is reported
(which the context budget depends on), and the error taxonomy.

**What exists.**

- `build_model` (src/istari/agent/provider.py:80-108) builds `ChatOpenAI`
  with `base_url` when one is set and `ChatAnthropic` without one.
  `ChatAnthropic` takes `base_url` as an alias of `anthropic_api_url`
  (checked against langchain-anthropic 1.9.0), so this is one argument.
- `resolve_config` (provider.py:48-77) already lets `--base-url` through for
  Anthropic; it reads `OPENAI_BASE_URL` only for OpenAI, and
  src/istari/envfile.py:25-29 maps `or_url` and `personal` onto it.
- tests/fake_llama.py is the template: an in-process `ThreadingHTTPServer`
  on a real socket, scripted responses, every request recorded.
  tests/test_provider.py:97-149 already checks timeout and retries against it.

**What to build.**

1. `build_model` passes `base_url` to `ChatAnthropic` when one is set.
   One line, and a test that the client's base URL is the one given.
2. tests/fake_hosted.py: one server, two endpoints.
   - OpenAI `POST /v1/chat/completions`: plain and SSE; `Authorization:
     Bearer` checked (401 without); the request recorded whole (tools,
     `tool_choice`, `temperature`, `max_tokens`, `stream`,
     `stream_options`).
   - Anthropic `POST /v1/messages`: `x-api-key` and `anthropic-version`
     checked; a body with a top-level `system`, `tools[].input_schema` and
     a required `max_tokens`; content blocks (`text`, `tool_use`),
     `stop_reason`, `usage`; the event stream for streaming.
   - Faults, chosen per test: 401, 429, 500, a tool call whose arguments are
     not JSON, a stream cut mid-response, a response that never arrives.
3. tests/test_hosted.py, against the real loop (`run_agent`), not a scripted
   model:
   - tool call, result, report, verdict, for each provider: the request the
     harness sends is one the API accepts, and the report comes back as a
     typed artifact;
   - usage reaches `usage_metadata.input_tokens`, so the context budget
     refuses at the reserve (src/istari/agent/budget.py:155-160);
   - a 401 ends the run as `error` (exit 2), a 429 is retried
     `max_retries` times, a cut stream is an error rather than a hang, and
     malformed tool arguments do not crash the run;
   - the front end: `istari agent --provider openai --base-url
     http://127.0.0.1:PORT/v1` reaches a verdict and writes a record, with no
     key and no network;
   - streaming with and without usage; feature 2's tests land here.
4. Fidelity. A fake drifts from the real API, so two guards: the fake's
   response shapes are copied from real responses recorded once through the
   credentials in `.env.toml` (keys and repository content stripped) and
   replayed as fixtures; and the opt-in live test in decision 4.
5. README: "have not been exercised against the live APIs" becomes "exercised
   against a fake that replays recorded responses; `ISTARI_LIVE=1` runs one
   live question per provider".

**Not in scope.** The Responses and Assistants APIs, embeddings, files; rate
limit windows beyond status codes.

**Done when.** `pytest tests/test_hosted.py` passes with no key and no
network, and `ISTARI_LIVE=1 pytest tests/test_hosted.py -k live` has passed
once against the real providers - which would be the first time the hosted
path has run end to end.

**Status.** Built. `pytest tests/test_hosted.py` passes with no key and no
network, and the fake's OpenAI replies are checked against a plain and a
streamed response recorded from a real gateway. `ISTARI_LIVE=1` has passed
once against OpenAI through that gateway (openai/gpt-4o-mini, plain and
watched). Anthropic has no key on this machine, so its shapes come from the
installed client and it has not been run against the live API.

## Feature 2 - token streaming through a second sink

**Why.** The audit's reason: "a 20-second cold prefill stops looking like a
hang in the TUI and in `ask`". Streaming alone does not do that, and this
plan does not pretend it does: no token exists during a prefill, and the first
one arrives after it. What makes the wait legible is a signal that a model
call has started and how long it has been running.

**What exists.**

- The loop consumes `agent.astream(..., stream_mode="values")`
  (src/istari/agent/react.py:323): whole states, one per superstep. Steps are
  derived from the messages each state adds and handed to one sink,
  `on_step` (react.py:76, 346).
- langgraph 1.3.2 takes a list of modes and then yields `(mode, data)`;
  `"messages"` emits chat-model output token by token with metadata. That is
  the mechanism. Whether the assembled final message is identical to the
  non-streamed one is the first question for a spike.
- The model is built without streaming options (provider.py:80-108).
  `ChatOpenAI.stream_usage` is unset by default, so a streamed call may carry
  no usage - and the context budget is silent when usage is missing
  (budget.py:155-160).
- In this harness the answer is a tool call, not prose: the report is the
  `Artifact` tool call. The tokens a user would see are mostly tool-call
  arguments, so a sink that showed only text would look empty.

**What to build.**

1. A second sink type next to `StepSink`: `on_token` on `run_loop`,
   `run_agent`, `run_build`, `Harness.ask`, `Harness.swarm` (per task id,
   src/istari/harness.py:47-50, 76-91, 123-199) and on `HarnessLike`. The
   journal, the trajectory, the steps and the verdict are untouched: tokens
   are for a screen, never for a record.
2. The loop asks for `stream_mode=["values", "messages"]` only when a token
   sink is given. Without one the loop is what it is now, byte for byte.
3. A model-call notice from a `before_model` hook - "calling the model", with
   a running clock. In `ask` and in the TUI this is what replaces the silence
   of a prefill; streaming then shows the report as it is written.
4. Usage under streaming: `stream_usage=True` for local and OpenAI, which
   define the field. For an OpenAI-compatible gateway that rejects
   `stream_options`, fall back to `estimate_tokens` over the rendered
   transcript so the budget still bounds the run, and record that the number
   was an estimate. Feature 8's fake is what tests both paths.
5. Front ends: the TUI uses the sink always and writes tokens into a live
   line above its step log (src/istari/tui/app.py:86-90, 163-164); `ask`,
   `chat`, `swarm` and `build` take `--stream`, print tokens as they
   arrive and leave out the answer line they would otherwise print.

**Decisions inside.**

- A token sink that raises ends the run as `error`, exactly as a step sink
  does today. A display failure is still a failure of the caller.
- Tool-call arguments stream as they arrive, and the sink is told the tool's
  name with the first chunk, so it can show "calling read_file" before the
  arguments exist.

**Tests.** A scripted model that streams chunks. A run with a token sink and
one without produce the same steps, artifact and trajectory entries. A slow
sink slows the run instead of dropping tokens. A stream without usage leaves
the budget working on the estimate. The fake hosted server covers the SSE
shapes.

**Risks.** The assembled message differing from the non-streamed one (tool
call ids, usage): the spike answers this before anything is built on it.
Volume is small here - tens of tokens a second - so no batching is needed.

**Not in scope.** Cancelling a run from the TUI (the audit's feature 6),
tokens in trajectories, the bench client (it already streams).

**Done when.** With `--stream`, `ask` shows a running "calling the model"
line through the prefill and the report as it is written, and a run's record
and trajectory are the same with and without it.

**Status.** Built. One streamed hosted run through the front end ended
`answered` with a PASS verdict on all six findings, six model calls each
announced, and usage reported on every call. Two things differ from the plan:
the notice is emitted from `awrap_model_call` rather than a `before_model`
hook, so a watched run takes the same supersteps as an unwatched one, and a
`CallFinished` event was added so a front end can end its line without waiting
for a step.

## The TUI and harness pass

**Why.** The TUI looked slow and read poorly, and the harness's own hot paths
had never been measured. This was not one of the four features; it was inserted
because 1 and 3 both run longer and wider than anything before them.

**What was measured.** The loop's own CPU is small: a seven-call scripted run
through `run_agent` takes a median 35.4 ms, 48.8 ms with a token sink, and the
fixed costs of a run are `repo_tools` 4.70 ms and `build_loop_agent` 4.10 ms.
What was not small: a whole-repository `search` took 822-850 ms a call, because
the tree holds 19,624 paths, 18,455 of them under `.venv`, and every one was
resolved only to be discarded; and the swarm table cleared and re-added every
row on each event, 12,324 rows to show 78.

**Status.** Done. A search now prunes the skip list during the walk, and the
same three patterns measure 8-23 ms. The swarm table adds each row once and
updates cells in place: for 78 tasks the table callbacks cost 1.7-2.0 ms
against 88-99 ms before, and the row adds are 78. The panes were redrawn in
`src/istari/tui/render.py`: a status line, styled one-line steps with what each
tool call came back with (a derived `outcome` on `ToolResultStep`, made from
the whole payload), an answer pane that shows the report's summary while it is
written, a labelled live line per swarm task, and lines cut at the pane's edge
rather than wrapped. A step costs the agent pane about 0.056 ms against 0.047
ms before, and a token piece 0.7 µs against 0.4 µs: the colour, the result line
and the live draft are what that buys. A widget is still only touched when
what it shows has changed.

## Feature 1 - a context strategy for long runs

**Why.** A run that reads wide fills an 8192-token slot, is then refused
further reads so that it can report, and ends `context_exhausted` (exit 2)
when the report does not fit either. In the live run made while this was
planned, the seventh model call arrived at 7,041 input tokens of 8,192: six
tool results were enough. The audit measured three of eight runs in a slice
exhausting the slot.

**What exists.**

- `ContextBudgetMiddleware` (budget.py:132-184) watches
  `usage_metadata.input_tokens` after each call: one warning when 0-800
  tokens remain, refusals at the reserve (`max_tokens`, a sixth of the slot,
  256 of slack).
- A run is one `create_agent` invocation (react.py:303-360). The fallback
  reporter re-sends the transcript (react.py:254), now repaired to answer a
  tool call the run never ran (react.py:231).
- `InvestigationBudgetMiddleware` counts per instance, and one instance is
  built per agent (react.py:171-198).
- Grounding is computed from the run's steps, not from the transcript
  (src/istari/agent/grounding.py:83-125).
- The trajectory keeps every message untruncated
  (src/istari/agent/trajectory.py:107-125) and its readers select entries by
  type (src/istari/tune/trace.py:84-101), so a new entry type is ignored
  until something asks for it.
- langchain 1.5.3 ships `SummarizationMiddleware` and
  `ContextEditingMiddleware`. Both edit the message list in place, which
  changes every token after the charter and so loses the prefix cache. The
  audit's shape does not.

**Shape: checkpoint-restart.** A run becomes a sequence of segments. Each
segment is a fresh `create_agent` with the same charter, tools and schemas,
and it starts with the task as its first message, so the prompt up to the end
of the task is byte-identical and stays in the server's cache (README.md:84:
a ~3,000-token prompt costs ~20 s cold and 0.2-0.5 s cached). A segment ends
when the budget says the slot is nearly full; the harness writes a compact
evidence summary in one model call; the next segment starts with the task and
that summary.

1. **Trigger.** A checkpoint line in `ContextBudgetMiddleware`, above the
   refusal line. When what remains is at or below what the summary call needs
   (its output cap plus slack), the middleware ends the segment with
   `jump_to: "end"` instead of refusing a call. The harness decides, not the
   model.
2. **Summary.** One model call over the segment's transcript, typed like the
   report: findings with the path each came from, open questions, and what the
   agent was about to do. The harness adds what it knows without asking: the
   paths opened so far, the calls spent, the calls left. The paths matter.
   After the restart the model no longer sees the reads, but the run's steps
   still prove them, and the model has to know which paths it may cite.
3. **The summary call has to fit.** Its input is the transcript that filled
   the slot, so the checkpoint line must leave room for its output. If it
   fails or overflows anyway, the harness falls back to a deterministic
   skeleton (paths opened, calls made, last result) and records that the
   segment was summarised without the model. The call reads the segment
   through `_answerable` (react.py:231), so a segment cut between a tool
   call and its result is still a conversation a model will accept.
4. **Budgets across segments.** One `InvestigationBudgetMiddleware` instance
   shared by every segment, since its counts live in the instance; a fresh
   `ContextBudgetMiddleware` per segment; the recursion backstop
   (react.py:211) recomputed per segment from the calls that remain. A test
   pins the first: a budget spent in segment 1 is still spent in segment 2.
5. **Bounds.** At most three segments per run; beyond that the run behaves as
   it does now. The report comes from whichever segment can produce it, and
   the fallback reporter runs on the last segment only.
6. **Records.** The steps get a `LimitStep` at each boundary ("checkpoint:
   segment 2, 3 paths carried"). The trajectory gets a `checkpoint` entry
   (segment, summary, tokens before and after) in the `TrajectoryEntry` union
   (trajectory.py:152-155), which existing readers ignore by type and
   `tune trace` then counts. Grounding is unaffected, because it is computed
   from steps.

**The honest part.** A checkpoint costs one extra model call and a short
prefill, and a small model summarising badly can lose the detail the answer
needed. The measurement is therefore part of the feature, not a follow-up:
the same slice, with and without `--checkpoint`, at 8192 - exhaustion rate
(should fall to zero), tool calls per run, wall clock, and the key pass rate
(must not fall). The audit's own note applies: at 8192 the failures were
tool-budget failures as much as slot failures, so the read tools' caps matter
as much as this does.

**Decisions inside.**

- The model writes the summary; a deterministic compactor cannot. A digest
  can list what was opened but not what was in it. The skeleton covers the
  case where the model cannot.
- Opt-in first, default after the slice (decision 1).

**Tests.** A scripted run that would overflow: the checkpoint line ends
segment 1, the summary call happens, segment 2 reports, the artifact cites a
path read in segment 1 and `cited_were_read` passes. The budget carries
across segments. A summary call that raises falls back to the skeleton and
the run still reports. The no-checkpoint path is unchanged.

**Risks.** The shared middleware instance assumes `create_agent` uses the
objects it is given rather than copying them; the test that spends budget in
one segment and finds it still spent in the next is the check. Rebuilding the
agent per segment costs a graph compile, which is small beside a model call.

**Not in scope.** Resuming a run from disk, a vector store of evidence,
trimming inside a segment.

**Done when.** The slice shows no exhausted runs with checkpointing on, the
key pass rate is not lower, and the extra cost is reported in calls and
seconds per run.

**Status.** Built and measured; opt-in. The slice is the eight questions the
audit used, at 8192 with occ-4b, eight steps, four slots and no judge, run
against a copy of this repository that does not hold the answer key, once
without the flag and once with it. Exhaustion did what the plan expected: the
context budget refused 5 of 8 runs without checkpointing and none with it, and
no run ended with its context exhausted either way. The key pass rate did not
hold: 3/8 without, 2/8 with. No question was answered better with the flag and
one was answered worse (answer-truncation, which reported trace.py's 200 rather
than react.py's 2000). The cost was 10.8 tool calls a run against 10.0, 1643 s
against 1461 s for the slice, and six of the eight runs took a checkpoint. The
validator passed 8/8 and every run answered in both arms, so what fails is
citation and budget - mostly not citing `src/istari/agent/react.py` - which is
the audit's own note: at 8192 the tool budget runs out before the slot does.
The "done when" was not met, because the key pass rate is lower, so decision 1
keeps the flag off. One task is the whole difference on eight questions, so
this says the slice does not show a gain rather than that checkpointing costs
one; a larger slice, another model or another slot size could say otherwise.

## Feature 3 - a builder swarm

**Why.** The README's table calls it the largest gap (README.md:40): the
scheduler runs investigators only, and nothing re-runs the tests after a
merge (README.md:378-379).

**What exists.**

- `Scheduler` is runner-agnostic (src/istari/swarm/scheduler.py:55-86,
  97-227): a task is an id, a prompt and a root, and a runner turns one into
  an `Outcome`. It refuses a task whose prompt, charter, schemas and
  scratchpad cannot fit a slot (scheduler.py:118-128).
- `Harness.swarm` wires the investigator runner (harness.py:138-199), and
  src/istari/swarm/cli.py:46-82 prints, writes records and returns the worst
  exit code.
- The single builder is a linear pipeline in src/istari/builder/cli.py:119-268:
  check the target, acquire a worktree from it, run, snapshot the diff,
  validate against the run's steps, re-check the snapshot after the tests,
  commit, integrate, release or keep the worktree, write a record, return
  0/1/2.
- `MergeQueue` (src/istari/swarm/merge.py:60-119) merges queued branches one
  at a time into a scratch branch cut from the target, in a worktree it
  removes afterwards. Its states are queued, merged, rejected, conflict and
  failed (merge.py:34).

**What to build.**

1. **Extract the pipeline, once.** Move the sequence in `builder/cli.py` into
   a `BuildPipeline` (new src/istari/builder/pipeline.py) that owns the pool,
   the queue, the journal and the records, with `run_task(task)` and
   `finish()`. The single-builder command becomes a thin wrapper with the
   same flags, output and exit codes, and the existing command tests are the
   contract it has to keep. A second copy of this sequence would be a second
   set of bugs.
2. **The builder runner.** Per task: a unique agent name
   (`builder-<task id>-<stamp>`), a worktree from `--target`
   (src/istari/swarm/worktrees.py:38-60), `run_build` against the shared
   model, the snapshot and the validation with that task's steps
   (src/istari/builder/validate.py:110), the commit, then `queue.submit`. The
   scheduler's `Outcome` stays two-state; a task's exit code is computed
   from its record as the single builder computes it, and the command returns
   the worst.
3. **One integration branch per swarm.** The queue is created once with an
   explicit `integration` name, and its worktree is kept between drains and
   removed in `finish()`. Today `_drain` creates and removes a worktree per
   drain and names the branch to the second (merge.py:89-98), so two drains
   in one second collide - which a swarm would hit. Drain under the queue's
   lock as each task submits, so a branch is integrated as soon as it is
   ready.
4. **Post-merge tests.** After each merge, run `--test-cmd` in the
   integration worktree. Pass: the branch is `merged` and its worktree is
   released. Fail: a new state `tests_failed`, the integration branch is
   reset to the commit before that merge so the next merge builds on a tested
   tree, and that branch's worktree is kept.
5. **Conflict policy** (decision 2): `conflict`, worktree kept, exit 1, the
   queue carries on.
6. **Admission for builders.** The scheduler's estimate needs the builder's
   numbers: its charter, the five tool schemas and `ChangeArtifact` measured
   the way `DEFAULT_SCHEMA_TOKENS` is (scheduler.py:42-49), and a scratchpad
   sized for writes, which are larger than reads.
7. **The test command under load.** The single builder stops the server
   before the tests run so they do not compete with a 6 GB model
   (builder/cli.py:182-183). A swarm cannot: other agents are still
   generating. One test command at a time behind a semaphore, a timeout that
   is explicit, and a measurement of how long the suite takes while the
   server is busy before choosing the default.
8. **Records.** One `BuildRecord` per task, as today, plus the swarm
   journal; the integration branch's name printed once at the end.

**Tests.** Real git, scripted models per task. Two tasks on different files
both integrate and both worktrees are released. Two tasks on one file: the
second conflicts and is kept. A post-merge test failure resets the
integration branch and marks `tests_failed`. One broken run does not stop the
others. A duplicate task id and a task too large for a slot are refused
before anything is created. Two tasks finishing in the same second do not
collide.

**Risks.** Conflicts are the normal case when two tasks touch one file, and
nothing here plans tasks so they do not overlap: the swarm is only as good as
the disjointness of its tasks, which is a planning problem this does not
solve. `changed_paths` reports a rename as the new name alone (git's rename
detection), so the grounding check would not see the path that went away -
irrelevant while the builder has no tool that moves or deletes a file, and
something to fix before it gets one.

**Not in scope.** A planner that partitions work, retrying a conflicted task
on the new integration head, a TUI pane, per-task test commands (one command
for the whole swarm).

**Done when.** `istari swarm --build "task one" "task two" --root . --target
main --test-cmd "..."` runs both builders on one server, integrates what
passes into one scratch branch that has passed the tests, keeps what did
not, writes a record per task, and returns the worst code.

**Status.** Built. The command above runs each task as the single builder's
pipeline in a worktree of its own against one server, integrates each passing
change as it finishes into one integration branch that is kept across drains,
runs the suite after every merge, keeps the worktree of anything that did not
land, writes a `BuildRecord` per task and returns the worst code any task
earned. The single-builder command is now a thin wrapper over the same
pipeline, and its existing tests are the contract it kept. What differs from
the plan:

- The agent name is `builder-<task id>-<stamp>-<run id>`. The plan's
  `builder-<task id>-<stamp>` collides for two swarms started in the same
  second, and a run id is what the merge queue already used for its own branch
  names.
- The integration branch is not named explicitly. The queue's generated name
  (`istari/integrate-<target>-<stamp>-<run id>`) is unique per run and is what
  a single build already reports; a name passed in is still honoured.
- The pipeline prints nothing unless a caller gives it somewhere to print: the
  single build hands it stdout and stderr, a swarm one line at a time labelled
  by task. The journal is keyed by task id, so the scheduler's entries and a
  build's entries line up under one key.
- `integrate` remembers what each branch earned. A drain takes every branch
  queued by then, so the caller that queued a branch is not always the one
  whose drain merged it; without this the second of two tasks finishing
  together was told its change was still queued when it had been merged. The
  first two-task test found it.
- A branch already queued is not queued twice, so retrying an integration the
  queue stopped short of cannot make it merge the branch again.
- Every `git worktree add` and `git worktree remove` the harness runs goes
  through one repository lock (`istari-worktrees.lock`). git's worktree
  commands scan and rewrite `.git/worktrees`, and two at once in one repository
  make each other fail: 7 spurious failures in 150 rounds of eight concurrent
  add/remove pairs, and a swarm finishes one task while another starts. The
  lock is separate from the merge lock, so a merge or a suite in the
  integration worktree never keeps a task waiting for its worktree.
- An independent review of the diff found three ways a record could disagree
  with the branch, and all three are fixed. `integrate`'s answer is now final:
  a branch it reports as queued, or one whose drain broke before it got there,
  is taken out of the queue rather than merged by a later task's drain. A
  branch is judged after it leaves the drain, so a suite runner or a `git reset`
  that breaks records it as failed and stops the queue - the integration branch
  then holds a change nobody judged, and every further merge into it is refused
  with the reason. A persistent queue left mid-merge by an abort that failed is
  refused the same way. And cleanup is best effort: a worktree that will not go
  is left for a person to remove rather than discarding what the drain earned.

Not done from the plan: the scratchpad in item 6 - a builder is admitted with
the scheduler's default 4096 tokens rather than one sized for writes, because
what a builder needs under load has not been measured - and the measurement in
item 7: how long a suite takes while four agents are generating is still
unmeasured, and the timeout is the single builder's 600 s. Nothing in "Not in
scope" was built.

## What has not been checked

- Anthropic has not been run against the live API: there is no key on this
  machine. What the fake checks about its request and response shapes comes
  from the installed client (anthropic 2.20.0), not from a live call.
- The streaming spike is answered: a streamed reply assembles the same tool
  call as a plain one for both providers, and the gateway reported usage under
  streaming. Anthropic's streamed usage was checked against the fake only.
- How well a 4B model summarises was measured once, on eight questions
  (Feature 1, Status): it did not raise the key pass rate there. A larger
  slice, another model or another slot size could say otherwise.
- The TUI's timings come from a headless run against a scripted harness on this
  machine. They have not been taken on a terminal with a live model, where the
  model's pace, not the pane, sets the rate.
- Four builders on one 4-slot server have not been run. The scheduler's
  measurement is for investigators, and the builder swarm has been run against
  scripted models and real git rather than against a live model.
