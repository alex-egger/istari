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
  busy and refusing work that will not fit in one. With `--build` each task is a
  change made in a worktree of its own, and the changes that pass are merged
  into one integration branch.
- **tui** drives one agent or a whole swarm from a terminal, over the same
  harness the other commands use.
- **tune** is the question set a fine-tune would be measured against: questions
  about this repository whose answers are checkable facts, with a key that says
  what a correct answer must cite, contain and avoid, and a linter that checks
  the keys against the checkout rather than against a copy.

Local is the default and needs no key. OpenAI and Anthropic run the same code
path and are tested against a fake that speaks both APIs. OpenAI has been run
end to end once through an OpenAI-compatible gateway; Anthropic has not been
run against the live API.

## What exists, and what does not

| exists | not yet |
|---|---|
| weight fetch, hardware fit, tool-calling gate, throughput and topology sweeps, ranking | long-running agents that finish long abstract tasks without drift |
| a run that fills its slot is summarised and carried into a new context, behind `--checkpoint` | |
| one ReAct agent over a local repository, with a deterministic validator | |
| a builder that changes a repository in its own worktree, checked against git and merged on a verdict | the Django app |
| a swarm of builders: a worktree per task, the passing changes merged into one branch that the suite runs against after every merge | |
| a scheduler that keeps four slots busy on one shared server | |
| a Textual TUI: styled steps, an answer pane that fills as the model writes, and a swarm table over one shared server | |
| a second sink for a screen: a clock while the model thinks, then its output as it arrives | |
| a timeout and retries on every request, so a hung server ends a run | |
| the hosted path against a fake OpenAI and Anthropic server: a refused key, a throttle, a stall, a dropped connection | |
| worktrees, an append-only journal, and a merge queue that never moves your branch | |
| opt-in trajectory capture for every front end, with secrets withheld and the withholding recorded | a training run: no SFT, DPO or GRPO has been done |
| a 78-question set about this repository, with deterministic answer keys and a linter for them | |
| an evaluation that scores a model on that set: trajectory checks, and a rubric judge for what a key cannot decide | |
| 744 tests passing (2 more, against the live providers, need `ISTARI_LIVE=1`), CI on 3.13, 3.14 and 3.15, ruff and ty clean | |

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
  tool_call: search({'pattern': 'artifact.*contract|contract.*artifact', 'path': '.'})
    -> search: {"ok":true,...,"matches":[{"path":"README.md","line":93,...
  tool_call: read_file({'path': 'src/istari/agent/schema.py'})
    -> read_file: {"ok":true,"path":"src/istari/agent/schema.py","size_bytes":3243,"truncated":...
  tool_call: read_file({'path': 'src/istari/agent/schema.py', 'offset': 2000})
    -> read_file: {"ok":true,...,"truncated":false,...
  tool_call: read_file({'path': 'README.md', 'offset': 90})
    -> read_file: {"ok":true,...}
  tool_call: read_file({'path': 'README.md', 'offset': 140})
    -> read_file: {"ok":true,...}
  tool_call: Artifact({'summary': 'The artifact contract is defined in src/istari/agent/schema.py by the Artifact class. It requires four fields: ...', 'files_touched': ['src/istari/agent/schema.py', 'README.md'], ...})

stopped: answered
  PASS  produced             structured artifact returned
  PASS  summary_nonempty     195 characters
  PASS  confidence_in_range  confidence=1.0
  PASS  files_exist          2 paths exist
  PASS  paths_inside_root    no path escapes
  PASS  cited_were_read      2 cited path(s) were read
verdict: PASS
```

`--steps` sets the tool-call budget and `--ctx-per-slot` the context per
slot; both defaults come from the measurements above. `--max-tokens` is what
one model call may produce, and a run holds that much of its slot back for its
report; `--temperature` is 0 unless you ask otherwise. `--timeout` bounds one
request (300s) and `--retries` the retries inside it (2), so a server that
stops answering ends the run as an error instead of hanging it; a timed-out
call is retried too, so the worst case is (retries + 1) x timeout.

`--stream` shows each model call while it happens: a clock that runs through
the prefill, then what the model produces as it arrives - the tool it is
calling, that call's arguments, and the report as it is written. On a terminal
the clock is rewritten in place; redirected to a file, each call gets one
notice line instead. The report is not printed again at the end, because you
have just watched it being written. Nothing else changes: the steps, the
verdict, the record and the trajectory are built from the same whole messages
as before.

`--checkpoint` lets a run that fills its slot go on. When what is left of the
slot would not hold the summary call's own output, the segment ends there: the
calls the model had just asked for are answered as not run, the harness asks
the model for a typed summary of what the segment established - each finding
with the path it came from, what is still open, what the agent was about to do
- and the next context starts with the task, byte for byte, followed by that
summary and the paths opened so far. The tool-call budget belongs to the run
and not to a context: a call spent in the first is still spent in the third. A
run gets at most three contexts; past that it is refused as it always was. A
boundary costs one model call and a short prefill. A model that cannot produce
the summary does not end the run: the harness carries what it knows - the
paths, the calls spent and left, the last result, the call the agent was about
to make - and says in the step and in the trajectory that the segment was
summarised without the model. Without the flag nothing changes.

The flag is off by default, and the measurement is why. On the eight-question
slice at 8192 with occ-4b, run against a copy of this repository that does not
hold the answer key, checkpointing did what it was built for - the context
budget refused 5 of 8 runs without it and none with it - and still did not earn
its place: the key pass rate went from 3/8 to 2/8, a run made 10.8 tool calls
against 10.0, and the slice took 1643 s against 1461 s. No question was
answered better and one was answered worse. Eight questions on one model is a
small sample and the difference is one task, so this is not evidence that
checkpointing hurts; it is the absence of evidence that it helps.

No one tool result may take more than a sixth of a slot. A read that does not
fit says how much it returned and where to continue, a range the run has
already seen comes back as a stub instead of the same bytes again, and a
listing or a search says when it was truncated.

A bare question is the `ask` command. The others are `chat` (the same loop,
repeatedly, against one running server), `tools` (what an agent is given for a
root, and what the builder adds) and `show` (the records earlier runs left
behind):

```
istari agent tools --root .
istari agent show --last 3
```

Every front end returns the same three exit codes, so a pipeline can act on
one: `0` the work was done and every verdict passed, `1` a verdict failed or a
branch did not integrate, `2` the run itself broke - a configuration error, a
transport failure, an exhausted context, a task the scheduler refused, a commit
or an integration that could not be made. `chat` and `swarm` return the worst
code of the runs they made.

## Run a swarm

```
istari swarm "Which module defines the artifact contract?" \
            "What does the merge queue do with a failed verdict?" --root .
```

One llama-server, started once with `--slots` slots, and a scheduler that keeps
that many agents in flight. A task is a prompt and a root; a runner turns it
into an outcome, so the scheduler knows nothing about agents and runs builders
as readily as investigators. A task whose prompt, charter and scratchpad cannot
fit a slot is refused before it runs rather than dying as a context overflow
halfway through, and one agent failing does not stop the others. Every task is
journalled: queued, started, and how it ended.

`--stream` gives each task its own labelled lines of what its model is
producing, because a swarm's agents interleave and one report cut by another
is unreadable.

With `--build` each task is a change rather than a question:

```
istari swarm --build "raise VALUE to 2 in a.py" "add a docstring to b.py" --root . \
    --target main --test-cmd "python3 -m pytest -q"
```

Every task then runs the builder in a worktree of its own - the sequence
`istari build` runs once, not a second copy of it - and a change that passes
its verdict is committed and merged into one integration branch as soon as it
is ready. `--target` is the branch every worktree and the integration branch
start from. `--test-cmd` runs in each worktree after its agent finishes, and
again in the integration worktree after every merge: a merge the suite fails is
taken back off the branch and reported as `tests_failed`, so the next change is
integrated onto a tree that passed. One suite runs at a time, because the other
agents are still generating and four suites at once would starve them.

A change that conflicts, or whose post-merge suite failed, keeps its worktree
and costs exit 1; a run that broke costs 2; the command returns the worst code
any task earned and names the integration branch once, at the end. Merging that
branch into the target stays your decision.

Worktrees are added and removed one at a time under a lock in the repository's
git directory, because git's own `worktree add` and `worktree remove` fail each
other when two run at once in one repository - and a swarm finishes one task
while another starts, which is exactly that.

## Drive it from a terminal

```
istari tui
```

A Textual app with two tabs over the same harness the commands drive, so the
server starts once and is shared. `ctrl+r` runs the swarm and `ctrl+q` leaves,
stopping the server.

**Agent** takes one question. A status line says which model is running, how
many calls it has made and how long it has been at it. Under it a live line
watches the model: a running clock until the first piece of a call arrives,
then the pieces themselves, repainted ten times a second and only when it
changed, so a model that writes faster than a reader follows costs nothing.
The steps are drawn one to a line in colour, each with what its tool call came
back with - a size, a count or the error - and a line is cut at the pane's edge
rather than wrapped, so a long result cannot turn the log into a column of
JSON. The answer pane shows the report's summary while the model is still
writing it, and the validated artifact when the run ends.

**Swarm** takes one task per line and runs them `--slots` at a time. Every task
has its row from the start and the row is updated in place as the task starts
and finishes, so a large swarm does not redraw its table for every event. Each
running task has its own live line, labelled `[task-1]`, because a swarm's
agents interleave and one report cut by another is unreadable.

## Change a repository

```
istari build "make tests/test_calc.py pass by changing src/calc.py" --root . \
    --test-cmd "python3 -m pytest -q"
```

The agent gets a git worktree of its own on a new branch, reads and writes files
there, and reports through a typed artifact. Then the harness decides:

- the artifact's `files_changed` is compared with what git actually sees, so a
  report that overstates or understates the diff fails;
- every path the diff touches that the target already had must be one the run
  opened. A listing shows a name and a search shows a line; neither is the
  file, and a new file has nothing to have been read;
- `--test-cmd`, if given, runs once in the worktree. The model never runs a
  command and never chooses one. What the commit will take is snapshotted
  before it runs and compared again afterwards, so a test that rewrites a file
  fails the verdict instead of putting content into the commit that nothing
  judged;
- only a passing verdict is committed, and only a committed branch is queued.

A real run on this machine, occ-4b against a two-file repository with a
failing test: it read the test, read the module, made one edit, re-read it, and
reported `files_changed: ["calc.py"]`. Every check passed, the harness
committed, and the queue integrated it into a scratch branch. `main` did not
move.

The worktree is cut from `--target`, which is also where the integration branch
starts, so a change is judged against the branch it will be merged onto and not
against whatever the checkout happens to be on.

The merge queue integrates into a scratch branch in its own worktree and prints
its name. Your checkout and `main` are never moved: merging the integration
branch stays your decision. A run that fails, or whose branch does not
integrate, leaves its worktree in place so you can read what the agent did; it
is removed only when the change was both committed and merged. Every run that
got as far as a worktree writes a build record, whatever happened next.

A single build merges one branch onto a fresh cut of the target and does not run
the suite a second time: the change was tested in its own worktree, cut from
that same branch. The integration branch is cut when the merge runs, so a
target that moved while the agent was working is integrated as it is then - the
merge is clean or it is not, but the tree it lands on is the target's, not the
one the tests ran in. `istari swarm --build` runs this same sequence once per
task against one integration branch, and there the suite does run after each
merge.

`--stream` shows the same running line here, with one limit: the arguments of
`write_file` and `edit_file` are never shown as they arrive. A step withholds
the content of a secrets file from the screen, and a piece that has been
printed cannot be withheld, so those calls appear by name and are shown whole,
redacted, once they are complete.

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
out of a training set. The model still sees those files; the record and the
terminal do not. Redaction happens where a message becomes a step, so the run
record, the screen and the trajectory all inherit it rather than each deciding
for itself.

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

## Measure a model on the question set

```
istari tune eval --root .
istari tune eval --root . --ids budget-default,no-database
istari tune score --trajectories bench-results/trajectories
```

`eval` runs the questions through the harness the other commands use -
one server, `--slots` agents in flight, trajectory capture on - and then
scores every run from what its trajectory says. `--ids` and `--limit` run a
slice, in file order, so a slice is the same slice on every run. `score` does
the second half alone, on trajectories already on disk: no agent, and no server
unless `--judge` asks for the rubric; it prints and writes nothing, and
`--record` appends the records. That is what makes an evaluation re-runnable
after the keys change, or with a different judge, without paying for the agent
again.

Four verdicts are kept apart, because they fail for different reasons:

| verdict | decided by | what it is about |
|---|---|---|
| validator | the harness, against the filesystem | the artifact is well formed and every cited path is a file that exists |
| key | `check_answer` | the answer cites, contains, avoids and abstains as the key says; an abstention cites a file the run opened or matched |
| trace | the trajectory, with no model | the run answered, cited only what it opened, listed or matched, and withheld nothing |
| rubric | a judge model | what none of the three can decide |

The trajectory checks also produce counts rather than verdicts: tool calls, tool
errors, distinct files read, whether the budget ran out, whether the answer
came from the fallback reporter, and how many times a run moved to a new
context. `eval` takes `--checkpoint` like the other front ends. A run that read a dotenv or a key file is
recognised here - `no_secret_touched` fails - which is how a training set
keeps it out.

The rubric asks one model four questions about a run, each scored 0 to 2 with a
line of evidence: did the summary answer the question, is every claim supported
by what the transcript shows was read, do the confidence and the risks match the
evidence, and did the agent stop once it could answer. The judge is shown the
question, the artifact and a compacted transcript, and never the key: a judge
that can see what the answer is measured against agrees with it. It defaults to
`qwen3.5-9b` on this machine, because a trajectory carries file contents and
nothing should leave it by default; `--judge-provider openai` sends the
transcript to a hosted model instead, and `--no-judge` skips it. A judge that
fails, or cannot be started, leaves the rubric empty and records why: it never
costs the run.

Each question leaves one line in `bench-results/eval-<provider>-<model>.jsonl`
with the four verdicts, the counts, the rubric and the path of the trajectory it
was scored from. The summary printed at the end is over the runs just measured:
pass rates for the key, the validator and each trajectory check, the rubric
means, the mean tool calls, how often the budget or the context ran out, how
many checkpoints were taken, how often the fallback reporter answered, and how
many runs a rejection sampler
would refuse - a run the validator, the key or a trajectory check failed is not
training data, whatever a judge thought of it.

## How the agent is built

- `langchain.agents.create_agent` with `system_prompt` set to our charter, so
  the prompt prefix is byte-identical on every step and stays in the server's
  prefix cache.
- `ToolStrategy(Artifact)`: the report is a tool call, so the answer arrives as
  a validated pydantic model instead of prose to be parsed.
- `InvestigationBudgetMiddleware`: the tool-call budget is enforced by the
  harness, not by hoping the model stops. The report call is never counted and
  never refused; a call past the budget is refused once, so the model gets a
  turn to report, and a second attempt ends the run. If the loop ends without a
  report, the agent asks for the artifact over the transcript it already has.
- `ContextBudgetMiddleware`: given a slot size, the run watches the token usage
  the model already reports, warns once when the slot is nearly full and
  refuses further tool calls at the reserve, so the report still fits.
- With `--checkpoint` a run is a sequence of contexts rather than one: a fresh
  agent per segment over the same call budget, the segment's transcript
  summarised in one typed model call, and the next segment started with the task
  and that summary. The steps stay the run's, so a path read in the first
  context is still the evidence for a report written in the third.
- A second sink, `on_token`, is given the model as it works: when a call
  starts, its output as it arrives, and when it is over. The notice comes from
  `awrap_model_call` rather than a `before_model` hook, so a watched run takes
  the same supersteps as an unwatched one, and the loop asks for
  `stream_mode=["values", "messages"]` only when a sink is given. Nothing a
  sink is shown is recorded. In this harness the answer is a tool call rather
  than prose, so the pieces are mostly fragments of a tool's arguments, and the
  piece that opens a call carries the tool's name.
- Tools are coroutines that close over the repository root. The root is never an
  argument the model can influence, every path is resolved and checked before it
  is opened, and errors come back as data so the model can correct itself. A
  search prunes the directories the repository does not treat as source before
  it walks, which is what keeps a whole-repository search in a tree with a
  virtualenv in it to milliseconds: resolving every path under `.venv` only to
  discard it took about 0.8 s a call.
- `validate_artifact` checks the cited paths against the filesystem and against
  the run's own steps: a path the report cites that no tool result proves was
  opened, listed or matched fails `cited_were_read`. Parsing is not validating.
- `BuildPipeline` is the sequence `istari build` and `istari swarm --build`
  share: worktree, run, snapshot, verdict, commit, integration, record. A swarm
  adds what several tasks share - one integration branch whose worktree outlives
  the task that opened it, and a semaphore that keeps one suite at a time - and
  differs in nothing else, so the two front ends cannot drift apart.

## Providers

`local` is the default. `openai` and `anthropic` read their keys from the
environment; `.env.example` lists every variable. A gitignored `.env.toml` at
the repo root is read at startup and maps `or_url` onto `OPENAI_BASE_URL` and
`personal` onto `OPENAI_API_KEY`, so an OpenAI-compatible gateway such as
OpenRouter needs no flags beyond `--provider openai --model <id>`, because a
gateway names its models with a namespace. `--base-url` points either provider
at an endpoint of your own. A variable already exported in your shell always
wins over the file, and no key is ever read from source.

A streamed call reports its token usage only when the request asks for it, so
the harness sets `stream_usage` for local and OpenAI; the field goes into a
request only when the response is a stream, so a call that does not stream is
unchanged. A gateway that refuses the `stream_options` field gets one retry
without it, and every later call in that run goes without it too. An endpoint
that ignores the field leaves the context budget measuring the transcript
instead, and a decision taken on that number says so in its note.

## Tests

```
uv run pytest -q
uv run ruff check src tests
uv run ty check src tests
```

`ty` type-checks against Python 3.13, the oldest version this package supports,
so the result does not depend on which interpreter happens to be active.

The tests mirror the packages: the test for `src/istari/<package>/<module>.py`
is `tests/<package>/test_<module>.py`, and the fakes, the recorded responses and
the helpers they share are in `tests/support/`. `tests/test_layout.py` checks
the layout, so a test filed under the wrong package fails the suite.

The benchmark suite runs against a fake llama-server whose timings are known, so
it asserts the harness reports what the server did rather than what the client
hoped for. The agent suite runs the real loop, tools and validator against a
scripted model. The front ends run against a fake harness, so the TUI is tested
without a model, a server or a terminal, and the timeout and retry tests run
against the fake llama-server over a real socket. The TUI's tests pin what its
panes cost as well as what they show: a task's row is added once, a step is cut
rather than wrapped, and a live line keeps only the end of a long output. The trajectory suite runs the
real loop against a scripted model and reads the file back, including the runs
that die or are cancelled; the question-set suite lints the shipped set against
this repository, so a key that goes stale fails here rather than in a measurement.
The evaluation suite runs the real loop, scheduler and trajectory writer against
scripted agent and judge models, so `tune eval` and `tune score` are exercised end
to end without a server. The hosted suite runs the real loop against a fake that
speaks both hosted APIs over a real socket, and checks the fake's replies against
a response recorded from a real endpoint, including one that refuses
`stream_options`. The streaming tests run the real loop against a scripted
model that yields chunks and against a sink that is slow, and they pin that a
run with a sink and a run without one leave the same steps, artifact and
trajectory. The checkpoint tests pin that a boundary is journalled where it
happened, that a budget spent in one context is still spent in the next, and
that a call a segment ended before it ran is neither a result nor a call the
budget was asked for. The builder-swarm tests run the real pipeline, scheduler
and git against scripted models: two changes on different files integrate, two
on one file conflict, a post-merge suite failure takes the merge back, a broken
run does not stop the others, a task refused by the scheduler leaves no branch
behind, a branch merged by another task's drain is reported to the task
that queued it, a drain that breaks leaves nothing for a later one to merge,
and a merge that cannot be judged stops the queue. `ISTARI_LIVE=1` asks one
question of
each real provider, against a scratch repository rather than this checkout; the
model is named by `OPENAI_MODEL` or `ANTHROPIC_MODEL`.

## Known limits

- The Django app is not built.
- A builder swarm has been run against scripted models and real git, not against
  a live model. Four builders on one 4-slot server have not been run, the
  scratchpad a builder needs under load is unmeasured, and the suite timeout is
  the single builder's 600 s. The scheduler's sizing measurement is for
  investigators.
- A swarm is only as good as the disjointness of its tasks: two tasks that touch
  one file conflict, and nothing plans them so they do not overlap. A conflicted
  task is reported and its worktree kept, not retried on the new integration
  head.
- The TUI shows steps and the model's output as the harness reports them, and
  leaving abandons a run that is still in flight. While a report is being
  written the answer pane shows its summary only; the files, risks and
  confidence arrive with the artifact.
- A builder agent may change any file in its worktree. The charter, the diff
  check, the read-before-write check and the test command are the only limits
  on it.
- Agent, build and swarm records are gitignored: they contain file contents
  from the run. They are written to `bench-results/`, or `$ISTARI_RESULTS_DIR`.
  Trajectories are gitignored for the same reason and written to
  `bench-results/trajectories/`, or `$ISTARI_TRAJECTORY_DIR`.
- Trajectory redaction is by path, not by pattern: a secret the model copies out
  of a redacted file and into its own summary is still in the trajectory.
- The question set covers this repository only, and 78 questions is a small
  yardstick. It is the thing a later training step is measured against, not a
  benchmark in its own right.
- The rubric is a model's opinion, not a measurement: the judge is shown a
  transcript whose tool results are cut to 800 characters, judges one run at a
  time, and can be wrong. The reasons are in the records; the means are a signal.
- Evaluation records are gitignored like the other run records: they carry the
  answer an agent gave and the path of the machine it ran on.
- A long task will exhaust the slot. Without `--checkpoint` the run is refused
  further reads and stops as `context_exhausted` when the report does not fit
  either; with it, a run gets three contexts and is then refused as before.
  Nothing trims a transcript inside a context; raise `--ctx-per-slot` for
  longer work.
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
