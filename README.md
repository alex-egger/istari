# istari

Local-first ReAct agents on llama.cpp, with a benchmark that measures the
machine they run on. v0.1.

Two pieces that constrain each other:

- **bench** measures what this machine can serve: which weights fit, which
  models actually call tools, how throughput scales with slots, threads and
  concurrency, and whether one wide server beats several narrow ones.
- **agent** is a langchain ReAct loop that runs on the configuration those
  measurements justify. It reads a repository, reports through a typed
  artifact, and has that artifact checked by a validator that does not trust
  the model. It never writes, runs commands, or touches the network.

Local is the default and needs no key. OpenAI and Anthropic are wired to the
same code path, but they have not been exercised against the live APIs from
this repo.

## What exists, and what does not

| exists | not yet |
|---|---|
| weight fetch, hardware fit, tool-calling gate, throughput and topology sweeps, ranking | the swarm: scheduler, worktrees, merge queue (contracts only) |
| one ReAct agent over a local repository, with a deterministic validator | long-running agents that survive a growing transcript |
| 144 tests, CI on 3.13 and 3.14, ruff clean | the textual TUI and the Django app |

## Install

```
uv sync
```

Python 3.13+, and a recent llama.cpp build on PATH: the harness starts
`llama-server` with `--metrics`, `--no-webui` and `-ctk/-ctv`, and
`istari bench raw` needs `llama-bench`. Weights are not downloaded
implicitly - run `istari bench fetch` first. They go to `weights/`, or
`$ISTARI_WEIGHTS_DIR`.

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
slot; both defaults come from the measurements above.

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
environment; copy `.env.example` to `.env`. `.env` is gitignored, and no key
is ever read from source.

## Tests

```
uv run pytest -q
```

The benchmark suite runs against a fake llama-server whose timings are known, so
it asserts the harness reports what the server did rather than what the client
hoped for. The agent suite runs the real loop, tools and validator against a
scripted model.

## Known limits

- The swarm, the TUI and the Django app are not built.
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
drift, git worktrees for N-agent concurrency, psutil-driven scaling to N local
agents, and two front ends - a textual TUI and a Django app.
