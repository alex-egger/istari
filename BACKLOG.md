# Backlog

Not commitments. Each entry says what would have to be true for it to be worth
building, so it can be dropped without argument when that stops being true.

## vLLM as a second serving backend

Worth measuring against llama.cpp on the same workload, because it is a
different engine with different scheduling - not a different flag on the same
one. Three things make it more than a `--backend` switch:

- **The sweep's axes are llama.cpp's.** `slots`, `threads` and
  `ctx_per_slot` are `-np`, `-t` and `-c`. vLLM schedules continuously
  with a maximum number of sequences instead of a fixed slot count, so the grid
  has to be re-derived rather than re-pointed. Check the current flag names
  when this is picked up; do not trust the mapping above from memory.
- **The weights are GGUF.** vLLM can load GGUF, but its mainstream path is HF
  safetensors with AWQ/GPTQ quantisation. Whether our Q4_K_M files load and
  behave the same is a question for `bench fetch`, `fit` and the memory
  model to answer by measurement.
- **This machine has no discrete GPU.** A comparison here would be vLLM's CPU
  path against llama.cpp's CPU path: worth knowing, not the comparison that
  decides anything. Confirm the state of vLLM's CPU backend before planning
  around it.

The deliverable would be a second server-lifecycle adapter plus a report that
ranks engines on one workload - not a second benchmark.

## Mesa as an offline simulator for swarm policy

[Mesa](https://mesa.readthedocs.io/) is an Apache-2.0 agent-based modelling
framework in Python: a model, agent classes, built-in agent management, data
collectors, batch runs over parameter values and a browser visualisation. PyPI's
current release is 3.5.4; the development docs are already a 4.0 line, so check
the API of whichever version this picks up rather than trusting a note here.

The reason it looks right for this repository: every swarm policy question is
answered today by running real agents on this machine. Slots, budget, admission
estimate, retries - each answer costs minutes of prefill, so the policies nobody
measured are the policies nobody tried. A Mesa model whose agents are *simulated*
investigators (a prompt, a growing transcript, a per-step cost, a budget, a
context limit) would rank policies in seconds, and its collectors could emit the
same cell shape `bench-results` already uses.

What would have to be true before it earns a place:

- **The simulation is calibrated, not assumed.** The trajectories written by
  `--trajectory` are the calibration data: measured step latencies, token growth
  and budget exhaustion per run. A simulator that has not been checked against
  them is a guess with a nice API.
- **Mesa's model fits the scheduler's.** The scheduler is a queue with a fixed
  slot count, not a spatial grid. The parts worth using are the model loop, the
  agent sets and the batch/analysis half; the rest should be left alone.
- **It stays off the agent path.** This is a branch experiment. Nothing in the
  loop, the harness or the front ends needs a simulation framework as a
  dependency.

The deliverable would be a branch with one calibrated model and a report ranking
two or three policies against a measured run - not a dependency in `main`.

## Already deferred

- **A swarm of builders.** The scheduler runs investigators. A task that
  acquires a worktree, runs the builder in it and submits the branch to the
  merge queue is the piece that turns the two halves into one swarm.
- **Long runs.** The journal is in. The context strategy is not: a run past
  roughly six reads still ends `context_exhausted`. Checkpoint-restart (write
  a compact evidence summary, restart with the same charter plus that summary)
  is the shape that does not invalidate the prefix cache.
- **Django app.** Needs a database decision: SQLAlchemy 2.1 async, or Django's
  ORM if it becomes the only writer.
- **Hosted providers have never been exercised against the live APIs.** A fake
  OpenAI/Anthropic HTTP server would close most of that gap without keys.
- **No licence, no v0.1.0 tag.**
- **Measurement fixes.** The throttle flag misfires on a model's first cell; the
  memory model is off at the extremes.
- **The budget is tight in a swarm.** A live run of four investigators on occ-4b
  spent 927s of agent time inside 317s of wall clock, and two of the four spent
  their six-call budget and were rescued by the fallback reporter at one extra
  model call each. Whether the default should rise with concurrency is a
  measurement, not a guess.
