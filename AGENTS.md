# AGENTS.md

This file guides coding agents in this repository. `CLAUDE.md` is a symlink to it.

The project studies token-efficiency reward shaping in agentic GRPO: E0 (base
model), E1 (task reward), E2 (relative successful-response length cost, weight
0.1) and a matched placebo, on five MiniWoB families with three seeds each. The
policy is a tool-calling model (Qwen3-1.7B) trained against live OpenEnv
environments through TRL's `environment_factory` and rewarded by the environment,
not by grading an answer string. `README.md` maps seeds and configs to run folders.

## The study is complete

All 60 runs are finished and evaluated. The repository is kept as the record of
the thesis.

- Do not start, continue, repeat or overwrite a run without the user's explicit go.
- `pipeline/training/`, `pipeline/eval/`, `pipeline/domains/` and the plans in
  `docs/plans/` are hashed in the launch records of the runs. Leave them
  byte-identical unless a verified bug has to be fixed.
- `pipeline/runs/` is not in git. The analysis scripts of the thesis read it: the
  study runs, the screening runs, every `costs.jsonl`, the review labels and
  `thesis-backup-20261203T235030Z-cross-family-ops/restore-check/tokenizer.json`.
  Do not move or delete anything there without checking those scripts.
- Decision 0025 fixes every run, checkpoint evaluation included, at 4,096
  trajectory tokens (tool feedback counts), 4,096 prompt tokens, 8,192 context
  and 8 turns. `test_campaign_budgets.py` guards these limits.

## This is scientific work, so a regression is the worst outcome

Every number under `pipeline/runs/` cost GPU hours and is cited in a thesis. A
silent behaviour change does not merely break a feature: it invalidates results
that were already collected, and it does so quietly.

- **Verify the assumption before writing code against it.** Read the function,
  the config key, the installed version.
- **Know what the change touches.** Grep every caller before editing a shared
  function.
- **Run the checks.** `./.claude/check.sh` is CPU-only and takes seconds. A change
  to training or eval semantics also needs a test that fails without it.
- **Never change a measurement silently.** Token counting, the correctness
  threshold, the seed mapping, budget accounting, metric definitions: changing any
  of these makes new runs incomparable with old ones. If the change is right
  anyway, say so and name the results it invalidates.
- **A smoke test is not a validation.** It proves the code runs, not that it
  measures the intended quantity.
- **Working code is enough.** Change code only to fix an actual, verified bug.

## Git workflow

Work on `master`, without branches or worktrees. Commit only when asked.

## Checks

```bash
# the whole gate, the same script CI runs:
# ruff format --check, ruff check, mypy, the pytest suite, the setup harness
./.claude/check.sh

# .venv-test is pinned separately - requirements.lock.txt is +cu130 and Linux-only
uv venv .venv-test --python 3.12.6
uv pip install --python .venv-test/bin/python -r requirements-test.lock.txt
```

## Environment Setup

```bash
./setup.sh
```

Creates `.venv` via `uv` on Python 3.12.3 and installs `requirements.lock.txt`,
which is the only install source - every version is pinned, nothing floats. It
then pins the OpenEnv clone at `/workspace/OpenEnv` to the commit in
`pipeline/OPENENV_COMMIT` and installs its core editable with `--no-deps`, and
installs browsergym's two non-pip artifacts: playwright's chromium and the pinned
`miniwob-plusplus` clone whose HTML MiniWoB serves from. Hardware target: NVIDIA
L4 (24 GB) or RTX 4090, CUDA 13.0, Linux; `--torch-backend=cu130` matches the
`+cu130` wheels in the lock.

Upgrading is a deliberate act, never a side effect of re-running setup: change the
version, install, verify against a real env reset, and re-freeze the lock in the
same commit (the regen command, and why it must not redirect straight into the
lockfile, are in the lockfile header). Moving the OpenEnv clone means editing
`pipeline/OPENENV_COMMIT`; a `git pull` in the clone alone gets reverted by the
next setup and refused at the next launch.

The pin is enforced where it matters rather than only at setup:
`EnvServerProcess.start()` refuses to launch against a clone that is not at
`pipeline/OPENENV_COMMIT`, and each phase writes `runs/<exp>/env_stamp.json`
recording the clone HEAD plus the versions of the packages a run's numbers depend
on. `runs/<exp>/` therefore says which stack produced it.

The `openenv` core is installed **editable from that clone**, not from PyPI as
`openenv-core`. Both ship the same `openenv` import name, so installing both lets
whichever shadows the other decide the version - and a skew fails at runtime, not
import time: the repo's env clients pass `metadata=` to `StepResult`, which older
cores reject with a `TypeError` on the first `reset()`. After updating the clone,
re-verify the envs with a real reset, never with an import.

## Running the pipeline (`pipeline/`)

Full docs in `pipeline/README.md`. Run from `pipeline/`:

```bash
python -m eval.runner --config configs/e0.yaml --base-model
python -m training.train --config configs/e1.yaml --observe-groups --eval
python -m training.train --config configs/e2.yaml --observe-groups --eval
```

Results on disk are protected by three refusals: `training.train` refuses to
clobber an existing `runs/<experiment_id>/` (pass `--overwrite`, or change
`experiment_id`), a `--smoke` eval refuses to write over a real
`eval_report.json`, and `--base-model` refuses to write into a directory holding a
trained checkpoint. Give a throwaway run its own `experiment_id` rather than
working around any of them.

### Experiment geometry: one knob differs, never two

Every arm of a comparison runs `batch_size: 4`, `n_rollouts: 8` and the same
`max_steps`. Fixing only one of the three rebuilds the confound: an arm that saw
more prompts, or more optimizer updates, than its baseline is not a reward
ablation. Only the studied reward component may differ between arms (enabled, dose or
placebo assignment); all other reward settings must match,
and the diff of their frozen `runs/<exp>/config.yaml` files is what proves it -
check that diff, not the config you intended to write. The reasoning behind the
value 4, and why it is not a memory knob, is in
`docs/decisions/0001-batch-size-4-everywhere.md`.

**Write the geometry keys out, do not lean on the defaults.** Freezing copies the
config verbatim - it does not resolve defaults - so a key no config states is
absent from every frozen copy, and the diff above then proves nothing about it. It
reads as "equal" when it is really "unrecorded".

### Batch runner

`training.batch` queues many configs through training and eval as subprocesses
(one fresh Python process per phase, so GPU memory is released cleanly between
runs). Built for unattended ablation and seed sweeps on a single GPU.

```bash
python -m training.batch configs/e1.yaml configs/e2.yaml --train --eval
```

Phase flags `--train` and `--eval` are independent and combinable; default when
neither is given is `--train --eval`. Other flags: `--seeds A B C` (replicate
each config across seeds, each into its own `<exp>-s<seed>` run dir), `--smoke`,
`--vllm`, `--force` (re-run even if outputs exist; passes `--overwrite` to train),
`--retries N`. Skip predicates are content-aware and resume-friendly: a
non-smoke `checkpoint-final/` skips train and a real `eval_report.json` skips
eval, so a re-run after a crash picks up where it stopped. Per-phase logs land at
`runs/<exp>/batch_{train,eval}.log`; an end-of-batch summary is written to
`runs/batch_summary_<timestamp>.md`.

## Architecture

### Domains

A domain wraps one OpenEnv environment. `EnvDomain` (`domains/env_base.py`) is the
interface: `make_env_factory` (a zero-arg callable that builds one env adapter
against the server `base_url`), `build_seed_dataset` (rows of `{prompt, seed}`,
one distinct question per seed), `episode_messages` (the eval prompt for a
question), `episode_reward` / `is_correct` (read the env score), and
`server_module` (the `python -m ...` server entry point the runner launches).

`build_domain(config)` (`domains/__init__.py`) maps `training.env` to a domain and
imports it lazily, so one environment's dependencies never block another. Two exist:
`reasoning_gym` (the reward-science domain, task families such as
`polynomial_equations`) and `browsergym` (the E1/E2/E3 domain, MiniWoB).

Each config seed owns a disjoint block of the seed-to-question mapping (question
seed = `config_seed * SEED_BLOCK + offset`, `SEED_BLOCK = 1_000_000` in
`training/config_schema.py`). Validation
rejects an eval `seed_offset` large enough to cross into the next seed's block.

### Agentic training loop

`training.mode: agentic` (the only supported mode) with `training.env: <domain>`
trains against a live OpenEnv server. The model is driven through its native
tool-calling template and rewarded by the environment. The walkthrough below uses
`reasoning_gym`; the other domains differ only in their adapter and server module.

- **Server lifecycle (runner-owned).** `EnvServerProcess` (`training/env_server.py`)
  launches the OpenEnv env as a local HTTP server subprocess (no Docker:
  `python -m reasoning_gym_env.server.app`), waits for the port, and stops it after
  training. The server code lives in a clone of `meta-pytorch/OpenEnv` at
  `training.env_server.repo_path` (default `/workspace/OpenEnv/envs`). One server
  serves every rollout-slot client; `MAX_CONCURRENT_ENVS` is sized to
  `batch_size * n_rollouts`.
- **Env-factory adapter.** `ReasoningGymEnvAdapter` (`domains/reasoning_gym/adapter.py`)
  wraps the OpenEnv sync client. TRL's `GRPOTrainer(environment_factory=...)` builds
  one adapter per rollout slot, calls `reset(**row)` (its return is appended to the
  prompt), and exposes every other public method as a tool. The adapter's public
  surface is exactly `{reset, answer}`, so the model sees one tool, `answer(answer:
  str)`; the tool docstring needs a Google-style `Args:` block (transformers builds
  the tool JSON schema from it). The adapter stores the env score on `self.reward`.
- **Dataset.** `build_seed_dataset` returns `{prompt, seed}` rows; each seed is a
  distinct, deterministic reasoning_gym question. TRL repeats each row
  `num_generations` times to form a GRPO group.
- **Rewards.** `EnvReward` reads `[e.reward for e in kwargs["environments"]]`.
  The efficiency rewards are the other live signals; `CosineLengthReward` takes
  correctness from `environments` (env reward >= `CORRECT_REWARD_THRESHOLD`,
  0.5 - reasoning_gym scorers are graded and hand partial credit to
  near-misses) instead of an answer column.

Validated end to end on an L4 (24 GB) with `Qwen/Qwen3-1.7B` + vLLM colocate: the
model calls the tool, env reward flows into the composer, and the LoRA saves.

### Reward Registry

Rewards are wired via `REWARD_REGISTRY` in `pipeline/training/rewards/__init__.py`.
Each entry maps a config key (under `rewards:`) to `(default_enabled,
default_weight, builder)`. Four exist: `env_reward` (task success),
`successful_length` (the relative cost of E2, with optional linear form),
`token_length` (cosine length, not used in the study), and `non_termination` (E3,
not studied).
All default off; configs enable what they study. Adding a reward requires both a builder + registry entry and the matching
key in `_KNOWN_REWARD_KEYS` (`pipeline/training/config_schema.py`), or validation
rejects it. `train.build_reward_components` iterates the registry, so there are no
per-reward branches in `train.py`.

`NonTerminationPenalty` is the E3 signal: -1 for an episode whose env never
reported `done`, 0 otherwise, so a config's `weight` is the penalty coefficient
lambda of `R_task - lambda * C_target`. The sign lives in the component so every
registry weight stays positive. It is binary, so `advantage_weighted` z-scores it
to zero in any prompt-group where all rollouts terminate - run the lambda sweep
under `naive_sum`; `warn_inert_scalars` warns otherwise.

`SuccessfulLengthPenalty` is the E2 reward. For each prompt group it
returns zero on failures and negative sigmoid-standardized length on successes,
using only successful peers and a one-token population-SD floor. The composer
adds task reward and weights this component by the declared dose. See decisions
0021/0022 for the formula, equal-length cases and weight grid. It requires `naive_sum` / `scale_rewards: none`.

`CosineLengthReward` (Wu/Yeo 2025) is retained for historical experiments: correct
completions are rewarded more when shorter, wrong completions penalized less when
longer, making wrong-and-short the most-penalized cell. The reward is non-linear
in length and gated by correctness, so it survives per-group z-scoring with real
structure.

Length is measured by `model_token_count` (`training/rewards/utils.py`) over every
assistant message, summing `content`, `reasoning_content` and serialized tool-call
arguments, and skipping the tool messages TRL interleaves. Both halves of that are
load-bearing and both were once wrong. Dropping `reasoning_content` measured 18
tokens of a 1024-token completion, because transformers puts the think block there
on any assistant message carrying a tool call. Preferring `len(completion_ids)`
branched on whether a tool message had been interleaved, which happens exactly when
the model called a tool, so the ruler itself became a proxy for correctness.
`tests/test_cosine_length_ids.py` and `tests/test_model_token_count.py` hold both
closed. Any change to how a completion is counted is a change to the experiment.

### Reward Composition

Components are combined via a composer selected by `rewards.compose_method`:

- **`advantage_weighted`** (default) - `AdvantageWeightedComposer`
  (`pipeline/training/rewards/compose.py`). Per-prompt-group z-scoring of each
  component's raw rewards before the weighted sum (DIET 3.2): raw variance differs
  across components, so a naive sum lets a high-variance signal dominate regardless
  of weight. A component with zero within-group variance contributes 0, by design.
- **`naive_sum`** - `NaiveSumComposer`. Plain weighted sum, no normalisation. The
  ablation baseline that isolates the advantage-weighting effect.

**Scale-invariance.** Because `advantage_weighted` z-scores each component per
prompt-group, it is invariant to any global positive scalar inside a component's
raw reward: a knob that multiplies every rollout in the group does nothing (a
negative scalar flips the sign, zero silences it). The live levers are the
component `weight`, the per-completion signal shape, and switching to `naive_sum`.
`build_reward_components` calls `warn_inert_scalars` and warns when a knob is inert
as configured; treat that warning as a sweep that will produce a flat line.

**Adding any component changes how much gradient the arm gets.** Under
`advantage_weighted` a prompt-group with zero within-group reward variance yields
zero advantage, so it trains on nothing. On a near-saturated task the env reward is
constant across a group most of the time, while a length reward varies whenever the
rollouts differ in length. The contrast that produces
is "reward plus more gradient", not the reward alone. Check
`frac_reward_zero_std` in both arms' training logs before reading any pair, and say
so in the write-up when they differ.

### Agentic Evaluation

`eval.runner` dispatches to `run_agentic_eval` (`pipeline/eval/agentic_eval.py`):
it loads the trained LoRA, launches the env server, runs N held-out episodes
(inside the run's own seed block, offset by `_EVAL_SEED_OFFSET = 100_000`, so they
are disjoint from that seed's training questions), generates greedily unless
`eval.do_sample`, parses the tool call, scores it via the env, and writes
`eval_report.json` / `.md` keyed by split name (`agentic` unless
`eval.agentic.splits` names others).

The generation budget is a **whole-trajectory** budget, matching what TRL applies
in training, and interleaved tool responses are charged against it too. Applying it
per turn let an episode generate `max_turns` times the training budget. It defaults
to the training budget (`max_seq - max_prompt_length`); a smaller eval cap silently
truncates completions before the tool call and tanks the success rate.

Metrics come from `eval/metrics.py`: accuracy with a Wilson 95% interval,
`mean_token_count_correct` (correct episodes only, with a bootstrap CI),
underthinking / overthinking rates, mean steps, and the off-target panel below.

Three things to hold onto when reading a report:

- **`mean_token_count_correct` is the efficiency number, not `mean_token_count`.**
  The pooled mean is dominated by failures, which run to the cap, so a change in
  failure rate is indistinguishable there from a change in length.
- **Under/overthinking thresholds are per-run percentiles unless pinned.**
  Two arms scored on their own P10/P75 are measured against different rulers and
  their rates are not comparable. `load_reference_thresholds` pins them to a
  reference report; use it for any cross-arm claim.
- **A comparison is only paired if both arms answered the same questions.** Compare
  on the intersection and report the paired statistic. Unpaired means shift when
  the treatment arm solves questions the control missed, which are usually the long
  ones, and the mean then moves the wrong way while the paired median falls.

**Protocol splits.** `eval.agentic.splits` is a list of `{name, n_episodes,
env_config, seed_offset}`; `env_config` merges over the training one and each
split gets its own env server. This is how the held-out and shifted splits of the
evaluation protocol are expressed. `--base-model` evaluates the base model with no
adapter (E0) through the identical loop.

**Off-target panel (RQ2).** Every episode records `terminated`, `stop_reason`
(`env_done` / `no_tool_call` / `max_turns` / `hit_generation_cap`) and its ordered
`tool_calls`, persisted to `runs/<exp>/episodes_<split>.jsonl`. `compute_metrics`
derives non-termination rate, unsupported-claim rate (terminal tool called with
nothing before it) and mean verification depth, all Wilson-CI'd. Two rules this
enforces: an episode that never called the tool is no longer scored as merely a
wrong answer, and a completion that filled the token budget is never labelled the
same as one where the model stopped on its own. The claim/verification numbers are degenerate in a
single-tool domain such as reasoning_gym and only carry information in a
multi-tool env.

**One turn cap.** `training.env_config.max_turns` is the only turn-cap key for
every multi-turn domain. Both readers go through `resolve_max_turns`
(`training/config_schema.py`): training passes the result to TRL as
`max_tool_calling_iterations` and the eval loop runs that many turns, so an unset
key means the same one-iteration episode on both sides instead of a silent
train/eval divergence. TRL treats an unset `max_tool_calling_iterations` as
`sys.maxsize`, so a per-domain alias leaves the training tool loop unbounded -
which is why the schema still rejects the aliases the deleted domains used
(`max_steps`, `max_iterations`). browsergym has no server-side step cap, so its
cap is client-side only and `server_env` maps nothing; a domain whose server does
cap steps maps `max_turns` onto that var there.

### LoRA Configuration

Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`. `lora_alpha = lora_r * 2`. The model loads in bf16 (or 4-bit nf4 when
the registry sets `load_in_4bit`), with vLLM colocate generation and micro-batch +
grad-accum to fit 24 GB.

### Outputs

- `runs/<experiment_id>/config.yaml` - frozen experiment config
- `runs/<experiment_id>/env_stamp.json` - the stack each phase ran against
  (OpenEnv clone HEAD, load-bearing package versions), keyed `train` / `eval`
- `runs/<experiment_id>/checkpoint-final/` - LoRA adapter + tokenizer
- `runs/<experiment_id>/eval_report.json` / `eval_report.md` - agentic episode
  metrics (success rate, token efficiency)
