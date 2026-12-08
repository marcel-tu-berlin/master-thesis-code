# GRPO Training Pipeline (agentic)

A GRPO training and evaluation pipeline for token-efficiency reward shaping in an
agentic setting. The policy is driven through its native tool-calling template
and rewarded by a live OpenEnv environment, not by grading an answer string.
Experiments are YAML configs, so swapping reward signals or an environment does
not need a code change.

The active study is the [final E0-E2 campaign](../docs/plans/e0-e2-campaign.md):
E0 evaluates the base policy; E1 and E2 independently train from that base, with
E2 adding relative successful-response length cost at weights 0.05/0.1/0.2.
Active configs are `e0.yaml`, `e1.yaml`, `e2.yaml` (0.1), `e2-l005.yaml`,
`e2-l020.yaml` and `e2-placebo-l020.yaml`, all under `configs/`. E3 is
deferred. Earlier configs and results are archived; see [runs/README.md](runs/README.md).

## Measured costs

Training and evaluation write append-only `costs.jsonl` start/end records beside
their outputs, including failed attempts, wall seconds and allocated GPU hours.
Scheduled checkpoints keep their own evaluation ledger in their canonical output
directory; the final checkpoint uses the run root. Training closes its record
before `--eval` replaces the process. A missing end record means incomplete cost.

Evaluation flushes `episode_wall_seconds` and `inference_wall_seconds` with each
episode and includes them in JSON report samples and split totals. Episode time
includes reset and tool calls; inference time covers policy calls only. Historical
untimed records remain null. See the [campaign cost definitions](../docs/plans/e0-e2-campaign.md#cost-accounting-from-the-first-run)
for timing boundaries and break-even accounting. No cost changes the reward.

## Setup

- Python 3.12, CUDA 13.0, an NVIDIA GPU (developed on L4 24 GB / RTX 4090).

```bash
./setup.sh
```

This creates `.venv` via `uv` on Python 3.12.3, installs every package from
`requirements.lock.txt` (the only install source - nothing floats), clones OpenEnv
to `/workspace/OpenEnv` and pins it to `pipeline/OPENENV_COMMIT` (its env servers
are not on PyPI), and installs browsergym's non-pip artifacts (playwright's
chromium, the pinned miniwob-plusplus clone). Point
`training.env_server.repo_path` at the OpenEnv clone's `envs/` dir. The `openenv`
core is installed editable from that same clone rather than from PyPI, so the
core and the env servers can never drift apart - see CLAUDE.md for why a skew
between them fails at runtime instead of at import.

A launch refuses to run against a clone that has moved off the pin, and each
phase records the stack it ran on in `runs/<exp>/env_stamp.json`.

## Train

On `gpu-l4`, assign independent jobs to physical GPUs 0 and 1. Set
`CUDA_VISIBLE_DEVICES` per process before launch. The train and eval CLIs
default to GPU 1 when the variable is unset. Child evaluation processes
inherit the assignment. Set `OPENENV_SERVER_PORT` to a different free port
for each concurrent worker (it overrides `training.env_server.port`) and
give concurrent trainers separate `MASTER_PORT` values. Record one allocated
card per job. Use distinct run IDs for independent training runs.

```bash
cd pipeline
python -m training.train --config configs/my-experiment.yaml --eval
```

`--eval` runs held-out episode evaluation after training. `--smoke` overrides the
config for a fast sanity check (3 steps, 2 rollouts, 512 seq, 10 eval episodes):

```bash
python -m training.train --config configs/my-experiment.yaml --smoke --eval
```

### How agentic training works

- The runner launches the OpenEnv env server as a local subprocess (no Docker)
  and stops it when training ends. One server serves every rollout-slot client;
  `MAX_CONCURRENT_ENVS` is sized to `batch_size * n_rollouts`.
- Each training prompt is one environment question, selected by a seed. TRL's
  `environment_factory` builds one env adapter per rollout slot, calls
  `reset(**row)` (its return is appended to the prompt), and exposes the
  adapter's `answer` method as a tool. The model emits a tool call, the env
  scores the answer, and `EnvReward` reads that score off the env instance.
- Reward comes from the environment, so there is no answer column and no
  reasoning-tag format. The live signals are `env_reward` plus the
  efficiency rewards (`successful_length`, historical `token_length`, and
  deferred `non_termination`). The active relative cost compares successful
  responses within each question's rollout group; failures have zero length cost.
  `CosineLengthReward` takes correctness from the env
  (reward >= `CORRECT_REWARD_THRESHOLD`, 0.5 - reasoning_gym scorers are
  graded and hand partial credit to near-misses).

## Evaluate a checkpoint

```bash
python -m eval.runner --config configs/my-experiment.yaml
```

Runs N held-out episodes (default 100, set by `eval.agentic.n_episodes`) on seeds
disjoint from training (a fixed +100000 offset), parses each tool call, scores it
via the env, and writes `runs/<exp>/eval_report.json` + `.md` under the `agentic`
split. Override the checkpoint with `--checkpoint`, the generation budget with
`--max_new_tokens` (defaults to the training budget, `max_seq - max_prompt_length`),
or cap to 4 episodes per split with `--smoke`. `--base-model` evaluates the base model with
no adapter (reward condition E0) through the identical episode loop.

### Planned checkpoint observations

Future campaigns can enable training thirds:

```yaml
training:
  max_steps: 150
eval:
  checkpoint_schedule: thirds
  reference_report: runs/<fixed-reference>/eval_report.json
```

`max_steps` must be a positive integer divisible by 3. The shared resolver uses
`interval = max_steps // 3` and observes `[interval, 2 * interval, max_steps]`:

| max_steps | Checkpoint steps |
|---|---|
| 150 | 50, 100, 150 |
| 300 | 100, 200, 300 |
| 600 | 200, 400, 600 |

Training saves every `interval` steps and records that `save_steps` in the frozen
config. An explicit conflicting `save_steps` or an unknown schedule fails. All
periodic checkpoints are retained; final evaluation still loads `checkpoint-final`.
With the field absent, saving keeps its existing behavior (default interval 100),
and evaluation remains final-only with top-level outputs.

`training.train --eval`, `eval.runner`, and `training.batch --eval` evaluate the
scheduled checkpoints in ascending order, each in a fresh evaluation process.
An explicit `eval.runner --checkpoint` evaluates only that checkpoint. With the
schedule enabled, a periodic override uses its checkpoint evaluation directory;
an override to the run's `checkpoint-final` uses the top level.

For a 150-step run, outputs are:

```text
runs/<experiment_id>/
  checkpoint-50/                     # periodic LoRA plus trainer state
  checkpoint-100/
  checkpoint-150/                    # retained trainer checkpoint
  checkpoint-final/                  # final evaluation adapter
  checkpoint-evals/
    eval_protocol.json               # settings and fixed reference data
    checkpoint-50/
      eval_report.json
      eval_report.md
      episodes_<split>.jsonl
      env_stamp.json
    checkpoint-100/                  # same artifacts as checkpoint-50
  eval_report.json                   # final checkpoint only
  eval_report.md
  episodes_<split>.jsonl
  env_stamp.json                     # training and final evaluation stamps
```

Every JSON report includes `checkpoint` and `checkpoint_step`; Markdown headings
include the step. E0 records step 0. External checkpoint paths record null, even
when named `checkpoint-N` or `checkpoint-final`. Final trajectories are stored only at the top
level.

Resume evaluation with `python -m eval.runner --config runs/<experiment_id>/config.yaml`
(add `--smoke` for smoke runs), or repeat the batch command. `training.train`
retains its existing refusal to overwrite training. Finished checkpoint reports
are skipped; missing observations run next. Batch completion requires all three non-smoke reports.
Before any episodes run, the evaluator loads every requested adapter against a
meta base model with adapter tensors on CPU. Missing directories, invalid adapters,
or changed evaluation settings fail before a long evaluation. Worker outputs are
staged; a failed worker publishes no trajectories. JSON is published last as the
completion marker. Existing report or episode files are never silently replaced,
even with batch `--force`. Orphaned published files require inspection and a fresh
experiment directory or explicit manual recovery before retrying.

The fixed reference must contain at least four token-count samples for every
evaluation split. Its data and the evaluation config are recorded and checked on
resume. Each checkpoint uses the same held-out and shifted instances, budgets,
decoding settings, thresholds, and seed mapping. Scheduled sampled decoding also
starts from the same RNG seed. E0 is evaluated once; `--base-model` rejects this
schedule. Report all three observations, with no best-checkpoint selection.

`--smoke` training uses steps 1, 2, and 3 and saves every step. Scheduled smoke
evaluation uses the frozen smoke config when available and caps each split at
four episodes. Smoke reports never complete a real evaluation and cannot replace
real reports or trajectories. Use a separate experiment ID for smoke runs.

Paired comparisons and ordinary plots accept the two intermediate directories and
the top-level run directory directly. Labels retain the checkpoint step. These
observations are repeated measurements of one training seed, not additional seeds.
For multi-seed dose analysis, run each planned step separately; mixed steps and
duplicate run roots are rejected. Historical e30-e36 configs and results are
unchanged, and their missing intermediate checkpoints cannot be reconstructed.
See [decision 0009](../docs/decisions/0009-planned-checkpoint-thirds.md).

### BrowserGym typing and scrolling

Set `training.env_config.enable_fill: true` for tasks that require text entry.
This adds `fill(bid, text)` to both training and evaluation. It replaces the
field value through the existing OpenEnv action bridge. Omitted or false keeps
the original `click` and `noop` tools, including their existing schemas.
Evaluation splits inherit the flag unless explicitly overridden.

Set `training.env_config.enable_scroll: true` to add `scroll(bid, direction)`.
It hovers over the supplied element and sends a 120-pixel vertical wheel event;
target a visible scroll container to inspect clipped content with overlapping
views. Direction is `up` or `down`. Both opt-ins default to false and compose.

Changing the flag changes the policy's tool context; qualify the new interface
and keep it fixed across compared arms. It does not change observations, rewards,
budgets or termination. A typing task still needs its own oracle and model screen.

`training.env_config.interaction_tools` adds selected native controls: `press`,
`select_options`, `hover`, `mouse_click`, `mouse_move`, and `mouse_drag`. It defaults
to an empty list. Training and evaluation expose the same selected methods. Coordinate tools
require `visible_html`; that opt-in adds visible element bounding boxes in viewport
pixels and enables BrowserGym's coordinate action set. SVG children without bids
receive boxes from the native layout snapshot, mapped through the SVG root to the
same coordinate system. Dragging uses intermediate
pointer moves so jQuery sortable receives movement after the drag starts. These
controls change the interface and require qualification before a new comparison.

### BrowserGym observation formats

`training.env_config.observation_format` defaults to `axtree`. Use `visible_html`
for tasks whose custom controls lack accessibility-tree action IDs. The server
uses BrowserGym's existing DOM formatter with `filter_visible_only=True`, then
its HTML pruner. The adapter returns this page with its `bid` attributes on reset
and after every action. Hidden inbox panes and collapsed tree children stay hidden.
Missing HTML fails explicitly. Evaluation splits inherit the format unless overridden.

This is a different observation protocol. Freeze the format and budgets across
compared arms and retain the producing source revision. The shared prompt permits
ordered tool batches and explains that a later action which depends on a tool's
result must wait for that result. Historical reproduction requires historical
source, including its prompt. Neither observation format changes the native scorer.

### Eval splits

`eval.agentic.splits` runs several splits per eval, keyed by name in the report:

```yaml
eval:
  agentic:
    n_episodes: 100
    splits:
      - name: held_out                       # training distribution, unseen seeds
      - name: shifted                        # off-distribution
        env_config: {dataset: countdown}     # merged over training.env_config
        seed_offset: 200000
```

Each split gets its own env server (`server_env` derives from `env_config`) and
writes `runs/<exp>/episodes_<name>.jsonl`. Omitting `splits` keeps the single
`agentic` split, which is what every earlier report and plot expects.

## Batch run

`training.batch` queues many configs through training and eval as subprocesses
(one fresh Python process per phase, so GPU memory is released between runs).
Built for unattended ablation and seed sweeps on a single GPU.

```bash
python -m training.batch 'configs/campaign-*.yaml' --train --eval
python -m training.batch 'configs/campaign-*.yaml' --train --eval --seeds 42 43 44
```

| Flag | Behaviour |
|------|-----------|
| `--train` | Run `training.train` for each config |
| `--eval` | Run `eval.runner` for each config (after train if both given) |
| `--seeds A B C` | Replicate each config across these seeds; each gets its own `<exp>-s<seed>` run dir |
| `--smoke` | Pass `--smoke` to every subprocess |
| `--force` | Re-run phases even if outputs exist (passes `--overwrite` to train) |
| `--retries N` | Retry a failed phase N times (default 1) |
| `--vllm` | Route training rollouts through vLLM |

Default with no phase flag is `--train --eval`. Skip predicates are
content-aware and resume-friendly: a non-smoke `checkpoint-final/` skips train, a
real `eval_report.json` skips eval. Per-phase logs land at
`runs/<exp>/batch_{train,eval}.log`; an end-of-batch summary is written to
`runs/batch_summary_<timestamp>.md`. Exit code is non-zero if any phase failed.

Training refuses an existing frozen `config.yaml` even if the run failed before
producing its final checkpoint. Retries do not bypass this guard. Inspect the
failed run and choose a fresh experiment ID; use `--force` only when deliberately
replacing its training artifacts. A directory containing only launch metadata
or a batch log remains a valid new-run destination.

## Run a new experiment

1. For a separately approved future study, copy the relevant active config:
   `cp configs/e1.yaml configs/my-experiment.yaml`.
2. Edit `experiment_id`, toggle reward signals under `rewards:`, adjust weights.
3. Run: `python -m training.train --config configs/my-experiment.yaml --eval`
4. Results land in `runs/<experiment_id>/`.

## Add a new environment

The pipeline is built to grow across OpenEnv environments. To add one:

1. Subclass `EnvDomain` (`domains/env_base.py`). Implement `make_env_factory`
   (returns a zero-arg callable that builds one env adapter against the server
   `base_url`), `build_seed_dataset` (rows of `{prompt, seed, ...}`, one distinct
   question per seed), `episode_messages` (the eval prompt for a question), and
   set `server_module` (the pinned OpenEnv module exposing its ASGI `app`).
2. Write an adapter exposing `reset` and the environment's intended tools. TRL
   turns every other public method into a tool; each tool's parameters need a
   Google-style `Args:` block. Return observations and native action failures
   through the same adapter path for training and evaluation. Store the task
   score on `self.reward` and completion on `self.done`; preserve terminal reward.
   Implement `eval_tools` with the same bound methods and set `multi_turn` for
   environments that need multiple actions.
3. Register the env id once in `build_domain` (`domains/__init__.py`), shared by
   training and evaluation. Keep environment-specific response normalization in
   the adapter and select task families through configuration.

`reasoning_gym` shows a single answer tool; `browsergym` shows a multi-turn tool
interface. Qualify a new environment or family with real reset, valid/invalid
action, observation, scoring and termination controls before model runs. Shared
core support does not establish that every upstream task meets those contracts.

## Architecture

```
Config YAML
    |
    v
train.py:main()
    +-- validate_config()        # agentic schema check, fail fast
    +-- build_domain()           # env id -> EnvDomain (reasoning_gym)
    +-- GRPORunner(config)        # load model + tokenizer + LoRA
    +-- build_reward_components() # (reward_fn, weight) from REWARD_REGISTRY
    +-- build_composer()          # AdvantageWeighted | NaiveSum
    +-- domain.build_seed_dataset()   # {prompt, seed} rows, one question each
    +-- build_env_server()        # EnvServerProcess (no Docker)
    +-- runner.train(server=, make_factory=)
    |       |  starts the env server, builds TRL environment_factory, then:
    |       v
    |   TRL GRPOTrainer (per step):
    |       1. one env adapter per rollout slot; reset(**row) -> prompt
    |       2. model emits a tool call; adapter.answer(...) scores via the env
    |       3. reward_fn reads [e.reward for e in environments] + length signal
    |       4. advantages + GRPO loss + LoRA backprop
    +-- runner.save_lora()
    |
    v  (optional --eval)
eval/agentic_eval.py:run_agentic_eval()  # N held-out episodes, env-scored report
```

## Modules

### `configs/`

YAML experiment configs. The six active configs listed above carry the final
from-base recipe and full E2 dose/placebo grid. The former template, finished and superseded configs live in
`configs/archive/` - read its README before re-running one.

### `domains/`

- `env_base.py` - `EnvDomain`, the interface every environment implements.
- `reasoning_gym/adapter.py` - `ReasoningGymEnvAdapter`, the minimal `{reset,
  answer}` wrapper over the OpenEnv sync client. `answer(answer: str)` is the one
  tool the model sees; it stores the env score on `self.reward`.
- `reasoning_gym/domain.py` - `ReasoningGymDomain`: env factory, seed-row
  dataset, and the `server_module` the runner launches.

### `training/`

- `train.py` - entry point: validate, build domain, load model, compose rewards,
  build the seed dataset and env server, train, save, optionally eval.
- `grpo_runner.py` - `GRPORunner` wraps TRL `GRPOTrainer` with PEFT LoRA (bf16 or
  4-bit nf4, vLLM colocate, micro-batch + grad-accum to fit 24 GB). In agentic
  training it owns the env-server lifecycle and passes TRL an
  `environment_factory`.
- `env_server.py` - `EnvServerProcess` launches/waits/stops the OpenEnv server
  subprocess; `build_env_server(config, domain)` sizes concurrency from the
  config.
- `registry.py` - model slugs -> loader configs. `get_model_config(slug)` raises
  with the available options on an unknown slug.
- `config_schema.py` - agentic config validation (requires `training.env`,
  rejects unknown reward keys), run before any model loading.
- `batch.py` - multi-experiment runner (train/eval phases, seed replication,
  resume-skip predicates, per-phase logs, summary).

### `training/rewards/`

Each reward is a callable `(prompts, completions, **kwargs) -> list[float]`.
`__init__.py` exposes `REWARD_REGISTRY: key -> (default_enabled, default_weight,
builder)`; `train.build_reward_components` iterates it. Adding a signal needs both
a registry entry and the key in `config_schema._KNOWN_REWARD_KEYS`.

- `env_reward.py` - `EnvReward` reads `[e.reward for e in kwargs["environments"]]`
  (the env's task-success score). The live correctness signal in agentic mode.
- `successful_length.py` - `SuccessfulLengthPenalty`: successful-response-only
  bounded costs, returned negative. The active E2 uses `kind: relative`, a
  sigmoid of length centered and scaled among successful peers, with a
  one-token standard-deviation floor. Linear remains available for a future
  comparison. See [decision 0021](../docs/decisions/0021-final-e0-e2-from-base.md)
  for the exact formula and zero-variance cases.
- `cosine_length.py` - `CosineLengthReward` (Wu/Yeo 2025): correct completions are
  rewarded more when shorter, wrong completions penalized less when longer, so
  wrong-and-short is the most-penalized cell. Correctness comes from the env. The
  reward is non-linear in length and correctness-gated, so it survives the
  advantage-weighted per-group z-scoring with real structure.
- `non_termination.py` - `NonTerminationPenalty` (E3): -1 per episode whose env
  never reported `done`, 0 otherwise, so `weight` is the penalty coefficient
  lambda. Binary, therefore silenced by `advantage_weighted` in any group where
  every rollout terminates - run it under `naive_sum`; validation warns.
- `compose.py` - `AdvantageWeightedComposer` (z-scores each component per
  prompt-group before the weighted sum) and `NaiveSumComposer` (plain weighted
  sum, the ablation baseline). `build_composer(components, method,
  num_generations)` is the factory; `num_generations` is the GRPO group size
  the z-scoring blocks are cut with.
- `utils.py` - `model_token_count(completion, tokenizer)`, the one ruler every
  length claim is measured with: assistant `content` plus `reasoning_content`
  plus serialized tool-call arguments, skipping TRL's interleaved tool messages.
  Changing it changes the experiment.

### `eval/`

- `agentic_eval.py` - `run_agentic_eval`: loads the LoRA (or no adapter, for E0),
  launches the env server per split, runs N held-out episodes, parses the tool
  call, scores via the env, and writes the report keyed by split name plus one
  `episodes_<split>.jsonl` trajectory record. A multi-turn episode's record also
  carries `turns`: per assistant turn, its token count, the reasoning and content
  text, and the calls it requested - the aggregate report says an arm got
  shorter, only this says which part of the turn the tokens came out of.
- `runner.py` - thin `python -m eval.runner` entry that dispatches to
  `run_agentic_eval`.
- `metrics.py` - `SampleResult` and `compute_metrics`: accuracy with Wilson 95%
  interval, mean token count with bootstrap CI, underthinking / overthinking
  rates, mean steps, and the off-target panel (non-termination rate,
  first-action termination rate, mean preceding-action count, stop-reason
  histogram). Reports retain the legacy JSON keys `unsupported_claim_rate` and
  `mean_verification_depth`; neither key establishes the harmful behavior its
  old name implied without task-grounded validation.
- `paired.py` - arm-vs-control statistics on the episode records: exact McNemar
  on the correctness flips, sign test and a paired bootstrap on the token
  difference over jointly correct episodes, per-family breakdowns, and the
  last-N-step training noise floor. `python -m eval.paired --base runs/<control>
  runs/<arm> ... [--split held_out] [--by-family]` prints markdown.
- `plots.py` - figures. `python -m eval.plots <runs> -o <dir>` writes the
  comparison / distribution / efficiency figures, one training-curve figure per
  run and, from two runs up, `training_overlay.png` (every arm on one axis).
  Adding `--base <control> [--ref <E0 run>] [--family <task>]` also writes
  `dose_response.png` and `paired_deltas.png`.

## Reward composition and scale-invariance

The active E1/E2 comparison uses `naive_sum` and `scale_rewards: none`: subtract
the weighted cost, then center total rewards within each prompt group without
dividing by their standard deviation. This retains the configured weight as a reward dose.

`advantage_weighted` z-scores each component per prompt-group before the weighted
sum (DIET 3.2): raw variance differs across components, so a naive sum lets a
high-variance signal dominate regardless of weight. Because z-scoring cancels any
global positive scalar inside a component's raw reward, such a knob is inert under
`advantage_weighted` - the live levers are the component `weight`, the
per-completion signal shape, and switching to `naive_sum`. `build_reward_components`
warns when a configured knob is inert.

## Reward signal reference

| Signal | Class | When enabled | Config key |
|--------|-------|--------------|------------|
| Env reward (task success) | `EnvReward` | Opt-in | `rewards.env_reward` |
| Successful-response length cost | `SuccessfulLengthPenalty` | E2, relative at weights 0.05/0.1/0.2 | `rewards.successful_length` |
| Token length (cosine) | `CosineLengthReward` | Opt-in | `rewards.token_length` |
| Non-termination penalty | `NonTerminationPenalty` | Opt-in | `rewards.non_termination` |

All default off; agentic configs enable `env_reward` plus the efficiency signals
they study.

## Model registry

| Slug | Model | Quantization | Max seq | Max LoRA rank |
|------|-------|-------------|---------|---------------|
| `qwen3-1.7b` | Qwen/Qwen3-1.7B | bf16 | 2048 | 32 |
| `qwen3-4b` | Qwen/Qwen3-4B-Base | bf16 | 2048 | 32 |
| `qwen-1.5b` | Qwen/Qwen2.5-1.5B | 4-bit | 2048 | 32 |
| `qwen-7b` | Qwen/Qwen2-7B | 4-bit | 2048 | 64 |

`qwen3-1.7b` is the default target (bf16, plays cleanly with vLLM colocate). Add a
new model by adding an entry to `MODEL_REGISTRY` in `training/registry.py`.

## Outputs

```
runs/<experiment_id>/
  config.yaml          # frozen copy of the config used
  checkpoint-final/    # LoRA adapter + tokenizer
  eval_report.json     # structured metrics, one entry per split under results
  eval_report.md       # human-readable summary, one block per split
  episodes_<split>.jsonl  # per-episode trajectory record (stop reason, tool calls)
```
