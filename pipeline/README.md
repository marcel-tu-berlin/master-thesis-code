# Pipeline

GRPO training and evaluation of a tool-calling policy in a live environment. The
model is driven through its native tool-calling template, and the environment
decides whether an episode succeeded. All commands run from this folder.

## Training

```bash
python -m training.train --config configs/<config>.yaml --observe-groups --eval
```

| Option | Effect |
|---|---|
| `--eval` | evaluate the checkpoints after training |
| `--observe-groups` | save complete rollout groups at the planned updates |
| `--resume` | continue a stopped run from its latest checkpoint |
| `--smoke` | 3 updates and a few episodes, to test an installation |
| `--readiness-capture` | record one rollout batch (used for the screening) |
| `--overwrite` | replace an existing run folder |

One training step:

1. The environment server runs as a local subprocess. TRL creates one environment
   adapter per rollout. `reset(seed)` loads the page of that question and returns
   it as the prompt.
2. The model answers with tool calls. Each call acts on the page and returns the
   new page. The episode ends when the environment reports `done`, when the model
   stops calling tools, or at a limit.
3. The reward components are computed per rollout and summed with their weights.
4. TRL centers the rewards within each group of 8 rollouts and updates the LoRA
   adapter with the DAPO loss.

A run is stopped cleanly by creating the file `PAUSE` in its run folder; it then
saves a checkpoint and exits. Delete the file and start the same command with
`--resume` to continue.

## Rewards

| Config key | Class | Used by |
|---|---|---|
| `rewards.env_reward` | `EnvReward`, the task success from the environment | E1, E2, placebo |
| `rewards.successful_length` | `SuccessfulLengthPenalty`, the relative length cost | E2, placebo |
| `rewards.successful_length.placebo: true` | `WithinGroupShuffle`, the same cost values in random order within each group | placebo |

`compose_method: naive_sum` adds the weighted components, and `scale_rewards:
none` keeps TRL from dividing by the standard deviation of the group, so the
weight of the length cost keeps its meaning.

Length is always counted by `model_token_count` (`training/rewards/utils.py`):
reasoning, text and tool-call arguments of the model, without the feedback of the
environment.

## Evaluation

```bash
python -m eval.runner --config configs/<config>.yaml                # planned checkpoints
python -m eval.runner --config configs/<config>.yaml --base-model   # E0
```

The evaluation starts its own environment server and plays the held-out questions
with the same tools, turn limit and token limit as training. With
`checkpoint_schedule: thirds` it evaluates updates 100, 200 and 300. An
interrupted evaluation continues where it stopped.

`eval_report.json` contains the success rate with a Wilson interval, the mean
length over successful episodes with a bootstrap interval, the over- and
under-thinking rates against thresholds of the E0 run (`reference_report`), and
how episodes ended: finished by the environment, stopped by the model, turn limit
or token limit.

`eval.paired` compares two runs question by question: an exact McNemar test for
the success rate, and the median length difference on questions both runs solved,
with a sign test and a paired bootstrap interval.

### Transfer to another family

The cross-family evaluation plays the held-out questions of one family with a
policy trained on another. Copy the config of the target family, give the copy a
new `experiment_id` and pass the final checkpoint of the source run:

```bash
python -m eval.runner --config <copy>.yaml --checkpoint runs/<source run>/checkpoint-final
```

The results are in `runs/<experiment_id>/checkpoint-evals/checkpoint-final/`. The
60 transfer evaluations of the thesis went through this evaluator. The script that
scheduled them on the GPU server is not included.

## Environment options

| Key under `training.env_config` | Meaning |
|---|---|
| `tasks` | the MiniWoB++ family |
| `size` | number of training questions |
| `max_turns` | turn limit for training and evaluation |
| `observation_format` | `axtree` (default) or `visible_html`, for pages whose controls have no accessibility ID |
| `enable_fill`, `enable_scroll` | add the tools `fill` and `scroll` to `click` and `noop` |
| `interaction_tools` | further tools: `press`, `select_options`, `hover`, `mouse_click`, `mouse_move`, `mouse_drag`; only the screening used them |

## Modules

| Module | Content |
|---|---|
| `training/train.py` | entry point of training |
| `training/grpo_runner.py` | model, LoRA and the TRL trainer |
| `training/env_termination.py` | ends an episode as soon as the environment reports `done` |
| `training/env_server.py` | starts and stops the environment server, checks the OpenEnv commit |
| `training/config_schema.py` | validates a config before the model is loaded |
| `training/pause.py` | pause and resume |
| `training/cost.py`, `training/env_stamp.py` | GPU hours and software versions of a run |
| `training/group_observation.py` | saves complete rollout groups |
| `training/rewards/` | reward components, their sum and the placebo |
| `domains/browsergym/` | environment adapter, page rendering and server |
| `eval/agentic_eval.py` | plays and records the held-out episodes |
| `eval/checkpoints.py`, `eval/runner.py` | which checkpoints to evaluate, entry point |
| `eval/metrics.py`, `eval/paired.py` | metrics and paired statistics |
| `trajectory_review/` | packages for the LLM trace review and its human check ([README](trajectory_review/README.md)) |
