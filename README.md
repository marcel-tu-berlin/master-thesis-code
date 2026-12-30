# Safer Reward Shaping for Efficient LLM Agents - code

Training and evaluation code of the master's thesis. It asks whether a reward
that charges successful agent episodes for their length makes a small
tool-calling model shorter, and what else that reward changes. The policy
(Qwen3-1.7B with LoRA) is trained with GRPO in live BrowserGym / MiniWoB++
environments, served through OpenEnv, and is rewarded by the environment.

## Study design

| Condition | What it is | Config prefix |
|---|---|---|
| E0 | unchanged base model, evaluated only | `e0` |
| E1 | trained on task success | `e1` |
| E2 | task success minus a relative length cost on successes, weight 0.1 | `e2` |
| Placebo | E2 with the cost values shuffled within each prompt group | `e2-placebo` / `e2placebo-l010` |

Five task families, three seeds per family, four conditions: 60 runs. The arms of
one family and seed answer the same questions. The three trained ones start from
the same base model and differ only in the reward: 300 updates with 4 prompts of
8 rollouts each. Every condition is evaluated on 200 held-out questions.

| Family | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| read-table-2 | 4016 | 4017 | 4018 |
| email-inbox-noscroll | 4021 | 4240 | 4241 |
| click-checkboxes-soft | 4232 | 4242 | 4243 |
| tic-tac-toe | 4230 | 4244 | 4245 |
| click-tab-2 | 4231 | 4246 | 4247 |

Configs of seed 1 are in `pipeline/configs/`, those of seeds 2 and 3 in
`pipeline/configs/replication-20261025/`. The `experiment_id` in a config is the
name of its run folder, `pipeline/runs/<experiment_id>/`. The suffix `-l4` of
three seed-1 runs is part of the ID; it says that they ran on the L4, as all
other study runs did.

## Layout

| Path | Holds |
|---|---|
| `pipeline/training/` | GRPO training, rewards, config validation, batch runner |
| `pipeline/domains/` | environment adapters (`browsergym`; `reasoning_gym` for calibration) |
| `pipeline/eval/` | held-out evaluation, metrics, paired statistics, plots |
| `pipeline/configs/` | the 60 run configs |
| `pipeline/probes/` | environment check and diagnostic capture |
| `pipeline/trajectory_review/` | browser UI of the blinded human check of the trace review |
| `pipeline/runs/` | run outputs (not in git) and the screening write-ups |
| `pipeline/tests/` | CPU-only tests |
| `docs/plans/` | run protocols and qualification plans |
| `docs/decisions/` | numbered decision records |

[pipeline/README.md](pipeline/README.md) documents the pipeline in detail.

## Setup and use

Training and evaluation need Linux and an NVIDIA GPU with 24 GB (the runs used
an L4). Every package version is pinned.

```bash
./setup.sh
cd pipeline
python -m eval.runner --config configs/e0.yaml --base-model
python -m training.train --config configs/e1.yaml --observe-groups --eval
python -m training.train --config configs/e2.yaml --observe-groups --eval
```

Run E0 first: the other arms use its report as the reference for their thresholds.
Training refuses to overwrite an existing run folder.

The tests and static checks run on any machine, without a GPU:

```bash
uv venv .venv-test --python 3.12.6
uv pip install --python .venv-test/bin/python -r requirements-test.lock.txt
./.claude/check.sh
```

## Run evidence

A run folder holds the frozen config, the software versions, the training log,
the cost ledger, the evaluation report and one record per held-out episode.
Because of their size they are not in git, so `pipeline/runs/` in a fresh clone contains
only write-ups. The analysis scripts that produce the numbers in the thesis are
kept with the thesis text and read these folders.

Code comments, plans and decision records are kept as they were written. Some
name working notes (`LAB_NOTES.md`, `RUNNING.md`, `BACKLOG.md`), earlier runs or
their write-ups; those are not part of this repository.
