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
the same base model and differ only in the reward.

| Family | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| read-table-2 | 4016 | 4017 | 4018 |
| email-inbox-noscroll | 4021 | 4240 | 4241 |
| click-checkboxes-soft | 4232 | 4242 | 4243 |
| tic-tac-toe | 4230 | 4244 | 4245 |
| click-tab-2 | 4231 | 4246 | 4247 |

- **Training:** 300 updates, each with 4 questions and 8 rollouts per question.
- **Limits per episode, in training and evaluation:** 8 turns, 4,096 prompt
  tokens and 4,096 tokens for the rest of the episode, tool feedback included.
- **Evaluation:** 200 held-out questions with greedy decoding, after updates 100,
  200 and 300. The question seed is `config seed * 1,000,000 + offset`; training
  uses offsets 0 to 499, evaluation starts at offset 100,000.
- **Length cost:** `sigmoid((length - mean) / max(sd, 1))`, with mean and standard
  deviation over the successful rollouts of the same question. Failed rollouts
  cost nothing. The reward is `success - 0.1 * cost`.

## Layout

| Path | Holds |
|---|---|
| `pipeline/configs/` | the 60 run configurations |
| `pipeline/training/` | GRPO training, rewards, config validation |
| `pipeline/domains/` | the BrowserGym environment adapter |
| `pipeline/eval/` | held-out evaluation, metrics, paired statistics |
| `pipeline/probes/` | environment check and the recorder of the base-model screening |
| `pipeline/trajectory_review/` | the LLM review of the episodes: trace packages and the human check |
| `pipeline/runs/` | run outputs |
| `pipeline/tests/`, `tests/` | tests, none of which needs a GPU |
| `thesis/data/` | the scripts that compute the numbers of the thesis, and their results |

[pipeline/README.md](pipeline/README.md) documents the pipeline in detail.

## Setup

Training and evaluation need Linux, CUDA 13.0 and an NVIDIA GPU with 24 GB; the
runs used an NVIDIA L4. Every package version is pinned.

```bash
./setup.sh
```

The script creates `.venv` from `requirements.lock.txt` and clones OpenEnv and
MiniWoB++ at fixed commits to `/workspace` (`OPENENV_DIR` and `MINIWOB_DIR`
change the location; `training.env_server.repo_path` in a config must then point
to the `envs` folder of the OpenEnv clone).

## Run

Serve the MiniWoB++ pages first and leave the server running:

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory /workspace/miniwob-plusplus/miniwob/html
```

Then, in a second shell:

```bash
source .venv/bin/activate
cd pipeline
python -m eval.runner --config configs/e0.yaml --base-model
python -m training.train --config configs/e1.yaml --observe-groups --eval
python -m training.train --config configs/e2.yaml --observe-groups --eval
python -m training.train --config configs/e2-placebo-l010.yaml --observe-groups --eval
```

Run E0 first: the other arms read its report. Training refuses to overwrite an
existing run folder. `CUDA_VISIBLE_DEVICES` selects the GPU, by default GPU 0.

Paired comparison of the finished runs with E1:

```bash
python -m eval.paired --split held_out_table --base runs/e1-read-table-2-s4016 \
    runs/e2-read-table-2-s4016 runs/e2placebo-l010-read-table-2-s4016
```

## Differences from the study runs

The runs were made with earlier states of this code. One difference matters for a
rerun: the runs on read-table-2 used another wording of the prompt and of the
descriptions of the tools `click` and `fill`. The appendix of the thesis prints
both wordings. This code uses the wording of the other four families everywhere,
so a new run on read-table-2 sees a slightly different prompt than the study runs.

## Numbers of the thesis

`thesis/data/` holds the analysis scripts and the JSON files they wrote, which the
tables and figures of the thesis read. `three_checks.py` writes `results.json`;
the other scripts build on it. Each script names its purpose and its command at
the top. Run them from this folder, with the environment that [Tests](#tests) sets
up:

```bash
.venv-test/bin/python thesis/data/three_checks.py
```

The scripts read the saved episodes, logs and review labels of the finished runs
under `pipeline/runs/`. This data is not included because of its size, so they
cannot be rerun from this copy alone. The exceptions are `seed3_predictions.py` and
`seed3_outcome.py`, which read only the JSON files next to them.

`results.json` covers all three seeds. `training_runs.json`, `budget_recount.json`
and `seed3_predictions.json` cover the ten cells of the first two seeds, as the
thesis reports them.

## Tests

The tests and static checks run on any machine, without a GPU:

```bash
uv venv .venv-test --python 3.12.6
uv pip install --python .venv-test/bin/python -r requirements-test.lock.txt
./tests/check.sh
```
