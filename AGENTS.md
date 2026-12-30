# AGENTS.md

This file guides coding agents in this repository. `CLAUDE.md` is a symlink to it.
Neither file is part of the submission.

The project studies token-efficiency reward shaping in agentic GRPO: E0 (base
model), E1 (task reward), E2 (relative length cost on successes, weight 0.1) and a
matched placebo, on five MiniWoB families with three seeds each. `README.md`
describes the study, `pipeline/README.md` the code.

## State

All 60 runs are finished and evaluated. The repository holds the code for the
submission, which is handed in as a ZIP without git history.

- The code here was trimmed to what the study uses. The runs were made with
  earlier versions; the last complete one is commit `614a176`. Its full export and
  history are in the archive `../Archive/master-thesis-code-20261230/`
  (`submission-cleanup/`), with a copy on the NAS. Plans, decision records, lab
  notes, unused configs and the launch controllers are there too, not here.
- Do not start, continue, repeat or overwrite a run without the user's explicit go.
- `pipeline/runs/` is not in git. The analysis scripts of the thesis read it: the
  study runs, the screening runs, every `costs.jsonl`, the review labels and
  `thesis-backup-20261203T235030Z-cross-family-ops/restore-check/tokenizer.json`.
  Do not move or delete anything there without checking those scripts.
- Those scripts import `bootstrap_median_ci` and `exact_binomial_p` from
  `eval.paired`. Keep both and their defaults.
- Keep planning notes, dates, machine names and unused features out of the
  tracked files. They go to the archive.

## Submission ZIP

```bash
./make_submission.sh
```

It exports the committed state of `master` to `../Submission/`, leaves out the
files marked `export-ignore` in `.gitattributes`, adds `thesis/data` from the
committed `master` of the thesis repository, and runs the checks on the unpacked
copy. Do not copy those scripts into this repository.

## This is scientific work, so a regression is the worst outcome

- **Verify the assumption before writing code against it.** Read the function,
  the config key, the installed version, and every caller of a shared function.
- **Never change a measurement silently.** Token counting, the correctness
  threshold, the seed mapping, budget accounting, metric definitions, tool
  docstrings and the task prompt: changing any of these makes new runs
  incomparable with the study. If the change is right anyway, say so and name the
  results it affects.
- **One knob differs between arms, never two.** Batch size 4, 8 rollouts, 300
  updates and the limits (4,096 prompt tokens, 4,096 trajectory tokens, 8,192
  context, 8 turns) are fixed. Write these keys out in every config.
  `test_study_configs.py` guards them.
- **Run the checks.** `./tests/check.sh` is CPU-only and takes seconds. A change to
  training or evaluation semantics also needs a test that fails without it.
- **Working code is enough.** Change code only to fix an actual, verified bug.

## Environment

- `requirements.lock.txt` is the only install source of `setup.sh`; upgrade
  deliberately and re-freeze it in the same commit.
- The OpenEnv clone is pinned by `pipeline/OPENENV_COMMIT`, and a launch refuses
  another commit. The `openenv` core is installed editable from that clone, not
  from PyPI: a version skew between the two fails only at the first `reset`.

## Git workflow

Work on `master`, without branches or worktrees. Commit only when asked.
