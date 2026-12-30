# Run configurations

One file per run of the study, 60 in all. `experiment_id` names the run folder
under `pipeline/runs/`.

- This folder holds seed 1: `e0*.yaml` the base model, `e1*.yaml` the task
  reward, `e2.yaml` and `e2-<family>.yaml` the length cost, `e2-placebo-*.yaml`
  the placebo. Files without a family name are read-table-2, and so is
  `e2-placebo-l010.yaml`.
- `replication-20261025/` holds seeds 2 and 3 of all five families.
- The endings `-c4096` and `-l4` of some run names carry no setting of their own.

Within one family and seed, E1, E2 and the placebo differ only in
`rewards.successful_length` and in the fields that name the run. All 60 files
share one recipe. Families differ in the task, its page format and its tools, and
some files use another server port or vLLM memory share.
`pipeline/tests/test_study_configs.py` checks this.

Some keys are recorded only to state that a feature was off:
`rewards.token_length`, `rewards.non_termination`, `model.load_in_4bit`,
`model.vllm_enable_sleep_mode` and `training.use_liger_kernel`. The code does not
implement these features and rejects a config that turns one on.
