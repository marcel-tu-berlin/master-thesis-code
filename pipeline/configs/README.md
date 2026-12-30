# Experiment configs

One config per run of the study, 60 in all. `experiment_id` names the run folder
under `pipeline/runs/`.

- This folder: seed 1. `e0*.yaml` base model, `e1*.yaml` task reward, `e2.yaml`
  and `e2-<family>.yaml` relative length cost at weight 0.1, `e2-placebo-*.yaml`
  the matched placebo. Files without a family name are read-table-2
  (`e2-placebo-l010.yaml` too).
- `replication-20261025/`: seeds 2 and 3 of all five families.
  `seed3-queue.txt` lists the seed-3 runs in launch order.

Within one family and seed, E1, E2 and the placebo differ only in
`rewards.successful_length` and in experiment metadata. E0 is evaluation-only.
Every trained arm starts from the base model; no config loads an earlier adapter.

Protocols: [first campaign](../../docs/plans/e0-e2-campaign.md),
[placebo](../../docs/plans/placebo-l010-campaign.md),
[seed 2](../../docs/plans/seed-replication-20261025.md),
[seed 3](../../docs/plans/seed3-20261207.md).
