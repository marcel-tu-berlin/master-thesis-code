# Reopen round 2 of the 2026-10-25 replication as seed 3

Decided 2026-12-08. The user's go was relayed by the project coordinator:
"ok lass uns seed 3 machen ja. direkt auf der einen gpu" (2026-12-08 15:37 CET).

Run the 20 round-2 cells withdrawn in [decision 0029](0029-five-family-seed-replication.md)
as the third seed of all five families: positions 21 to 40 of the frozen round-1
launch queue, with configs, recipe, budgets and family runtime snapshots
unchanged. Execution follows [the seed-3 plan](../plans/seed3-20261207.md).

The analysis rules are fixed by the frozen preregistration in the thesis
repository, `experiments/2026-12-08-seed3-preregistration.md`,
sha256 `a06db8e4710fef5d0206d2d7942b52a3e2e590ecda45d2a6fc8bb6032c13a36a`.

One worker runs on physical GPU 1. GPU 0 stays with the Qwen3-4B feasibility
work. A second seed-3 worker on GPU 0 needs the user's confirmation that the 4B
feasibility is finished, and is a procedure change (see the plan).

Driver: the host's NVIDIA user-space packages were upgraded to 580.196.07 on
2026-12-04 while the loaded kernel module is 580.178.04, so NVML rejects the
system libraries. Seed-3 processes use the verified 580.178.04 libraries
extracted for the L4 replacements, scoped to seed-3 processes by `LD_LIBRARY_PATH`
(`pipeline/runs/seed3-20261208-ops/driver-env.sh`). This is the same driver
as seeds 1 and 2. The user approved this setup for the L4 replacements and
preferred the original driver there; for seed 3 the choice was relayed by the
coordinator, and the user can still choose a reboot instead.

## Addendum 2026-12-08: second worker on GPU 0

The user stopped the Qwen3-4B screen and moved GPU 0 to seed 3 ("dann ab jetzt
seed 3 only auf beiden gpu", 2026-12-08 17:09 CET; 4B is only summarized at the
end). This is a change from round 1, which used one worker.

A second launcher (`launch_gpu0.py`) runs on physical GPU 0 with OpenEnv port
8100 and `MASTER_PORT` 29502; GPU 1 keeps 8000 and 29501. Both use the same
580.178.04 libraries. Families are claimed exclusively before their first cell,
so each family runs entirely on one card and no cell runs twice. GPU 1 takes
families from the front of the queue, GPU 0 from the tail.

GPU 0 runs on copies of the family snapshots
(`/workspace/master-thesis-seed3-20261208/gpu0/<family>/`). The frozen snapshot
code forces `CUDA_VISIBLE_DEVICES=1` and reads the env-server port from the
config, so each copy changes three lines and nothing else:
`training/train.py` and `eval/runner.py` keep a GPU already assigned by the
caller (`setdefault` instead of assignment), and `training/env_server.py`
accepts `OPENENV_SERVER_PORT`. This is the same runtime patch the L4
replacements used for their GPU 0 evaluations, and it matches what 4e01592 did
in the main pipeline. Configs are byte-identical. The worker variant differs from
the frozen worker only in GPU index, ports, root paths and the expected source
hashes of those three files. Its receipts also record the variant and patch
hashes. Diffs and hashes: `pipeline/runs/seed3-20261208-ops/gpu0-evidence/`.
The same read-only preflight passed on GPU 0 for inbox, checkbox, tic-tac-toe
and tabs.

## Addendum 2026-12-10: driver version recorded, no longer pinned

A reboot of gpu-l4 on 2026-12-10 (about 14:21 UTC) loaded NVIDIA kernel module
580.196.07 and kernel 6.8.0-155 (before: 580.178.04 and 6.8.0-146). The user
decided that seed 3 continues on the new driver and that a driver version jump
of this size is irrelevant to what the thesis analyses. From then on the seed-3
launchers and workers use the system NVIDIA libraries and no longer assert the
driver version or the kernel string. Still checked: GPU UUID and model (an L4),
the Python stack and package versions, and every source hash. The driver
version stays recorded in each attempt's evidence.

Seed-3 cells completed before 2026-12-10 ran on 580.178.04; the two E2 cells
running then and all later cells run on 580.196.07. This is a qualification of
the seed-3 results, not a check. Script, backup and diff:
`/workspace/master-thesis-seed3-20261208/make_driver.py`, `pre-driver/`,
`driver.diff`.

## Addendum 2026-12-11: placebo cells are not paused or resumed

Set by the project coordinator; the user has not confirmed it yet. Placebo cells
are never paused or resumed. A resume restarts the placebo shuffle from its seed,
so the assignment sequence differs from an uninterrupted run and the frozen
technical check, which replays that sequence, rejects the cell. The check is not
changed. A placebo cell interrupted by a pause, crash or reboot counts as
technically failed under rule 3 of the preregistration and is rerun from step 0
with the same seed and a new run ID, after the user's OK.

For seed-3 placebo cells this narrows
[decision 0031](0031-pause-and-continue-runs.md), which lets any paused or
crashed cell continue from its checkpoint. All other cells keep that rule.
Practical cost: while a placebo cell trains, its card cannot be freed at short
notice without losing that cell's progress.
