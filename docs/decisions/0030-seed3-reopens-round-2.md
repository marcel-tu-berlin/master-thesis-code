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
(`pipeline/runs/seed3-20261208-ops/driver-env.sh`). Superseded by the
2026-12-10 addendum.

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

## Addendum 2026-12-10: driver version not pinned

Since the reboot of gpu-l4 on 2026-12-10 the seed-3 launchers and workers use
the system NVIDIA libraries (580.196.07) and no longer assert the driver version
or the kernel string. The user decided that driver versions are irrelevant to
this study. Still checked: GPU UUID and model (an L4), the Python stack and
package versions, and every source hash. Script, backup and diff:
`/workspace/master-thesis-seed3-20261208/make_driver.py`, `pre-driver/`,
`driver.diff`.

## Addendum 2026-12-11: placebo cells can be paused, except table and tabs

The user asked for pausable placebo cells if technically possible. They are:
a resumed placebo now continues the exact shuffle stream of an uninterrupted run
(see [decision 0031](0031-pause-and-continue-runs.md)), so the frozen technical
check, which replays that stream from step 1, applies unchanged.

The fix is in the snapshots of inbox, checkbox and tic-tac-toe on both cards,
deployed before any cell of those families started. Table and tabs were already
running and go from E2 to the placebo without a gap, so
`e2placebo-l010-read-table-2-s4018` and `e2placebo-l010-click-tab-2-s4247-c4096`
keep the old code and are not paused during training.

## Addendum 2026-12-13: inbox audit resolves clicks on the icon container

The technical review of `e0-email-inbox-noscroll-s4241-c4096` stopped GPU 1 at
the offline inbox audit (`replication_ops/native_audit.py`). In one of 200
episodes the model clicked the element that holds a row's star and trash icons;
the environment ended the episode on that click and the second call of the
turn was never dispatched. The audit only recognized clicks on the icons
themselves. The user asked to remove the blocker ("dumme regeln muessen wir
nicht befolgen", 2026-12-13). In the seed-3 inbox snapshot (GPU 1 tree) such a
click, when it is the last dispatched action and the environment ended the
episode, now takes its decision from the environment's own result; every other
audit rule is unchanged. A test from the episode-162 pattern fails on the old
audit and passes on the new one, and rejects the same click without
termination or on an element without the icons. Only the review of the existing
evaluation was rerun, no new evaluation; it passed with one episode resolved by
the environment. Other families use their own audits and are unchanged.
Files: `/workspace/master-thesis-seed3-20261208/audit-fix/` (old copies in
`orig/`), hash override `gpu1/audit-patch.json`, one line in `gpu1/worker.py`.

## Addendum 2026-12-15: inbox audit accepts clicks outside the visible page

The technical review of `e1-email-inbox-noscroll-s4241-c4096` stopped GPU 1 at
the same offline inbox audit. In one episode of the final-checkpoint evaluation
the model clicked bid 0, which is not in the pruned page the model sees; the
environment accepted the click without an error and returned the unchanged
page. The audit required every accepted click to hit a visible element. Under
the user's rule of 2026-12-13 (a safety-check gap is fixed, never a reason to
rerun), such a click now counts as a click that decided nothing; every other
audit rule is unchanged. A test from that episode fails on the previous audit
and passes on the new one, which still rejects the episode with a fabricated
outcome; the container-click test of 2026-12-13 still passes. Only the review of
the existing E1 evaluations was rerun, nothing was retrained or re-evaluated; it
passed. Files: `audit-fix/v2/`, previous copies in `audit-fix/orig-v1/`, new hash
in `gpu1/audit-patch.json`.

## Addendum 2026-12-15: the trace replay audit reports, it no longer stops

Decided by the user on 2026-12-15 ("Ja, nur melden"): a finding of the per-family
trace replay audit (`replication_ops/native_audit.py`, which reconstructs which
element each click decided on) no longer stops the queue. Rule 3 of the
preregistration is unchanged: it names crashes, missing updates, checkpoints or
episodes, and the integrity checks reward replay, token recount and paired first
observations, and all of these stay hard stops, together with the seed block,
the 4,096-token budget, config equality, the metrics recompute, the source and
stack binding and the cost ledger. The outcome consistency that the audit also
covered (reward 0 or 1, reward equals success, termination equals env_done) is
now a separate hard check; it holds on every seed-3 episode evaluated so far.

An audit finding is written to `review_findings.json`; `review.json` keeps
`integrity: pass` for the hard checks and adds `trace_audit: findings pending`
with a per-rule count (the failing assert's source line, never an outcome). The
queue continues. The monitor shows each pending cell as an `ALERT:` line in
RUNNING.md, and the cell may be paused if the finding looks critical (user,
2026-12-15). Every pending finding must be resolved and recorded before the
blind analysis of all 20 cells.

Cells whose worker started before this change keep the hard-stop audit (all
cells up to `e2-email-inbox-noscroll-s4241-c4096` on GPU 1 and
`e2-tic-tac-toe-s4245-c4096` on GPU 0). The two placebos of inbox and tic-tac-toe
and the four checkbox cells run with the reporting audit. Files:
`/workspace/master-thesis-seed3-20261208/nonblocking/` (patch, test, originals in
`orig/`, `pause_gpu.sh`).

## Addendum: the checkbox placebo runs on GPU 0

To use both cards, the checkbox placebo runs on GPU 0 alongside checkbox E2 on GPU 1. The
placebo depends on the seed-3 E0 reference only; config, seed, budgets and evaluation are
identical to the queued cell. Operation details are in LAB_NOTES ("Checkbox placebo on GPU 0").
