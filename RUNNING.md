# Running

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-10T13:46:37+00:00 (box time)

Seed 3 (decision 0030), two workers in `/workspace/master-thesis-seed3-20261208/`:
GPU 1 `launch.py` on the frozen snapshots in `/workspace/master-thesis-seeds-20261025/`,
GPU 0 `launch_gpu0.py` on the copies in `gpu0/` (ports 8100/29502). Families are claimed in `claims/`.
Driver 580.178.04 via the private libraries (`driver-env.sh`). The hourly
`local.seed3-monitor` launchd job is unloaded while the workers are stopped.

Workers: STOPPED at 13:46 UTC on request, ahead of a possible server restart. Both GPUs empty.
The two E2 cells had no checkpoint (step 31/300 and 21/300); their partial run dirs are kept as they are.
They restart from step 0 with the pause/continue code (7923fc5) after redeployment. Queue below is unchanged.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e2-read-table-2-s4018 | stopped at step 31, restart from 0 | - | 1 | about 1-3 days with evaluations |
| e2placebo-l010-read-table-2-s4018 | queued | - | 1 | about 1-3 days with evaluations |
| e0-email-inbox-noscroll-s4241-c4096 | queued, family not yet claimed | - | 0 or 1 | about 3-6 h |
| e1-email-inbox-noscroll-s4241-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-email-inbox-noscroll-s4241-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2placebo-l010-email-inbox-noscroll-s4241-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e0-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 3-6 h |
| e1-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2placebo-l010-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e0-tic-tac-toe-s4245-c4096 | queued, family not yet claimed | - | 0 or 1 | about 3-6 h |
| e1-tic-tac-toe-s4245-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-tic-tac-toe-s4245-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2placebo-l010-tic-tac-toe-s4245-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-click-tab-2-s4247-c4096 | stopped at step 21, restart from 0 | - | 0 | about 1-3 days with evaluations |
| e2placebo-l010-click-tab-2-s4247-c4096 | queued | - | 0 | about 1-3 days with evaluations |
