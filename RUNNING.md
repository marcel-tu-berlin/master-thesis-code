# Running

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-08T16:36:31+00:00 (box time)

Seed 3 (decision 0030), two workers in `/workspace/master-thesis-seed3-20261208/`:
GPU 1 `launch.py` on the frozen snapshots in `/workspace/master-thesis-seeds-20261025/`,
GPU 0 `launch_gpu0.py` on the copies in `gpu0/` (ports 8100/29502). Families are claimed in `claims/`.
Driver 580.178.04 via the private libraries (`driver-env.sh`). Updated hourly by the
`local.seed3-monitor` launchd job; alerts in `pipeline/runs/seed3-20261208-ops/ALERTS.md`.
Whole queue about 14 days on both cards, done roughly 2026-12-22.

Workers: GPU 1: running. GPU 0: running.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e0-read-table-2-s4018 | eval | 3566400 | 1 | about 3-6 h |
| e1-read-table-2-s4018 | queued | - | 1 | about 1-3 days with evaluations |
| e2-read-table-2-s4018 | queued | - | 1 | about 1-3 days with evaluations |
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
| e0-click-tab-2-s4247-c4096 | eval | 3573758 | 0 | about 3-6 h |
| e1-click-tab-2-s4247-c4096 | queued | - | 0 | about 1-3 days with evaluations |
| e2-click-tab-2-s4247-c4096 | queued | - | 0 | about 1-3 days with evaluations |
| e2placebo-l010-click-tab-2-s4247-c4096 | queued | - | 0 | about 1-3 days with evaluations |
