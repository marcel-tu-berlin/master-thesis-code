# Running

ALERT: 2026-12-17 17:31 UTC GPU 1 worker stopped at e2-email-inbox-noscroll-s4241-c4096: AssertionError('e2-email-inbox-noscroll-s4241-c4096 worker exited 1; queue stopped'). No restart; diagnosis needed.

ALERT: 2026-12-17 17:31 UTC GPU 0 worker stopped at e2-tic-tac-toe-s4245-c4096: AssertionError('e2-tic-tac-toe-s4245-c4096 worker exited 1; queue stopped'). No restart; diagnosis needed.

ALERT: 2026-12-17 17:31 UTC e2-email-inbox-noscroll-s4241-c4096 failed; queue stopped: AssertionError('Process exited 1; no retry')

ALERT: 2026-12-17 17:31 UTC e2-tic-tac-toe-s4245-c4096 failed; queue stopped: AssertionError('Process exited 1; no retry')

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-17T17:31:06+00:00 (box time)

Seed 3 (decision 0030), two workers in `/workspace/master-thesis-seed3-20261208/`:
GPU 1 `launch.py` on the frozen snapshots in `/workspace/master-thesis-seeds-20261025/`,
GPU 0 `launch_gpu0.py` on the copies in `gpu0/` (ports 8100/29502). Families are claimed in `claims/`.
System NVIDIA driver (580.196.07 since 2026-12-10, not pinned). Updated hourly by the
`local.seed3-monitor` launchd job; alerts in `pipeline/runs/seed3-20261208-ops/ALERTS.md`.
Pause a cell with `touch <pipeline>/runs/<run>/PAUSE`; continue by removing it and restarting
the launcher (LAB_NOTES, "Seed 3 with pause and continue").

Workers: GPU 1: stopped; diagnosis required. GPU 0: stopped; diagnosis required.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e2-email-inbox-noscroll-s4241-c4096 | failed; queue stopped | - | 1 | about 1-3 days with evaluations |
| e2placebo-l010-email-inbox-noscroll-s4241-c4096 | queued | - | 1 | about 1-3 days with evaluations |
| e0-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 3-6 h |
| e1-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2placebo-l010-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-tic-tac-toe-s4245-c4096 | failed; queue stopped | - | 0 | about 1-3 days with evaluations |
| e2placebo-l010-tic-tac-toe-s4245-c4096 | queued | - | 0 | about 1-3 days with evaluations |
