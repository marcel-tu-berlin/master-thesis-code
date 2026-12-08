# Running

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-08T16:18:14+00:00 (box time)

Seed 3 (decision 0030), two workers in `/workspace/master-thesis-seed3-20261208/`:
GPU 1 `launch.py` on the frozen snapshots in `/workspace/master-thesis-seeds-20261025/`,
GPU 0 `launch_gpu0.py` on the copies in `gpu0/` (ports 8100/29502). Families are claimed in `claims/`.
Driver 580.178.04 via the private libraries (`driver-env.sh`). Preregistration
sha256 a06db8e4710fef5d0206d2d7942b52a3e2e590ecda45d2a6fc8bb6032c13a36a.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e0-read-table-2-s4018 | eval (E0), started 15:59 UTC | 3566400 (launcher 3566375) | 1 | about 3-6 h, done roughly 19:00 to 22:00 UTC |
| e0-click-tab-2-s4247-c4096 | eval (E0), started 16:13 UTC | 3573758 (launcher 3573744) | 0 | about 3-6 h |
| 18 further seed-3 cells | queued, families claimed as each worker frees up | - | 0 and 1 | about 14 days in total, done roughly 2026-12-22 |
