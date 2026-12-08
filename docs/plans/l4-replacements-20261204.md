# L4 replacements for the three RTX 4090 models

On 2026-12-04 the user requested fresh training on physical GPU 1 of
`gpu-l4` for the three completed RTX 4090 training runs. Each starts from
the original pinned Qwen3-1.7B base with a fresh LoRA adapter.

| Family | Seed | Arm | Original run | L4 run |
|---|---:|---|---|---|
| click-checkboxes-soft | 4232 | Relative successful-length cost, weight 0.1 | `e2-click-checkboxes-soft-s4232-c4096-home` | `e2-click-checkboxes-soft-s4232-c4096-l4` |
| click-checkboxes-soft | 4232 | Matched placebo, weight 0.1 | `e2placebo-l010-click-checkboxes-soft-s4232-c4096-home` | `e2placebo-l010-click-checkboxes-soft-s4232-c4096-l4` |
| tic-tac-toe | 4230 | Matched placebo, weight 0.1 | `e2placebo-l010-tic-tac-toe-s4230-c4096` | `e2placebo-l010-tic-tac-toe-s4230-c4096-l4` |

The launch configs differ from the frozen originals only in the run ID and
OpenEnv checkout path. The historical runtime sources match after accounting
for the two entry points that select the physical GPU. Each arm retains its
original E0 reference, 300 training updates and scheduled 200-episode
evaluations at steps 100, 200 and 300. The queue runs in table order and
stops on a worker or integrity failure. The original runs stay available
for the later decision about thesis reporting.

The local operations directory `pipeline/runs/l4-replacements-20261204-ops/`
holds `queue.json` with both sets of config hashes. The GPU deployment is
`/workspace/master-thesis-l4-replacements-20261204`. Its `RUNNING.md`
tracks the phases and PIDs. Each family's `pipeline/runs/<L4 run>/` contains
the training log, checkpoints, scheduled evaluations and technical receipt.

On December 4 the host updated its NVIDIA user-space packages to 580.196.07
while the kernel and active E2 training process continued using 580.178.04.
The user approved either driver and preferred the original version. Matching
580.178.04 libraries and utilities from the signed Ubuntu package index are
available to this campaign in a private directory. PyTorch, vLLM and NVML
identified the original physical L4 with those libraries.

The GPU-side `driver-handoff/` controller records health every 30 minutes.
If the original controller advances, it keeps ownership. If the first training
and all three evaluations exit successfully and only the NVML check in the
technical review fails, the handoff repeats that review with the matching
libraries. A passing review admits the two original placebo jobs in order.
The handoff keeps its own log and status. Other failures require diagnosis.

On December 5, checkbox E2 finished all 300 updates using 580.178.04. Each of
its three checkpoint evaluations used the same L4 and loaded the updated
580.196.07 user-space libraries. The original process exited successfully.
The original review stopped at its NVML query. The standby controller repeated
the technical review with 580.178.04, verified all 600 episodes, and launched
the checkbox placebo. The local operations receipt `driver-handoff/checkbox-placebo-launch.json`
confirms that the placebo loaded the same CUDA and NVML libraries as E2
training by version on the same physical GPU. The handoff's live state is in
`driver-handoff/RUNNING.md` on the GPU host.

On December 7 both checkbox runs had passed technical review and their
non-weight artifacts had been copied back and verified. The user released
both physical L4s. Tic-tac-toe training continues on GPU 1. GPU 0 evaluates
the saved step-100 and step-200 adapters as they become available. Both
workers use driver 580.178.04. Each has a separate OpenEnv server (training
on port 8000, concurrent evaluation on 8100). Their wall times include
shared host activity.

The evaluator checks each adapter against the training copy and all 200
episode seeds and initial observations against the original E0 reference.
It publishes each complete intermediate result under the checkpoint lock.
The training worker handles the final evaluation and any missing checkpoints.
The final technical review checks the physical GPU recorded for each phase.
The combined live table and half-hourly health records are in
`dual-gpu/RUNNING.md` and `dual-gpu/health.jsonl` on the GPU host.

## Completion

The final technical review passed on December 8 at 10:10 CET. All three
models completed 300 training updates. Each checkpoint at updates 100, 200
and 300 has 200 audited episodes, for 1,800 evaluations across the campaign.
GPU 0 evaluated the two intermediate tic-tac-toe checkpoints. GPU 1 trained
all three models and handled the other seven checkpoint evaluations.

All 30 non-weight files for each run were copied back and verified against
their SHA-256 digests. The adapters and training checkpoints are in the GPU
deployment. The technical receipts are in each local run directory under
`review.json`. The table records their digests for verification.

| Run | SHA-256 of technical receipt |
|---|---|
| Checkbox E2 | `a0859513f7a3163592031a22900619a2d80444f6112a938538073550e4bd9a77` |
| Checkbox placebo | `f6204bd0584b15f13bd223e7351d2544e8a59c97d05a506c5001f1fed8724b7f` |
| Tic-tac-toe placebo | `331631135543029b80967ba91e025ee23d5df02da1d381203c94d327873e8570` |

Scientific comparison with the RTX 4090 results and the thesis reporting
decision are pending.
