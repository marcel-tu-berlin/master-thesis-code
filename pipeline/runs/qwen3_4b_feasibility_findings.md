# Qwen3-4B feasibility: trainer memory on one L4

Measured 2026-12-08 on gpu-l4, physical GPU 0 (NVIDIA L4, 22.03 GiB usable).
Plan: `docs/plans/qwen3-4b-feasibility.md` (stage 1). No 4B training ran.

## Question

Does GRPO + LoRA on Qwen3-4B fit one L4 under the decision-0025 budgets
(4,096 prompt tokens, 4,096 trajectory tokens, 8,192 context), with the
unchanged recipe (bf16, LoRA r16 / alpha 32 on all seven projections,
micro-batch 1)?

## Method

`probes/scale_memory_probe.py`, run by `probes/fz4b.sh memory 0`. One
micro-batch of random token ids at 4,096 prompt tokens plus 1,024, 2,048 and
4,096 completion tokens, through the TRL 1.6.0 log-prob path
(`selective_log_softmax`, `logits_to_keep`, entropies under no_grad), with
gradient checkpointing (use_reentrant=False), backward, and a fused AdamW step
on the LoRA parameters. Two layouts:

- **Trainer only**: the card holds only the policy and its update (vLLM server
  on the other card).
- **Colocate simulation**: the same, with 10 GiB allocated first to stand in for
  a colocated vLLM engine (bf16 weights 7.5 GiB, one 8,192-token KV cache
  1.1 GiB, engine overhead about 1.4 GiB).

A verdict is `fits` when the peak is at least 1.5 GiB below the card, `tight`
when it is inside that margin, and `does_not_fit` on OOM.

## Results

| Layout | Context (prompt + completion) | Peak allocated | Peak reserved | Seconds | Verdict |
|---|---|---:|---:|---:|---|
| Trainer only | 4,096 + 1,024 | 10.34 GiB | 10.77 GiB | 13.6 | fits |
| Trainer only | 4,096 + 2,048 | 12.02 GiB | 12.15 GiB | 16.6 | fits |
| Trainer only | 4,096 + 4,096 | 15.29 GiB | 15.47 GiB | 23.5 | fits |
| Colocate sim (10 GiB held) | 4,096 + 1,024 | 20.34 GiB | 20.77 GiB | 13.7 | tight |
| Colocate sim (10 GiB held) | 4,096 + 2,048 | 21.31 GiB | 21.47 GiB | 2.5 | does_not_fit (OOM asking 594 MiB with 393 MiB free) |

The colocate probe stops at the first OOM, so 4,096 + 4,096 was not run there.

Model as loaded: 36 layers, hidden 2,560, intermediate 9,728, 32 query / 8 KV
heads of 128, vocab 151,936, tied embeddings; 33,030,144 trainable LoRA
parameters; 7.62 GiB allocated after load (17.62 GiB with the 10 GiB block).
Stack: torch 2.10.0+cu130, transformers 5.12.0, trl 1.6.0, peft 0.19.1.
Revision: `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`.
Raw records (gitignored, local and on the box): `runs/fz4b-memory/trainer-gpu0-20261208T155506Z.json`
and `runs/fz4b-memory/colocate-sim-gpu0-20261208T155506Z.json`.

Driver: the host's NVIDIA user-space libraries were 580.196.07 while the kernel
module was 580.178.04 (upgraded 2026-12-08 06:37, no reboot). Every 4B process
used the private 580.178.04 libraries in
`/workspace/master-thesis-l4-replacements-20261204-driver/extracted` via `PATH`
and `LD_LIBRARY_PATH`; the probe process mapped libcuda and libnvidia-ml
580.178.04 and had `CUDA_VISIBLE_DEVICES=0`.

## Conclusion

One L4 is not enough in colocate: with a colocated engine's memory held, the
update already runs out of memory at 4,096 + 2,048 tokens. The trainer alone
fits the full 8,192-token context at 15.29 of 22.03 GiB. Qwen3-4B training
therefore needs both L4s, one running the vLLM server and one the trainer, and
cannot run beside a 1.7B worker.

## Caveats

- Random tokens and one micro-batch. This is not a training run: real
  rollouts, the vLLM server card's memory and step time are unmeasured. A real
  4B run would still need the 10-update training probe (plan stage 2).
- Any future 4B training in server mode depends on the TRL 1.6.0 multi-turn
  fix in `training/vllm_server_mode.py`. TRL 1.6.0 server mode continues slot
  0's history for the whole group after a tool turn, without error; the patch
  and its regression test (`tests/test_vllm_server_mode.py`) are described in
  the plan and in LAB_NOTES.

## E0 screen: started and stopped, no result

Stage 3 (4B E0 on the five families) started on GPU 0 at 2026-12-08 15:56:37
UTC with `fz4b-e0-email-inbox-noscroll-s4021-c4096` and was stopped by user
decision at 16:10:14 UTC (SIGTERM), after about 13.6 minutes and 11 of 200
episodes. No cell completed, so there is no 4B E0 result. The cell's cost
ledger holds only its start event; the aborted cell used about 0.23 GPU-hours
(one L4, 15:56:37 to 16:10:14). The memory stage itself took about 1.5 minutes
(15:55:06 to 15:56:36). The partial run directory and `runs/fz4b-run.log` are
kept locally (gitignored) and on the box.
