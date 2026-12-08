# Qwen3-4B feasibility study on the two L4s

**Status 2026-12-08.** Stage 0 and stage 1 done: one L4 is not enough in
colocate, the trainer alone fits at 8,192 context, so 4B training needs both
L4s (`pipeline/runs/qwen3_4b_feasibility_findings.md`). Stage 3 started on
GPU 0 and was stopped by user decision after about 14 minutes with no completed
cell. Stage 2, the rest of stage 3 and stage 4 were not run. Both GPUs went to
seed 3; 4B is to be consolidated at the end of the thesis only.

Prepared 2026-12-07 at the user's request after the supervisor meeting. It authorizes no 4B campaign: it answers whether one
is technically possible and what it would cost, so the user can choose between a
third 1.7B seed, a 4B replication, or both.

## Question

Can GRPO + LoRA train Qwen3-4B on the box under the unchanged decision-0025
protocol (4,096 trajectory tokens including feedback, 4,096 prompt tokens,
8,192 context, 8 turns), the unchanged recipe (bf16, LoRA r16/alpha 32 on all
seven projections, batch 4 x 8 rollouts, micro-batch 1, 300 updates, dapo,
naive_sum, scale_rewards none, token_truncate IS correction), and with enough
GRPO signal left on the five thesis families?

Three gates, from the research-question thread:

1. **Fits.** The 10-update probe completes with sampled peak memory at least
   1.5 GiB below the card on both GPUs and no OOM.
2. **Signal.** At least two of the five families have 4B E0 success below 90%
   on the 200 held-out questions of the 1.7B first-seed E0 (the existing
   success-headroom rule in `docs/plans/family-suitability.md`).
3. **Cost.** The measured step time gives a forecast per arm that the user can
   set against the data freeze (2027-01-17) and a third 1.7B seed.

## What the numbers already say (estimates, not measurements)

Qwen3-4B: 4.0B parameters with tied embeddings, 36 layers, hidden 2560, 32
query and 8 KV heads of 128, intermediate 9728, vocab 151,936 (dimensions to be
confirmed by the probe's own `model_dims` record). Qwen3-1.7B for comparison:
28 layers, hidden 2048, same KV heads and vocab.

| Item | 1.7B | 4B |
|---|---:|---:|
| bf16 weights | 3.2 GiB | 7.5 GiB |
| KV cache per token (bf16) | 112 KiB | 144 KiB |
| KV for one 8,192-token sequence | 0.88 GiB | 1.13 GiB |
| LoRA r16 parameters | 17.4 M | 33.0 M |

The 1.7B KV figure matches the measured flight failure (3.06 GiB for 28,672
tokens). The LoRA count formula reproduces the documented 17 M for 1.7B
(`tests/test_scale_memory_probe.py`).

**One L4 is not enough in bf16.** Colocate keeps two weight copies (trainer
and vLLM): 15 GiB, plus KV, the engine and the CUDA context, about 18 GiB
before any backward. The 1.7B update already needs roughly 11-13 GiB beyond its
weights at 8,192 context (the 9,216-context inbox OOM held 19.8 GiB and asked
for 2.9 GiB more; sampled peaks of the catalog screen were 20.0-20.3 GiB of
22.5). So 4B colocate is short by roughly 6-9 GiB. The only one-card routes
change the protocol: 4-bit QLoRA (precision differs from every 1.7B arm and
needs its own trainer/sampler consistency check, IMPROVEMENTS.md) or vLLM sleep
mode (decisions 0011/0013 found semantic failures). Stage 1 measures this
directly instead of relying on the estimate.

**Two L4s: vLLM server on one card, trainer on the other.** The trainer card
holds 7.5 GiB of weights, under 0.5 GiB of LoRA state and the update, so the
estimate is 20-23 GiB peak. That is tight against 22.0 GiB usable, which is why
stage 1 exists. The vLLM card holds 7.5 GiB of weights and about 10 GiB of KV
at `gpu_memory_utilization 0.85`, room for about nine full-length sequences at
once (1.7B colocate fits about two).

**Consequence for planning.** A 4B training arm occupies both L4s for its whole
run. It cannot run beside a 1.7B seed-3 arm. 4B E0 evaluation uses
HF generation on one card (7.5 GiB weights plus 1.1 GiB KV), so E0 screens can
run on either card, and two in parallel.

## Code prepared for server mode (default behaviour unchanged)

- `model.vllm_mode: server` with `vllm_server_port`, `vllm_group_port` and
  `vllm_server_gpu` (`training/config_schema.py`, `training/grpo_runner.py`).
  Absent key means colocate, as in every existing config.
- **TRL 1.6.0 server mode silently corrupts multi-turn rollouts.**
  `VLLMGeneration.generate` keeps `prompts[::num_generations]` and samples
  `num_generations` continuations of each, and `_generate_single_turn` passes
  `num_generations` (8) for post-tool turns too. With eight different
  histories, slot 0's history would be continued for slots 0-7. Nothing errors.
  TRL fixed it in 1.14 (`num_generations=1` from the tool loop); our
  `environment_tool_call_loop` is a copy of the 1.6 loop and had the same call.
  `training/vllm_server_mode.py` sets the group size to 1 for post-tool turns in
  server mode only, and refuses a first-turn group whose eight reset prompts
  differ (the dedup would otherwise hide a non-deterministic reset).
- In server mode TRL 1.6 uses `max_position_embeddings` (40,960) as the context
  ceiling in the tool loop; colocate uses the engine's 8,192. The server path
  now reads the configured `vllm_max_model_length` (= `max_seq_length`), so
  feedback is dropped at the same length in both modes. The server must be
  started with `--max_model_len 8192` (`probes/fz4b.sh serve` does).
- The cost ledger counts the server card: `measure_phase(...,
  external_gpus=[vllm_server_gpu])` records `allocated_gpu_count: 2`.
- GPU selection uses the repository's `CUDA_VISIBLE_DEVICES` convention
  (default GPU 1); the scripts here set it per stage.
- Tests: `tests/test_vllm_server_mode.py` (fails without the loop change),
  `tests/test_scale_memory_probe.py`. `grpo_runner` imports TRL, which the CPU
  test venv does not carry, so the `_grpo_config` server kwargs and the
  first-turn guard are first exercised by stage 2.

Remaining known differences between server and colocate, to record with any
4B result: the server samples `n=8` per request instead of eight requests, uses
vLLM's default `max_num_batched_tokens` instead of 4,096, and its own sampling
seed. None changes the sampling distribution; the IS correction still applies.

## Stages

Scope approved 2026-12-08: stages 0, 1 and 3 on GPU 0, in parallel with the
1.7B seed-3 runs on GPU 1. Stage 2 needs both cards and is not run now. After
stage 3, GPU 0 goes to seed 3. The 4B study runs from its own checkout,
`/workspace/master-thesis-code-fz4b`, so its code sync never touches the live
seed-3 checkout.

Every stage refuses a GPU with a compute process on it. Add a RUNNING.md row
before each stage; delete it after harvest. Sync the whole `pipeline/` tree
first. Record GPU-hours in each stage's output.

0. **Preflight and pin** (no GPU). `probes/fz4b.sh preflight`, then
   `probes/fz4b.sh revision` on the box: it downloads Qwen3-4B and prints the
   commit. Write that SHA into the six configs in the repository, commit, sync.
   The configs refuse to validate while the placeholder is in place.
1. **Trainer memory** (one free card, ~15 min). `probes/fz4b.sh memory <gpu>`
   runs `probes/scale_memory_probe.py` twice: the trainer card alone, and the
   same with a 10 GiB block held to simulate a colocated engine. It replays one
   micro-batch at 4,096 + 1,024/2,048/4,096 tokens through TRL's own
   `selective_log_softmax` path with gradient checkpointing and a fused AdamW
   step. Decision: `fits` on the trainer layout -> stage 2. `tight` -> stage 2
   still, but expect the probe run to decide. `does_not_fit` -> stop and bring
   the fallbacks below to the user. The colocate result documents whether one
   card is ruled out by measurement.
2. **Training probe** (both cards, estimate 1-2 h). `probes/fz4b.sh serve 0`
   in one session, then `probes/fz4b.sh probe-train 1`. Config
   `fz4b-probe-e1-inbox.yaml`: the inbox E1 recipe, Qwen3-4B, fresh seed 4290,
   10 updates, no eval. Inbox came closest to the 1.7B memory limit. Run
   `probes/fz4b.sh watch runs/fz4b-memory/probe-smi.csv` alongside. Pass:
   10/10 updates, no OOM, sampled peaks on both cards below 20.5 GiB, no
   refusal from the first-turn guard (it raises), the observed groups show
   distinct post-tool histories per slot, and the ledger shows two allocated
   GPUs. Output: seconds per update, split into
   generation and training from the trainer log.
3. **E0 screen** (one card per family, estimate 6-9 h each).
   `probes/fz4b.sh e0 <gpu> <family>` for the five families. Same seeds and
   offsets as the retained first-seed 1.7B E0, so every episode pairs with a
   1.7B episode. This stage can start before stage 2 and use whichever card
   frees first; it is independent of the training layout.
4. **Write-up.** `pipeline/runs/qwen3_4b_feasibility_findings.md`: the three
   gates, measured memory and step time, the cost forecast per arm and per
   family (E0 + E1 + E2 + placebo), the paired 4B-vs-1.7B E0 table, and the
   server/colocate differences above.

## Fallbacks if the trainer card does not fit

Each is a protocol change and needs the user's decision before use:

- 4-bit base weights on the trainer only (QLoRA), vLLM in bf16: about 5 GiB
  saved; precision then differs between sampler and trainer and from all
  1.7B arms.
- A shorter trajectory or context budget: breaks comparability with every
  1.7B result (decision 0025).
- A chunked or fused logits/log-prob path (for example Liger): decision
  0011 found semantic failures with the earlier Liger path; it would need
  requalification.

## Cost forecast, to be replaced by stage 2

1.7B arms took 23-35 training GPU-hours for 300 updates on one card. For 4B,
the update costs about 2.3x the FLOPs, while generation reads 2.3x the weights
per token but runs about four times as many sequences at once on the server
card. A rough range is 1.5-2.5x the 1.7B wall time, 35-85 hours per arm on
both cards (70-170 allocated GPU-hours). A family quartet (E0 + E1 + E2 +
placebo, with thirds checkpoint evaluation) would take one to two weeks of the
whole box. Stage 2 replaces this range with a measurement.

## Not in scope

No 4B campaign, no new families, no budget changes, nothing on GPU while the
L4 replacement runs are active. The 4B lineage is the post-trained `Qwen/Qwen3-4B`
(registry comment), matching the 1.7B lineage and its tool-calling template.
