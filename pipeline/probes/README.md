# Probes

Standalone diagnostic scripts. Not part of the pipeline: they run outside
`training/` and `eval/`, answer one question each, and are kept because the
question recurs.

These are development tools, not prerequisites for the prepared
[E0-E2 campaign](../../docs/plans/e0-e2-campaign.md). Historical paths below
refer to the layout before the 2026-09-24 archive; run evidence moved under
`runs/archive/development-2026-09-24/`, and the diagnostic configs moved under
`configs/archive/development-2026-09-24/readiness/`. Source-bound probes require
their original source and layout; do not rerun old admissions against new code.

## `readiness.py` - staged experiment admission

Validates the historical cosine E1/E2/E3 diagnostic bundle, runs the local
gate, rejects stale captures, and inspects completed run artifacts. It admits
one next phase at a time and exits 2 while evidence is still missing.

```bash
cd pipeline
python -m probes.readiness \
  configs/readiness/g3-e1.yaml \
  configs/readiness/g3-e2.yaml \
  configs/readiness/g3-e3.yaml
```

Run only the experiment named by `Next phase`, with bounded evidence capture:

```bash
python -m training.train \
  --config configs/readiness/g3-e1.yaml \
  --eval --readiness-capture
```

Harvest that run and invoke the readiness command again before starting the next
arm. Assess completed captures inside the deployed GPU checkout so the controller
can reject evidence from an older installed stack; then harvest the run and report.
The full protocol and pass conditions are in
`docs/plans/experiment-readiness.md`.

## `bg_probe.py` - BrowserGym/MiniWoB difficulty probe

Legacy base-model difficulty diagnostic. Its displayed 40-80% band, greedy
decoding and per-turn budget describe the earlier probe; they do not admit an
experiment under the current pipeline. Use the fixed sampled-group screen in
`docs/plans/family-suitability.md` instead. Decision 0016 sets its current band
to 30-80% and retains explicit reward/cost variation and technical checks.

Results and interpretation: `pipeline/runs/browsergym_feasibility_findings.md`.

Runs in its own venv on the box, not the pipeline venv:

```bash
# MiniWoB HTML must be served first; browsergym-miniwob does not ship it.
cd /workspace/miniwob-plusplus/miniwob/html && python3 -m http.server 8080 &
/workspace/bgym-venv/bin/python bg_probe.py
```

`MAX_NEW` is the per-turn budget and is load-bearing. At 512 the probe reported
click-option at 0.10 with 17 of 20 episodes truncated; at 2048 the same task gives
0.50. Qwen3's thinking block costs about 300 tokens per turn and accumulates across
turns, so a budget that fits turn 1 will not fit turn 3.

## `env_check.py` - post-update env verification

Run after updating the OpenEnv clone. Starts each integrated env and does a real
`reset` over HTTP.

An import check is not sufficient: a core/env version skew imports cleanly and
fails at the first `reset` with
`TypeError: StepResult.__init__() got an unexpected keyword argument 'metadata'`.

Every env's `server/app.py` hardcodes port 8000 with no PORT variable, so servers
started back to back silently re-check whichever one already holds the port. This
script imports each `app` object and serves it on its own port instead of calling
`main()`.

```bash
/workspace/master-thesis-code/.venv/bin/python env_check.py
```

## `p2_compare.py` - pair probe arms on their training logs

Reads `train_log.json` from a base run and any number of arms and prints per-arm
step time, mean reward, clip rate and completion length, plus the paired
per-step reward difference against the base (same seed, so step k saw the same
questions in every arm) with a sign count and SE. The Phase-2 trainer-knob
probes are complete and their configs are archived. This command is retained
only to reproduce `runs/probe_p2_findings.md` from the historical logs:

```bash
python -m probes.p2_compare runs/probe-p2-base runs/probe-p2-liger runs/probe-p2-sleep
```

## `scale_memory_probe.py` and `fz4b.sh` - Qwen3-4B feasibility

`scale_memory_probe.py` replays one worst-case micro-batch (4,096 prompt plus
up to 4,096 trajectory tokens) through the trainer's memory path, without
vLLM or an environment, and reports peak allocated/reserved memory per length.
`--hold-gib` simulates a colocated engine. `fz4b.sh` drives the staged study in
`docs/plans/qwen3-4b-feasibility.md` and refuses busy GPUs.
