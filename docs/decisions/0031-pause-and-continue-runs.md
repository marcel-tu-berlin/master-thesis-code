# Runs may be paused and continued to free a GPU

Decided 2026-12-10 by the user, relayed by the project coordinator with the
user's own message: from now on one or both L4s must sometimes be freed at a
few hours' notice for another student. The user asked for a pause and continue
mode that keeps every training and evaluation logic unchanged, needs only a
basic test now, and treats bit-identity as irrelevant ("Das muss nicht bitgleich
sein").

What it is (`pipeline/training/pause.py`): `runs/<exp>/PAUSE` stops training
after the running optimizer step with a full checkpoint, and stops evaluation
between two episodes. `training.train --resume` continues from the newest
checkpoint, scheduled and E0 evaluations continue their finished episodes, and
`training.batch` does both by itself. Any free GPU may continue a run. Training also keeps a rolling safety
checkpoint every 5 steps (added 2026-12-10 on the user's request, so an
unannounced restart loses at most about 40 minutes). Each
pause is logged in `runs/<exp>/pauses.jsonl`; the cost ledger keeps every
attempt.

What it means for the study:

- A paused and continued cell is a cell that ran as specified. It is not a
  technical failure under rule 3 of the seed-3 preregistration and is not
  rerun. The same holds for a crashed cell that is continued from its last
  checkpoint once the cause is fixed. The preregistration's analysis rules are
  unchanged.
- A continued run is not bit-identical to an uninterrupted one: vLLM sampling
  and the placebo shuffle restart from fresh random state. Prompt order,
  optimizer, scheduler and step count continue unchanged (checked on CPU with
  TRL 1.6 / transformers 5.12). Runs were never bit-reproducible, so the thesis
  claims nothing that depends on it.
- Same hardware class still applies: continue only on the L4s.

Seed 3 runs on frozen snapshots that predate this mode. It reaches a snapshot
only when that worker is next restarted, as a documented worker variant (like
the GPU 0 patch of decision 0030).
