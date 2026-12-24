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
  restarts from fresh random state. Optimizer, scheduler, step count and
  (since 2026-12-11) the placebo shuffle continue unchanged (checked on CPU with
  TRL 1.6 / transformers 5.12). Runs were never bit-reproducible, so the thesis
  claims nothing that depends on it.
- The order of the training questions does not continue unchanged. After the
  resume at update 270, the seed-3 E2 runs on email-inbox-noscroll (s4241) and
  tic-tac-toe (s4245) received the remaining training questions in a different
  order (shown for updates 291 to 300). The two runs are kept as they are.
- Same hardware class still applies: continue only on the L4s.

Seed 3 runs on frozen snapshots that predate this mode. It reaches a snapshot
only when that worker is next restarted, as a documented worker variant (like
the GPU 0 patch of decision 0030).

## Addendum 2026-12-10: seed 3 redeployed with this mode

The user asked to stop both seed-3 workers ahead of a possible server restart
(the two E2 cells had no checkpoint) and to continue seed 3 with this mode. Both
E2 cells restarted from step 0 under their original run IDs; the partial
directories hold no result and are archived, not reused. The snapshots received
only the pause and rolling-checkpoint code; worker and launcher changes are
limited to continuing an existing cell, treating exit 75 as paused, and
accepting paused attempts in the technical review. Every other check stays.
Details and commands: LAB_NOTES, "Seed 3 with pause and continue".

## Addendum 2026-12-11: placebo runs continue their shuffle

Before this change a resumed placebo restarted its shuffle from the seed. Now the
first reward call after a resume skips the shuffles of the steps already taken
(`global_step` from the trainer state times the groups per step). A shuffle's
RNG use depends only on the list length, so the stream equals the uninterrupted
one exactly, without a saved RNG state, and an uninterrupted run is unchanged.
It relies on one reward call per optimizer step (`num_iterations: 1`, which the
group observation already requires). `test_placebo.py` compares it with the
replay the frozen seed-3 check uses, for resumes at steps 0, 5, 100 and 290. No
placebo has been paused and resumed on a GPU yet. Seed-3 scope: last addendum of
[decision 0030](0030-seed3-reopens-round-2.md).
