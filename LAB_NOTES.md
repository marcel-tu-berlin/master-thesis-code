# Lab notes

Everything learned on the GPU box that is not a live run: operational rules, launch
checklists, traps that have already cost time, standing design decisions, and the
narrative history of runs that shaped them.

`RUNNING.md` is the live table of what is executing right now, and nothing else. This
file is where the knowledge goes. Per-run numbers stay in `pipeline/runs/*_findings.md`;
what is here is the reasoning around them.

Sections below run operations first, then decisions, then history in roughly reverse
chronological order.

Historical `pipeline/runs/<path>` references below moved unchanged to
`pipeline/runs/archive/development-2026-09-24/<path>`. See the archive README;
do not follow old launch commands as the current protocol.

**Operations**
- [Before any browsergym launch](#before-any-browsergym-launch)
- [Box state - read before the next run](#box-state---read-before-the-next-run)
- [Traps that have each cost real time](#traps-that-have-each-cost-real-time)

**Standing decisions**
- [Contract a new OpenEnv env must meet](#contract-a-new-openenv-env-must-meet)
- [Standing rule: batch_size 4 everywhere](#standing-rule-batch_size-4-everywhere)
- [Standing rule: recipe defaults since 2026-08-24](#standing-rule-recipe-defaults-since-2026-08-24)
- [Before the E2 / E3 arms - two knobs checked against e27's real numbers](#before-the-e2--e3-arms---two-knobs-checked-against-e27s-real-numbers)

**Run history**
- [Harvested](#harvested)
- [Killed](#killed)
- Then the narrative record, newest first, from the poly cosine re-run through the
  batch_size root cause, the e27 baseline saga, and the two e28 kills.

## Pause and continue a run, 2026-12-10

Decision 0031. Free a GPU without losing the run (from `pipeline/` of the
checkout or snapshot that runs it):

    touch runs/<exp>/PAUSE      # training: after the running step (about 8-9 min
                                # on seed 3), with a checkpoint; eval: after the
                                # running episode. The process exits with code 75.
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader

Stop the launcher of that card first if it would otherwise start the next cell.
A phase that starts while PAUSE exists exits at once (code 75), and
`training.batch` stops on 75 without retry. To continue, on any free L4:

    rm runs/<exp>/PAUSE
    CUDA_VISIBLE_DEVICES=<0|1> OPENENV_SERVER_PORT=<8000|8100> MASTER_PORT=<29501|29502> \
      ../.venv/bin/python -m training.train --config runs/<exp>/config.yaml --resume --eval --observe-groups
    # eval only: python -m eval.runner --config runs/<exp>/config.yaml

or rerun the same `training.batch` command, which adds `--resume` by itself.
A hard kill or reboot also works: training saves a rolling safety checkpoint
every 5 optimizer steps (about 40 min on seed 3, a few seconds to write; set
`PIPELINE_SAVE_EVERY`, 0 disables), keeps only the newest one besides the
planned 100/200/300, and `--resume` continues from the newest checkpoint.
Checkpoint evaluations still use 100/200/final only.

Verified on CPU (TRL 1.6 GRPO with PEFT: same prompt order, optimizer,
scheduler and RNG after resume) and on the box on 2026-12-10 with vLLM colocate
and BrowserGym, throwaway IDs `pausetest-*` in the main checkout: a smoke
training paused on GPU 1 (exit 75, checkpoint, `pauses.jsonl`) and finished on
GPU 0; a SIGKILL of the whole training group after a checkpoint resumed with a
continuous train log and group observations (steps 1-3); a real checkpoint
evaluation paused after 2 of 4 episodes and continued episodes 2-3, then
published all reports. A checkpoint is 211 MB and takes about 0.6 s to write.
Paused and killed attempts stay in the cost ledger as failed or unfinished.

Trap: a `--smoke` checkpoint evaluation cannot be continued. The smoke guard
sees the paused stage's episodes without a report and refuses. Real runs are
not affected; give a smoke test a fresh experiment ID instead.

### Seed 3 with pause and continue (since 2026-12-10)

Both workers were stopped at 13:46 UTC ahead of a possible server restart and
restarted at 14:09 UTC with this mode. The two E2 cells had no checkpoint
(steps 31 and 21) and restarted from step 0 under the same run IDs. Their
partial directories, worker logs and the launcher state files are in
`/workspace/master-thesis-seed3-20261208/archive-stopped-20261210/`.

`make_pause.py` in that directory did the redeployment and records it:
originals in `pre-pause/`; snapshot code patched with only the
`pipeline/training` + `pipeline/eval` diff of 7923fc5 and 381dbb9 (`snap.diff`);
new source hashes in `gpu1/pause-patch.json` and `gpu0/pause-patch.json`, which
the workers merge into the frozen manifest hashes; a GPU 1 worker variant in
`gpu1/worker.py` (the frozen `worker.py` and the manifests are untouched); all
worker and launcher changes in `pause.diff`. `preflight_pause.py` passed for all
nine snapshots (logs `preflight-pause-*.log`).

What the workers and launchers now do:

- **Do not pause the training of the table and tabs placebos**
  (`e2placebo-l010-read-table-2-s4018`, `e2placebo-l010-click-tab-2-s4247-c4096`).
  Nothing prevents it; see the placebo note below. Check `status.json` /
  `status-gpu0.json` first. All other cells, placebos included, can be paused.
- Pause a cell: `touch <pipeline>/runs/<run>/PAUSE`, where `<pipeline>` is
  `/workspace/master-thesis-seeds-20261025/<family>/pipeline` for a GPU 1
  family and `/workspace/master-thesis-seed3-20261208/gpu0/<family>/pipeline`
  for a GPU 0 family (see `claims/`). The worker records the cell as `paused`
  and the launcher stops with status `paused`, so the card is free. A paused
  cell is not a failure.
- Continue: `rm` the PAUSE file, then start that card's launcher with the
  restart command in `docs/plans/seed3-20261207.md`. The launcher continues
  the families this card claimed, skips cells with a valid review, and the
  worker continues an existing run directory (`--resume`, or evaluation only
  once `checkpoint-final` exists).
- After an unannounced reboot: the same restart. At most the steps since the
  last rolling checkpoint (5) are lost. Exception: if the table or tabs
  placebo was training, patch its stopped snapshot first (placebo note below).
- The technical review accepts paused or killed attempts beside the planned
  complete ones (one train plus three evaluations, or one E0 evaluation).
- A seed-3 cell continues on the card of its worker. Moving it to the other
  card would need the other tree's snapshot and ports and is not wired.

Placebo note (2026-12-11, decisions 0030 and 0031): the frozen technical check
replays the placebo shuffle without a break from step 1. `placebo.py` now
continues that stream after a resume. `deploy_placebo.py` put the new file into
the inbox, checkbox and ttt snapshots of both trees and added its hash for those
families to both `pause-patch.json` files (originals in `pre-placebo/`);
`verify_placebo.py` passed the worker's binding check (without its idle-GPU part,
because cells were running) and the resumed-stream replay there, and the binding
check for table and tabs. Those two keep the old code: a placebo resumed on it
would fail the check at the next recorded step. If one is interrupted anyway, do
not start the launcher yet: deploy the file to that stopped snapshot the same way
(adjust `FAMILIES` and the claims assertion), then continue. Never patch a
snapshot while a cell of that family runs; the final review checks its hashes.

Inbox audit (2026-12-13, decision 0030 addendum): `audit-fix/deploy_audit.py`
installed the container-click addition in the GPU 1 inbox snapshot and lets
`gpu1/worker.py` merge `gpu1/audit-patch.json` into the manifest's bound files;
`audit-fix/review_only.py <queue index>` reruns only the technical review of an
E0 cell. A failed integrity check still stops the worker and its queue.

Trace audit (2026-12-15, decision 0030 addendum): from inbox placebo (GPU 1) and
tic-tac-toe placebo (GPU 0) on, and for all checkbox cells, a trace-audit finding
no longer stops the queue: the worker writes `review_findings.json`, marks
`review.json` with `trace_audit: findings pending` and the launcher continues.
Every cell started before keeps the hard-stop audit. The monitor puts each pending
cell into RUNNING.md as `ALERT: ... review pending: <run> trace-audit findings:
<rule> (<n> episodes)`. If one looks critical, pause the card's running cell on the
box with `nonblocking/pause_gpu.sh <0|1>` (`--dry` shows the path) and ask the user.
To resolve a finding: fix the audit as on 2026-12-13, move `review.json` and
`review_findings.json` of that cell aside, and rerun `audit-fix/review_only.py
<queue index>`; resolve every pending cell before the blind analysis.

Checkbox placebo on GPU 0: the last seed-3 cell (`e2placebo-l010-click-checkboxes-soft-s4243-c4096`,
queue index 31) runs on GPU 0 while checkbox E2 runs on GPU 1. It depends on E0 only (its
reference report); its config is byte-identical to the GPU 1 snapshot's. On the box:
`launch_cell31_gpu0.py` (a copy of `launch_gpu0.py` restricted to index 31, status in
`status-gpu0.json`) starts `gpu0/worker_cell31.py` (the GPU 0 worker, which here does not wait
for E2's review; E0 and E1 reviews are still required) in `gpu0/checkbox/pipeline/`, where
the seed-3 checkbox E0 and E1 runs were copied. `gpu1/worker.py` returns "paused" for index
31, so the GPU 1 launcher ends as `paused` after E2 instead of starting the placebo, also after
a restart. Files, the setup script and the original GPU 1 worker are in `placebo-gpu0/`.
The monitor finds a cell on the other card when its claimed card has no run folder for it.

The hourly monitor `local.seed3-monitor` is unloaded since all 20 cells are harvested; its
plist and script are kept. Reload with `launchctl bootstrap gui/$(id -u)
~/Library/LaunchAgents/local.seed3-monitor.plist`.

Monitoring (2026-12-13): the GPU 1 stop of 2026-12-13 06:17 UTC sat for 16 h
because alerts only went to `ALERTS.md` and a macOS notification. Since then the
hourly Mac heartbeat (`monitor.py`) also writes every active problem alert as an
`ALERT: <UTC time> <cause>` line at the top of RUNNING.md and commits and pushes
RUNNING.md as soon as an alert is raised or cleared (family-complete notices are
not problems and stay out). It pushes at least every 6 h even when nothing
changed, so a stale `Updated:` stamp on GitHub means the Mac check itself is not
running (Mac asleep or off, or VPN down: after 3 failed SSH checks it pushes an
`ALERT:` line for that too). A cloud check reads RUNNING.md on GitHub every hour
and tells the user.

Since the 2026-12-10 reboot seed 3 runs on driver 580.196.07 with the system
libraries; the driver and kernel versions are recorded, not asserted (decision
0030 addendum, `make_driver.py`). After any reboot, restart the MiniWoB server
first: `cd /workspace/miniwob-plusplus/miniwob/html && setsid nohup python3 -m
http.server 8080 --bind 127.0.0.1 > /tmp/miniwob-http.log 2>&1 < /dev/null &`.

## Offline off-target definition version 2, 2026-11-03

The bounded code review found two batch-related coverage gaps. The offline
module now checks later tic-tac-toe clicks against the board already visible
at batch commitment, and compares every answered action with all errors from
the immediately preceding turn. Same-turn actions still cannot use same-turn
feedback. Missing feedback remains unknown unless a recorded match proves an
event. The exact definitions and denominators live in `pipeline/offtarget/README.md`.

This changes the counts and opportunities of `occupied_cell_at_decision` and
`repeat_after_error_feedback`; outputs carry definition version 2. Version 1
reports under `pipeline/runs/offtarget-v1-20261015-reconciled/` remain valid only
under their original definitions and cannot supply version 2 comparisons.
Recompute both arms into a new directory before using the expanded metrics.
No training result, native evaluation, campaign audit or raw trajectory is
invalidated or changed. The saved-corpus check compares occupied-cell events
with its historical auditor only on the explicitly named first-action subset;
regression tests cover the additional batch positions and unknown feedback.

## Five-family seed replication, 2026-10-25

Decision [0029](docs/decisions/0029-five-family-seed-replication.md) records the
new authorization. The plan in `docs/plans/seed-replication-20261025.md` fixes
40 cells on L4 GPU 1, automatic advancement, and desktop exclusion. Separate
family snapshots preserve historical runtime semantics; no old run is restarted.

The first controller bootstrap on 2026-10-26 stopped at the port check before
creating any experiment directory or starting computation. Native-reset preflight
can leave TCP TIME_WAIT sockets; a plain bind mistakes those for an active server.
The operations checker now sets SO_REUSEADDR, matching the Linux server bind,
while still rejecting a live listener. The regression failed before and passed
after on both Mac and L4. The failed bootstrap is preserved in
`pipeline/runs/seed-replication-20261025-ops/bootstrap-attempt-1/` and its remote
counterpart. All 40 run directories were absent, the controller was dead and
GPU 1 was empty before archiving its startup markers for a fresh launch.

## TU VPN route without an interface address, 2026-10-14

Repeated SSH checks returned `Can't assign requested address`, including outside
the sandbox. DNS resolved normally. The route to the GPU host still used the
TU network via utun9, but that interface had neither IPv4 nor IPv6 addresses.
A direct TCP check to the GPU failed with errno 49 while the Internet control
at 1.1.1.1:443 connected. A present tunnel route alone therefore does not prove
that the VPN works. Request a TU VPN reconnect; do not infer a GPU crash or
restart experiments. Preserve the last box-verified RUNNING.md until SSH returns.
Evidence: `pipeline/runs/click-checkboxes-soft-campaign-s4232-ops/monitor-check-20261014T061720Z.json`.

The same condition recurred on 2026-10-19 during placebo monitoring: the GPU
route selected utun9, but that interface had no IPv4 or IPv6 address. Home
remained reachable. Requested a TU VPN reconnect and retained the last verified
L4 snapshot; no experiment was restarted. Evidence:
`pipeline/runs/placebo-l010-20261018-ops/monitor-check-20261019T194139Z.json`.

## Parallel family deployment, 2026-10-13

The October training and evaluation entry points forced physical GPU 1 even
when the launcher selected GPU 0. The parallel checkbox run used the isolated
deployment described in `docs/plans/click-checkboxes-soft-family-extension.md`.
Its source hashes and exact patch are frozen in its operations directory.
Since 2026-12-07 both L4s are available. The current entry points honor the
launcher's device selection. Concurrent jobs can override the OpenEnv port
with `OPENENV_SERVER_PORT` while retaining their frozen experiment configs.
Never sync a new source tree into a live campaign's frozen deployment.
The pinned TRL respects a supplied MASTER_PORT; vLLM chooses free network ports
and unique IPC paths. This campaign reserves a separate environment port,
MASTER_PORT and IPC directory, sharing the pinned dependencies and static HTML.

Two single-campaign mirrors each replacing RUNNING.md would hide the other run.
The per-campaign mirrors now save local snapshots; the checkbox operations
`monitor_parallel.py` harvests both and atomically publishes the combined local
file. Each isolated remote RUNNING.md describes only its own deployment.
The one hourly app heartbeat monitors both independent controllers. Separate
GPUs prevent GPU-memory contention; shared host resources can still affect costs.

Read-only GPU history findings are retained in
`pipeline/runs/click-checkboxes-soft-campaign-s4232-ops/gpu0-usage-evidence.json`.
Existing thesis cost ledgers establish earlier GPU-0 use, but neither directory
modification times nor absent accounting establish when another developer used it.

## NVIDIA update during a campaign, 2026-10-11

Ubuntu unattended-upgrade changed the GPU host's NVIDIA packages during E1.
The loaded kernel module stayed old until reboot. Existing training completed,
and fresh PyTorch CUDA computation still worked, but a fresh vLLM process could
not detect its GPU platform because NVML rejected the version mismatch.
Do not equate a successful PyTorch tensor test with working vLLM startup, or
bypass the GPU preflight based on that test. Coordinate driver maintenance and
reboots with the host administrator between campaigns. The Python lockfile and
environment stamp do not freeze host driver packages. Evidence and the exact
timeline are in `pipeline/runs/tic_tac_toe_s4230_e1_findings.md`.

The user rebooted the host on 2026-10-11. Driver 580.178.04 and kernel
6.8.0-146 then passed fresh CUDA and vLLM checks. E2 continues under a separately
bound post-reboot manifest; E0/E1 retain their original proofs. The Python packages,
pipeline source, model, recipe and budgets did not change. Restarting the pinned
MiniWoB static server was required after reboot.

The same mismatch recurred on 2026-12-04 during the checkbox E2 L4 replacement.
For a running kernel, a campaign can extract its matching NVIDIA compute
libraries and utilities into a private directory. Verify the package digests
against Ubuntu's signed index and scope the library path to the new processes.
Check the physical GPU UUID and actual loaded libraries in the training PID.
The [replacement plan](docs/plans/l4-replacements-20261204.md) records which
processes used each library version and how the queue advanced.

## Campaign notification checks, 2026-10-12

The tic-tac-toe LaunchAgent repeated the earlier inbox notification failure:
it remained loaded and scheduled while its SSH checks returned exit 255.
Direct SSH from the active research session worked. A loaded notifier is not
proof of successful monitoring; check the timestamp of its last successful
remote snapshot and its delivery receipt. The precise legacy connection-failure
cause remains unverified. The replacement monitoring owner and retirement
receipt are recorded in the tic-tac-toe operations HANDOFF.

## Corrected inbox campaign, 2026-09-29

The corrected trio is harvested and reviewed; its comparison is in
`pipeline/runs/inbox_s4021_c4096_findings.md`. No further run is authorized.
During the final arm, the watcher's last successful snapshot was
2026-10-02 17:29:56 UTC. Its latest retained error before the manual status check
was an SSH exit 255 at 2026-10-04 22:43:17 UTC. The completion had therefore not
been delivered when the user requested status. The GPU phase completed normally;
the precise connection-failure cause was not established. Keep compute-finish
estimates separate from review/delivery estimates when the watcher cannot reach
the box. The completion evidence preserves these monitor snapshots.

The user rejected the budget increase carried from family qualification into the
inbox campaign and authorized a complete restart, including E0, at the retained
campaign's limits. Decision 0025 owns the standing budget rule;
`docs/plans/inbox-family-extension.md` owns the corrected protocol. Removing an
observation cutoff does not authorize changing model budgets. The old 5,120-token
E0 and failed E1 remain separate diagnostics, with their receipts unchanged.
The ordinary three-update check and corrected restart are reviewed in
`pipeline/runs/inbox_s4021_c4096_restart_findings.md`.

The old `inbox-s4021` watcher is retired. Corrected operations use
`pipeline/runs/inbox-campaign-s4021-c4096-ops/` and the dedicated
`com.openai.codex.inbox-s4021-c4096` watcher. Continuation requires this Mac awake,
the TU VPN connected and the conversation loaded. GPU phases continue
independently. Review each run before advancing; stop after the corrected trio.

On 2026-10-01, the superseded watcher was loaded again and delivered its old
memory-failure status. Unloading alone had not persisted retirement. Retire a
LaunchAgent with `launchctl disable gui/<uid>/<label>` and then `bootout`;
verify both the disabled override and the absence of a loaded service. The old
inbox watcher is now disabled and unloaded; the corrected watcher remains active.

## Native capture budget endings, 2026-10-07

The pinned `env_done_or_budget_v1` loop removes newly appended tool feedback if
it would exceed the continuation budget. The tools have already executed, but
the model never receives that removed feedback. Consequently a budget-ended
capture can retain substantially fewer than 4,096 trajectory IDs. Counting only
`len(completion_ids) >= cap` undercounts these endings. For this loop, a
nonterminal capture ending in an assistant tool call without retained tool
responses identifies that rollback branch; the final-turn boundary retains its
responses instead. Preserve the original counts and add a separate audit label.
Do not infer that dropped feedback was seen or ignored. No training or reward
measurement was changed during the catalog qualification.

## BrowserGym additional interactions, 2026-10-07

The catalog screen required opt-in key presses, native select options, hover,
coordinate clicks and drags. BrowserGym 0.14.3 defaults to bid actions and rejects
`mouse_click`; the coordinate opt-in must also configure the native action set.
OpenEnv passes additional constructor keywords directly to `gym.make`, so pass
`action_mapping` directly, not inside another `gym_kwargs` mapping. The installed
single-move drag does not reorder jQuery sortable; intermediate pointer moves
make the drag observable. All five primitives passed live adapter controls after
these corrections. Existing task schemas, observations and reward definitions
remain unchanged when the new opt-ins are absent. Qualification evidence lives
under `pipeline/runs/catalog-qualification-s4026-ops/`.

The additional feedback-search screen used a sixth primitive, native
`mouse_move` without clicking. Its full pipeline copy ran separately at
`/workspace/master-thesis-code-catalog-extra`; the first sweep retained its
original five-primitive code until completion. Each capture froze source hashes.
SVG children have native shape attributes but may lack individual bids/boxes;
coordinate controls must use the displayed SVG geometry. A scripted path that
misses a sortable insertion point is an interface-control failure, not evidence
that the policy cannot learn the task.

The isolated third interface version adds SVG child boxes from the native CDP
layout. BrowserGym scales action/screenshot coordinates by 1.5 in this stack;
CDP layout bounds remain in page coordinates. The marked SVG root supplies the
mapping, so the renderer needs no task-specific geometry or hidden answers.
The original GPU sweep retained its initial renderer. Additional SVG policy
screens used the new renderer after native controls; `right-angle` received a
paired interface diagnostic on the same original questions. Those results stay
separate. The completed screen and recommendation are in
`pipeline/runs/catalog_s4026_qualification_findings.md`.

A repeat-controller exit check used an older initial-result snapshot and missed
results that arrived while it was working. Require complete consumption of the
producer's results before exiting, then independently verify every required run
against the declared admission rules. The corrected controller resumed only the
missing captures on their reserved seed blocks. Original evidence was preserved.

## BrowserGym scrolling, 2026-10-06

The pinned OpenEnv harness emits `scroll('down')`, but installed BrowserGym
expects numeric horizontal and vertical deltas. The opt-in adapter bridges with
`hover(bid)` followed by `scroll(0, +/-120)` in one native action. Use a visible
scroll container: hovering a clipped child can itself reposition the viewport.
Do not change the upstream pin or expose hidden DOM IDs to solve clipping.

Invalid model-supplied scroll values must return action-error feedback. Raising
inside a tool aborts both active loops as an infrastructure failure. Native
checks and the complete flight-path measurements are in
`pipeline/runs/flight_s4022_scroll_findings.md`.

The model and native resource diagnostic is recorded in
`pipeline/runs/flight_s4023_budget_findings.md`. Its handoff exposed an executable
path alias in stack stamps (`pipeline/../.venv` versus `.venv`). Resolve that
path when comparing stamps; still compare all package and protocol fields.

The same lexical comparison recurred in the tic-tac-toe campaign reviewer on
2026-10-08, after E0 completed normally. Normalize only the executable path in
both compared stamps and test that package, interpreter and protocol changes
still fail. Preserve the launch manifest and failed reviewer, bind a versioned
correction, and continue only unstarted arms after full artifact verification.
Evidence is in `pipeline/runs/tic_tac_toe_s4230_e0_findings.md`.

## Visible BrowserGym controls, 2026-09-29

The subsequent ordinary inbox training attempt exhausted backward memory despite
the completed one-batch qualification. A passing zero-LR capture or cropped
replay does not establish reliable peak-memory headroom for the ordinary training
path across different questions. Preserve failed costs and inputs, stop
advancement, and qualify the corrective path before retrying. Evidence and the
paused campaign boundary are in
`pipeline/runs/inbox_s4021_e1_failure_findings.md`.

Live resets confirmed that the email tasks' custom clickable rows have no action
IDs in the accessibility text. The original OpenEnv pruned HTML exposes those
IDs but also includes hidden inbox panes and collapsed tree children. Added an
opt-in `visible_html` observation using the installed BrowserGym formatter's
visibility filter. The small pipeline server entry point replaces only OpenEnv's
HTML renderer; the pinned clone, tasks and scorer remain unchanged. The default
observation format remains `axtree`.

The shared prompt and tool descriptions now support HTML IDs and ordered tool
batches. Feedback-dependent calls must wait for their input. This corrects the
previous instruction/runtime mismatch and is an explicit protocol change for new
runs. Reproducing the first trio requires its original source and frozen configs;
its observations and results have not been rewritten or invalidated.

Qualification evidence is retained in `pipeline/runs/family-extension-s4019-ops/`.
The first tree negative-control script accidentally selected the target folder
while exploring; its successful reward was correct. The failed trace is retained
and the corrected probe excludes the target on deliberately wrong paths. Trees
with no reachable wrong file can remain unfinished with zero reward. The v1
diagnostic prompt counter also counted two `BatchEncoding` keys after the
Transformers 5 API change; a separate audit recounts saved observations with
`return_dict=False`. Production reward and trajectory token counters are unaffected.

On the pinned bf16 recipe, longer trajectories failed during dense-logit
conversion or native backward despite reduced vLLM reservation. The completed
family screens use 5,120 trajectory tokens, 9,216 context and reservation 0.24 on
GPU 1. `expandable_segments` was already a runner default, not a new fix. A
saved-tensor replay can check memory before paying for another generation pass;
cropped replay tensors cannot support task-success estimates. Do not silently
enable Liger or vLLM sleep to make a run fit: decisions 0011/0013 document their
semantic failures. Attempt details and costs belong in the family findings.

## Full BrowserGym observations, 2026-09-29

At the user's request, removed the adapter's fixed 2,000-character observation
cutoff. It could discard task content and action IDs on richer pages. Both reset
and action feedback now retain the full accessibility text (or text fallback),
through the same helper used by training and evaluation. Observation limits can be assessed when screening new families. Decision 0025
supersedes the earlier assumption that token budgets could also be changed
without separate user approval.

This changes the observation protocol for pages exceeding the old cutoff.
Trajectory-token accounting and turn limits are unchanged. Evaluation now checks
the tokenized prompt/history plus remaining completion allowance against the
configured context and the model's supported context before generation. It fails
explicitly on an undersized protocol, without clipping observations, reducing
the generation allowance or recording an infrastructure failure as a wrong answer.
Keep the original agent budgets across families unless the user explicitly
authorizes a change (decision 0025). Record
the new source version in fresh runs. Historical reproduction uses its original
source and frozen protocol; do not silently mix observations across versions.

No saved result is invalidated by this change. All 5,682 stored page observations
from the initial trio's 1,400 evaluation trajectories are below the old cutoff
(maximum 669 characters), as are all 3,373 observations in the 832 captured E1/E2
training rollouts (maximum 653). None contains the adapter's truncation marker.
Uncaptured training observations were not audited. Raw runs and review receipts
remain unchanged. The regression test fails under the old helper and passes
with full observations, including controls beyond the former cutoff on reset
and step, for both accessibility text and its fallback.

## Final dose grid and cost instrumentation, 2026-09-24

Decision [0023](docs/decisions/0023-review-one-seed-before-expansion.md) limits
unattended execution to E0, E1 and E2 at weight 0.1 and seed 4016, followed by
harvest, review and a mandatory stop for the user's decision. Its operations bundle is
`pipeline/runs/e0-e2-campaign-ops/`; the archived development watcher remains
retired. The active manifest admits only the initial trio; the launcher rejects
all further indices. The original 18-cell manifest and script are preserved in
`before-initial-scope-20260924/` so E0's launch evidence remains verifiable. Its
one-run controller requires hash-bound integrity reviews of prior cells.
Completion notifications return to the explicitly approved research conversation.
The dedicated five-minute LaunchAgent requires this Mac awake, the TU VPN
connected, and the conversation loaded; GPU phases run independently. Installation
and delivery receipts live with the operations bundle. The initial SSH timeout
was resolved by reconnecting the TU VPN, before any run was launched.

Decision [0022](docs/decisions/0022-e2-dose-grid-and-analysis-followups.md)
restores the thesis dose/placebo grid while keeping the independent from-base
comparison. Statistical precision and off-target validation are deferred to
interpretation at the user's request. Allocation and timing definitions live in
[the campaign declaration](docs/plans/e0-e2-campaign.md).

Training/evaluation now append phase timings, and completed evaluation episodes
retain both total episode and policy-call wall time. Scheduled worker failures
keep their timing outside the discarded temporary output directory. Training
finishes its timing before process replacement by evaluation. This is additive
instrumentation: no reward, token ruler, seed mapping, stopping rule or optimizer
setting changed. Archived runs lack these measurements and are not retroactively
assigned zero cost. No archived scientific result is invalidated by this change.

Activating the placebo exposed another reporting-label omission: `arm_condition`
ignored `placebo: true`, so it put shuffled and genuine costs on the same dose
curve. The label now distinguishes the placebo; a regression test reproduced
and closes the omission. Reward arithmetic is unchanged. New run IDs use distinct
leading handles (`e2l005`, `e2l020`, `e2placebol020`) because existing plot labels
and output filenames shorten IDs at the first hyphen. This avoids collisions
without changing historical naming or rewriting the plot code.

## Final from-base E0-E2 campaign and retained continuation option, 2026-09-24

Decision [0021](docs/decisions/0021-final-e0-e2-from-base.md) fixes E0 as the
original base evaluation, E1 as task-only training from base, and E2 as task
success plus relative length cost from the same base. The complete declaration
is [docs/plans/e0-e2-campaign.md](docs/plans/e0-e2-campaign.md). The active configs
contain no initial adapter. E3 is deferred until E0-E2 are complete and reviewed.

Keep competent-policy compression as a separate future training design: first
train a task-competent E1 policy, then fork its exact adapter into matched
task-only and relative-cost continuation arms with fresh, identical optimizer
and scheduler states. That asks whether an already competent policy can be
compressed, whereas the current campaign asks how shaping affects learning
from the original base. The archived 300-update E1 plus 90-update continuation
study provides development evidence for that option, not a from-base result.
Its numbers remain in the archived `table_compression_s4009_findings.md` and its
declaration in `docs/plans/read-table-compression.md`. No continuation is queued.

All prior run artifacts and the former active configs were moved, without
content changes, into their respective `archive/development-2026-09-24/`
directories on both machines. Earlier config archives stay in place. Raw
evidence remains Git-ignored; server checkpoints remain on the server. The
completed development review LaunchAgent was disabled and unloaded before the
move; its files and receipts remain available, but its old paths must not be
reactivated for this campaign. This is operational housekeeping only.

Preparing the final configs exposed a reporting-label omission:
`eval.paired.arm_condition` treated `successful_length` as task-only because it
only knew the cosine and non-termination keys. It now labels the configured
linear/relative cost and its actual weight. This changes dose-panel labels, not
reward arithmetic, token measurement or saved results; the continuation findings
were computed by their explicit comparison, not that mislabeled dose panel.

## Competent-policy compression, 2026-09-23

Automation is operational support, not a thesis contribution or research task.
The user's priority is completing the approved experiments. Repair operational
bookkeeping directly when evidence permits; reserve decisions for actual research
changes or unresolved validity issues.

The start-stage review initially required `checkpoint_step: 300` for an external
adapter. That contradicted `eval.checkpoints.checkpoint_step` and its existing
test: another run's checkpoint deliberately reports a null step. The one-off
checker now verifies source step 300 through checkpoint_origin, the explicit
launch path and admitted adapter hashes. Reports and trajectories were preserved;
no experiment or runtime change, rerun or requalification was necessary. Original
blocked reviews and admission are retained under the compression ops directory's
provenance-checker-correction archive.

Decision 0019 records the approved linear/relative successful-response cost
comparison and matched E1 continuation. The declaration is in
docs/plans/read-table-compression.md; evidence and calibration results belong in
pipeline/runs/table_compression_s4009_findings.md. Gradient-history collection
was explicitly declined and remains unchanged.

`model.initial_adapter` starts a new optimizer/scheduler stage from verified
adapter tensors. It is not an interrupted-run resume. Both continuation arms
must share the initializer and fresh optimizer recipe. This changes the study's
initial policy; it does not invalidate or overwrite the earlier base-start runs.
The persistent reviewer admits only the declared readiness/start/control/relative
sequence, with final review requiring the user's next decision.

## Read-table first contrast, 2026-09-21

Decision 0018 records the user's choice to continue read-table-2 through the
first E1/E2 result, with other families and environments deferred. The completed
pilot's historical success-ceiling failure stays intact. The accepted amendment
changes admission, not measurement or runtime. Concrete configs, fresh held-out
allocation, success margin and analysis live in docs/plans/read-table-first-contrast.md.

The existing persistent review job now admits the three table-first stages:
E0 review -> saved-E1 review -> E2 training/evaluation -> first-result review.
It retains the same canonical remote state and old claims. Its installed files
match the copies in runs/table-first-s4009-ops/automatic-review/. Delivery
fixtures reject missing held-out evidence and a promised-but-unlaunched next
stage; a real launchd probe confirmed SSH access. A temporary launchctl submit
probe repeated on exit, so it was removed after recording its evidence; the
regular fifteen-minute LaunchAgent was preserved. Reviews still require the
Mac to be awake, logged in and connected. GPU phases run independently.

For saved E1 thirds, use byte-identical copies of only the adapter config and
weights, with checkpoint_origin.json and hashes of every copy. Directory
symlinks resolve to the original training run, so the existing checkpoint-step
resolver would not identify them as the new evaluation run's planned thirds.
No runtime change or extra E1 training is needed.

## Inbox timestamp click and fill timeouts in transfer evaluation

The pinned email-inbox-noscroll task includes empty `.email-time` elements in
the observation. A CPU check in the campaign Chromium measured zero height
on all three timestamps in the list, alongside 12-pixel trash icons. The
browser resolves the timestamp's bid and then rejects actions on it as invisible.
The transfer auditor previously treated any bid present in the observation
as potentially actionable. The recovery audit recognizes only this specific
empty element when the saved locator, action and visibility error agree.
It preserves the native action rejection, token counts, feedback and score.
Other ambiguous timeouts still trigger inspection. The original and repaired
audits were checked on the same saved 200-episode trace.

## Inbox clicks that land on a child star

The November 26 Tabs E2 transfer stopped in the offline Inbox audit after
generation. In episode index 74 the requested bid identifies the right panel
of the requested sender's row. The only change in the saved feedback is the
child star changing from `star` to `star clicked`. The pinned task's star
handler toggles that class and scores the sender. Following only the requested
bid and its ancestors misses this action. The transfer audit now records the
requested bid and the star identified by that exact page change. An ambiguous
page transition still requires inspection. On all 2,800 previously verified
Inbox episodes the existing audit fields match. New records also identify
the effective star on a nonterminal toggle; the frozen records omit that field.

The visible list can also omit a preview that the browser can resolve. The
November 29 Tabs placebo trace records the failed fill locator resolving
such a preview immediately before a click opened its message. For this case
the auditor checks the same bid, unchanged list after the fill, preview text,
unique sender and subject, and full body from the same historical target
question. The navigation is a nonterminal action. The later send determines
the stored outcome. Only one of the 200 episodes needed this check.

## Before any browsergym launch

1. **MiniWoB static server must be up on :8080.** It does not survive a box
   restart. `cd /workspace/miniwob-plusplus/miniwob/html && python3 -m http.server 8080`
   (check the PID on the current box). Check with
   `curl -o /dev/null -w "%{http_code}" http://localhost:8080/miniwob/click-option.html`.
2. **Port 8000 must be free.** `pgrep -af server.app` and kill by pid.
   `EnvServerProcess.start()` now raises instead of running on someone else's
   server, so this is loud rather than silent, but it still blocks the launch.

## Box state - read before the next run

- **New box installed on 2026-09-10.** The `gpu-l4` alias now reaches a fresh
  host with two L4s (23,034 MiB each), driver 580.173.02. The pipeline is at
  `/workspace/master-thesis-code`; uv 0.9.25 ran the existing `setup.sh` against
  `requirements.lock.txt`. All 251 pinned package versions matched after setup.
  OpenEnv and MiniWoB use the existing pinned commits. Real resets succeeded for
  reasoning_gym and browsergym. BrowserGym's probe emitted its thread-cleanup
  warning after reset; the observations were returned successfully.
  Fresh Ubuntu needed `python3-dev` and `build-essential` for locked pycosat,
  plus `libasound2t64` for Chromium. MiniWoB is served on loopback port 8080 from
  `/workspace/miniwob-plusplus/miniwob/html` (PID 5153 at setup). The training
  and evaluation entry points set `CUDA_VISIBLE_DEVICES=1`, so this checkout uses
  physical GPU 1 for PyTorch, Accelerate and colocated vLLM. Inside the masked
  process that card is logical `cuda:0`.
  The locked TRL 1.6.0 warns that vLLM 0.19.1+cu130 is outside its advertised
  0.12.0-0.19.0 range; installation kept the lock unchanged.
  The three-step thirds smoke completed on GPU 0. Native periodic checkpoints
  contained PEFT adapters; PEFT 0.19.1 loaded them directly, so no export callback
  was needed. Standalone, explicit-checkpoint, and batch resumes preserved report
  and trajectory bytes. Smoke artifacts were harvested outside `pipeline/runs`
  to `/private/tmp/checkpoint-thirds-verification`; adapters remain on the box.
  This verifies execution and artifact handling, not scientific measurements.
  A second three-step smoke verified the GPU assignment after deployment. It
  finished in 132 seconds while `nvidia-smi` showed the training process only on
  physical GPU 1 (about 10.5-13.4 GiB under load) and GPU 0 at 0 MiB. Setting
  visibility inside `main()` was too late because the TRL/vLLM import path had
  already initialized CUDA; `training.train` therefore sets it before those
  imports. The first attempt was stopped before a training step.
- **The old box is gone (2026-09-01), and its disk with it.** The TU admins
  removed the L4 box behind `130.149.248.103:30236`; a replacement is promised
  but not yet available. Everything below this bullet describes the *old* box
  and holds only as a checklist of what `setup.sh` plus the first launch must
  re-establish on the new one. Lost with the disk: the finished but never
  harvested `probe-p2-{base,liger,sleep,iter2}` chain (~26 GPU-hours). The
  probe configs were box-only and were reconstructed for the successful rerun;
  they now live in `pipeline/configs/archive/probe-p2-*.yaml`. Lesson: a config
  that only exists on the box or in a scratchpad is one box removal away from
  gone - anything a run needs to be re-launched lives in `configs/` from the
  start.
- **browsergym is installed in the pipeline venv** (`browsergym-core`,
  `browsergym-miniwob`, `playwright==1.44.0`), not only in `/workspace/bgym-venv`.
  `EnvServerProcess` runs the env server with `sys.executable`, so the server
  subprocess needs it in the same venv as training. The only version move was
  `greenlet 3.5.2 -> 3.0.3` for playwright's pin.
- **Use the shared server launcher (2026-09-17).** It serves the pinned OpenEnv
  ASGI app on the configured host/port and retains active request deadlines
  while tolerating long model-compute pauses. Directly invoking BrowserGym's
  upstream module instead uses its own port and default keepalive settings.
  Decision 0015 records the correction and its required requalification.
- **OpenEnv clone updated** `d372fab` -> `024eedc`. Rollback point is `d372fab`,
  and rolling back means editing `pipeline/OPENENV_COMMIT` - a `git checkout` in
  the clone alone is reverted by the next setup and refused at the next launch.
  The clone carries no local patches any more: the only ones were finqa's, deleted
  with the env. Their two lessons live in "Contract a new OpenEnv env must meet"
  below.
- **`openenv-core` must stay uninstalled.** It ships the same `openenv` import
  name as the repo (`0.4.2.dev0`) and shadows it; the skew fails at the first
  client `reset()` with a `metadata=` TypeError, not at import. `setup.sh` handles
  this now. Verify envs with a real HTTP reset via `pipeline/probes/env_check.py`,
  never with an import.
- **`ss` is not installed on the box.** `ss ... | grep` prints nothing whether or
  not the port is held, which reads as "port free". Use `pgrep -af server.app`.
- **Read eval progress from `runs/<exp>/episodes_<split>.jsonl`, not from the
  log.** Episodes are written and flushed one per line, but Python block-buffers
  stdout to a file, so the log sits frozen at "loading model" for the whole run
  and reads like a hang.
- **Harvest scheduled evaluations separately from adapters.** The usual
  `--exclude 'checkpoint*'` also excludes `checkpoint-evals/`. After the main
  harvest, copy `runs/<exp>/checkpoint-evals/` separately with `rsync -a` and
  verify all scheduled reports. That subtree contains evaluation artifacts,
  while the adapter checkpoints live directly under the experiment directory.
  The same broad exclusion also matches `checkpoint_origin.json`; explicitly
  include that provenance file before the exclusion, or copy it separately.
- **Never write a watcher as `while pgrep -f '<pattern>'; do sleep N; done`.** The
  watcher's own command line contains the pattern, so it matches itself and spins
  forever after the job it watches exits. Three have been killed this way (273631,
  297350, 908606). Poll the output file instead, or match on the pid.
- **Resume long qualification work after completion, not on repeated prompts.**
  The read-table-2 follow-up uses the existing launchd/CLI approach:
  `com.openai.codex.read-table-feedback-review` checks the bounded controller's
  state every fifteen minutes. Its helper and prompt live under
  `/private/tmp/read-table-feedback-review*`. Its initial checks exited cleanly,
  but the completion-triggered CLI resume failed: the desktop app retains an
  active-writer lock even when the thread is idle. The job was unloaded after
  the review was completed in the existing thread. An idle lifecycle event is
  not proof that a second process can own the thread. Do not reuse this handoff
  without verifying an app-owned continuation or separate review job.
  This Mac must be awake and able to reach the box for the follow-up to start;
  GPU-side continuation runs independently. Status, errors and the final review
  remain in those local files. Use model/effort values from `models.env`.
  The replacement `com.openai.codex.table-diagnostic-review` uses a separate
  CLI thread, verified by an actual launchd-triggered code review while the
  desktop writer stayed open. It locks each diagnostic review; inspect
  `~/Library/Application Support/ThesisReview/claims/<run>/status.json` and
  `result.md`
  before reviewing completed artifacts manually. This avoids duplicate work.
  The user reaffirmed unattended harvesting and progression through passing
  authorized stages on 2026-09-18 (local date). Routine completion needs no
  approval; a failed gate or a new finding requiring a protocol decision does.
  The reviewer must verify the completion trigger before ending a launch turn.
  The watcher recognizes the seed-4008 pair, its single paired extension, and
  the declared seed-4009 pilot/extension IDs. Every controller must update the
  same `table-diagnostic-s4008-ops/state.json`; other runs are refused.
  On 2026-09-18 the automatic review harvested E1 but ended with the admitted
  extension only listed as a next step. A successful CLI exit proved review
  execution, not continuation. The repaired watcher requires a structured
  receipt, hashes of the review and canonical inputs, and an admitted next
  phase with a verified live process (or successful completion). A legitimate
  gate decision must be recorded in remote state. A passing gate cannot be
  replaced with a proposed next step. Incomplete delivery gets one retry;
  another failure is recorded as blocked, with both attempts retained.
  The scheduled rehearsal first exposed a macOS Documents read denial in the
  watcher. It now reads canonical input hashes over SSH and takes a copy of
  the review JSON in its attempt directory, without broader Mac permissions.
  A real launchd -> separate CLI reviewer -> harmless next-process rehearsal
  then passed. The old zero-exit/no-work case fails the completion check, and
  the saved regression checks cover recovery, duplicate prevention and gate
  stops. Evidence and runnable checks are under
  `pipeline/runs/table-diagnostic-s4008-ops/automatic-review-verification/`.
  This verifies review delivery, not the scientific verdict. A laptop restart
  on 2026-09-18 removed the temporary helper and launchd registration while E1
  completed normally on the GPU box. The helper, prompt, contract and claims
  now live under `~/Library/Application Support/ThesisReview/`, with the plist
  in `~/Library/LaunchAgents/com.openai.codex.table-diagnostic-review.plist`
  so login loads it again. The deployment and runnable checks are saved under
  `pipeline/runs/table-diagnostic-s4008-ops/automatic-review-installation/`.
  The historical verification bundle remains unchanged; use the installation
  bundle's test, which loads its adjacent helper instead of a temporary path.
  Checks run on load and every fifteen minutes. This Mac still needs to be
  awake, logged in and able to reach the box. The GPU controller remains
  independent of this local review step.
  Completion receipts use repository-relative `pipeline/runs/...` input keys;
  launcher `review_gate.json` uses filenames relative to its run directory.
  Mixing these formats left the seed-4009 E0 claim incomplete even though its
  automatic review had launched E1. On 2026-09-19 the receipt was corrected
  separately, preserving the original attempt, and passed the existing
  validator against remote hashes and the live E1 process. The completion
  contract now spells out both path formats. Evidence is under
  `pipeline/runs/table-pilot-s4009-ops/review-reconciliation-20260919/`.
  On 2026-09-22, automatic review and advancement were wired, but their results
  still had no delivery into the research conversation. The current conversation
  was verified as a CLI process under tmux; the desktop app is not required.
  A `codex queue` follow-up to this session was actually received and answered.
  The same persistent LaunchAgent now runs `table-review-delivery.py`, which
  calls the unchanged admitted reviewer and queues phase changes, review outcomes
  and blockers into that CLI session. Unchanged state is deduplicated; failed
  queue attempts retain the previous receipt and retry on the next check.
  Notification failures do not prevent review execution. A real launchd check
  queued a report successfully, and a second check queued no duplicate. Queue
  acceptance is recorded separately from consumption in the conversation.
  The admitted reviewer, prompt, contract and all 25 bound input files remain
  unchanged. Deployment evidence and a runnable regression check are under
  `pipeline/runs/table-first-s4009-ops/cli-delivery-20260922/`.
  Keep this CLI session loaded for automatic conversational updates. Local
  checks still require the Mac awake, logged in and connected to the GPU box;
  the persistent LaunchAgent reloads at login. The declared E2 result ends this
  tranche and requires user review before any further experiments.

## Traps that have each cost real time

- **Budget exhaustion is secondary (2026-09-18).** The user accepted
  [decision 0017](docs/decisions/0017-budget-exhaustion-is-secondary.md) after
  the paired diagnostic review. Its 10% reference now produces a warning;
  learning headroom and compression opportunity govern core admission.
  Preserve the original failed review and use a separately bound amended
  admission for the seed-4009 pilot. Runtime and measurement definitions stay
  unchanged, so the completed readiness evidence remains applicable.

- **Development admission floor amended after observation (2026-09-17).** The
  user chose to retain read-table-2 after its technically clean screen missed
  the original 40% lower bound. Decision 0016 records the new 30% floor,
  unchanged within-group/cost guards, and the requirement to preserve the
  original failed verdict. The diagnostic uses fresh seed block 4008.

- **Transport exceptions are not policy failures (2026-09-17).** The first
  corrected-feedback E1 diagnostic exposed keepalive closures that the native
  training loop converted into error feedback. Training now follows eval's
  argument-binding/body-exception distinction. A controlled native compute
  pause reproduces the old timeout; the shared transport fix passes that case
  while active RPC deadlines remain effective. Server output also inherited
  an unread pipe, a separate reproduced deadlock hazard now removed. Evidence
  and affected captures are in `pipeline/runs/feedback_requalification_findings.md`.

- **Native BrowserGym action errors can have an empty error string (2026-09-17).**
  The harder-family screen exposed a second error path: the pinned wrapper
  sets `last_action_error` and retains the native message in observation
  metadata while leaving `error` empty. The old shared adapter therefore
  omitted that feedback in both training and evaluation. Real invalid-action
  replays confirm the gap; an injected nonempty `error` test misses it.
  The technical stop, diagnostic samples and next-family decision are recorded
  in `pipeline/runs/family_screen_findings.md`. The user approved the common
  adapter repair and read-table-2 requalification in decision
  `docs/decisions/0015-surface-native-action-errors.md`. The repair passes CPU
  regressions and native click/fill, recovery, scoring and tool-schema controls.
  Fresh E1/E2/E3 captures must qualify the changed observation protocol before
  repeating the bounded family screen; preserve the old captures.
- **Environment completion is not native trainer completion (2026-09-16).**
  The Gate 4 trajectory review found that TRL 1.6.0 continues generating after
  the environment finishes; the adapter's done guard preserves reward but does
  not stop generation. Evaluation stops immediately. Evidence and the required
  protocol correction are in `pipeline/runs/gate4_e1_findings.md` and accepted
  decision `docs/decisions/0014-stop-at-environment-completion.md`. Earlier replay
  passes validated their captured inputs, not train/eval episode-boundary parity.
  Preserve the old captures; a correction requires affected readiness checks.
  Decision 0014's correction passed fresh E1/E2/E3 qualification on 2026-09-17;
  evidence is in `pipeline/runs/termination_readiness_findings.md`.
- **Harder-family qualification and typing opt-in (2026-09-16).**
  `enable_fill: true` adds the same text-entry tool in BrowserGym training and
  evaluation; omitted/false preserves the old two-tool schema. This is a new
  tool context, not a comparable rerun of a click-only experiment. The bounded
  oracle findings, including inaccessible link IDs and Search Engine's
  URL-fragment reward failure, live in `pipeline/runs/family_oracle_findings.md`.
- **Launch-safety corrections (2026-09-16).** An unfinished run's frozen config
  now blocks accidental re-invocation, including a concurrent launch. Batch retries
  do not authorize replacement; use a new ID or explicit overwrite after review.
  Training, evaluation and server context entry now clean up startup failures.
  Regression failures were reproduced before the fixes; the full local gate and
  native review passed. This changes failure handling, not the reward or successful
  episode process. Completed Gate 4 source snapshots retain their original hashes.
- **Pilot observation is a separate qualification from the Gate 3 capture.**
  `--observe-groups` records fixed batches including the last ten updates,
  without adding diagnostic costs to the reward. Its native CPU parity check
  covers rewards, advantages, loss, selected-log-prob gradients and random state.
  The old Gate 3 report retains its original source digest; its strict source
  guard is not weakened to accept the new observer. The pilot records the
  admitted baseline plus the verified observer delta. Details and reproducible
  evidence are in `pipeline/runs/gate4_observer_findings.md`. No measurement or
  reward definition changed, and no collected result is invalidated.
- **A bounded first-batch capture can miss a live shaping signal.** The E3
  diagnostic activated its penalty in later optimizer steps, while every penalty
  in the saved first batch was zero. Runtime completion and finite updates did
  not close the reward-assignment check. Use the readiness controller's labelled
  installed-trainer replay for missing endings; do not buy another random batch
  to obtain them. It also checks saved loss gradients and fixed dose/placebo
  inputs. Per-run evidence is in `pipeline/runs/readiness_gate3_findings.md`.
- **Review changes must not erase capture provenance.** The initial readiness
  captures hash the complete recorder module. Their compatibility rule checks
  its unchanged AST outside the assessor and the explicit new replay-manifest
  entry, plus every other recorded source file. The assessor pins the approved
  replay source hash. Keep that exception narrow; never omit the recorder from
  source checking merely to make old evidence pass. Use the same Python
  invocation as training so the recorded executable path also matches.

- **Gate 3 readiness preflight (2026-09-11/12).** BrowserGym rejects seeds above
  uint32; config seed 9001 overflowed after the million-wide seed-block mapping,
  so validation now limits BrowserGym to complete uint32-safe blocks. The next
  three-step E1 diagnostic completed, but admission correctly failed because the
  tokenizer revision was not recorded. New configs pin the observed Qwen3-1.7B
  snapshot and pass it to every model, tokenizer, and checkpoint-preflight load.
  The `-r2` E1 rerun passed the same-stack controller and admitted only E2;
  its four-episode evaluation is lifecycle evidence, not a research result.
- **P2 settings audit (2026-09-11).** The harvested four-arm comparison is in
  `pipeline/runs/probe_p2_findings.md`, with reproducible statistics and archived
  installed-source evidence beside it. Liger's current DAPO integration omits the
  accumulated-batch denominator; sleep mode reloads the original checkpoint
  after policy synchronization. Both passed execution smokes, which did not
  establish scientific correctness. Future work on either path must verify the
  intended loss or the sampled policy, respectively. All four probes resolved
  `scale_rewards=group`; they do not empirically validate the selected `none`
  recipe. Decisions 0010-0013 retain the final recipe, disable Liger, keep one
  update per fresh rollout batch, and disable sleep mode. The `none` choice is
  justified by reward-dose algebra rather than the P2 comparison.
  Historical Liger setup: 0.8.2 was installed and locked on 2026-08-24, the config
  passthrough and live browsergym smoke succeeded, and the fused loss received
  tool masks and sampling corrections. Those checks did not cover normalization.
  The original memory motivation and arithmetic described the old 4096-token
  ceiling, not a measured memory saving in these P2 runs.
  Dead end retained from the memory investigation: `cast_lm_head_to_fp32` is
  false and was never enabled, so there is no fp32 upcast to remove. Forcing
  fp32 logits uses four bytes for logits plus four for their gradient; it does
  not eliminate the eight-byte-per-vocabulary-element allocation motivating
  the fused-path investigation.
- **TRL 1.6's vLLM logprob correction silently discards most of the gradient
  (found 2026-08-11).** The trainer recomputes the sampled tokens' logprobs with
  its own forward; the two implementations disagree by ~0.018 abs per token, and
  the default `vllm_importance_sampling_mode="sequence_mask"` turns that into a
  per-EPISODE loss weight `exp(signed drift summed over every assistant token)`,
  zeroed outright above 3.0 (`grpo_trainer.py:2613` multiplies it into the
  loss). At browsergym completion lengths the summed drift is far from 0 for
  almost every episode: the instrumented probe measured 21/32 completions below
  weight 0.1 in one optimizer step, the run-mean ISR was 0.28 (browsergym) and
  0.49 (poly e24bs4), and the one prompt-group with real learning signal
  delivered its gradient through a single lucky trajectory while the six wrong
  rollouts' push-down was crushed to weights 0.003-0.64. Consequence: e27bs4/
  e28bs4/e29bs4 trained their EnvReward flat for 150 steps and no arm beat e0.
  Every config now states `training.vllm_importance_sampling_mode` explicitly
  (`token_truncate`: per-token clamp, bounded correction, every episode keeps
  gradient); the schema rejects unknown values, and an absent key keeps TRL's
  default so pre-fix frozen configs still describe what they ran. Full audit:
  `docs/plans/no-arm-beats-e0-audit.md`.
  Verification (2026-08-11, `probe-tis-tokentruncate-50`, 50 steps of the
  e27bs4 recipe under `token_truncate`): the fix works mechanically - ISR mean
  1.0000 (was 0.28), per-token ratios inside the clamp, grad_norm doubled to
  ~0.12 - but the reward slope is still flat. Same seed means the same prompts
  at the same steps as e27bs4, and the paired per-step diff is +0.009 mean,
  median 0.000, 21 positive / 23 negative: the per-bucket dips (steps 31-40
  in both runs) are question-difficulty structure, not learning. KL after 50
  steps is ~0.002 in both, i.e. the policy barely moved at lr 5e-6 + LoRA r16
  regardless of ISR handling. Removing the filter is necessary, not
  sufficient; the plan's Phase 2 knob probes (lr, temperature, task mix) are
  the live path.
  B1 lr probe (2026-08-12, `probe-b1-lr2e5-tokentruncate`, 50 steps, lr 2e-5,
  token_truncate, same seed): first positive knob result. Paired against the
  lr 5e-6 verification run on identical prompts: +0.046 mean / +0.063 median,
  30 pos / 11 neg / 9 tie, 3.6 SE - and the advantage grows over training
  (per-bucket diff +0.009 / +0.062 / +0.028 / +0.053 / +0.075). KL rose
  0.0016 -> 0.0077 (max 0.0134) at unchanged beta 0.001 while the 5e-6 run
  sat at 0.002, which settles B4: the KL penalty never pinned anything, the
  lr did. Composition caveat: the aggregate lift is mostly click-dialog-2
  polishing toward ceiling (0.877 -> 0.971 across halves); click-menu-2 is
  above the 5e-6 run in both halves (+0.03) but still declines within-run
  (0.691 -> 0.526) - indistinguishable from seed-ordering difficulty
  structure at this design, so the B3 menu-only probe and a held-out eval
  carry that question. Clip ratio 0.0000 in both runs (on-policy, single
  iteration - expected). Next rung: 5e-5 (plan item 4b).
  4b rung (2026-08-12, `probe-b1b-lr5e5-tokentruncate`, lr 5e-5, same seed):
  the dose-response is monotone and the ladder stops here. Three-way paired
  means 0.784 / 0.749 / 0.703 (5e-5 / 2e-5 / 5e-6); 5e-5 vs 5e-6 +0.081 mean,
  +0.094 median, 36 pos / 5 neg / 9 tie, 6.8 SE; 5e-5 vs 2e-5 +0.036, 3.4 SE.
  Divergence is largest in the last bucket (0.803 / 0.722 / 0.647), so the
  gap is still opening at 50 steps. No instability: grad_norm flat at 0.125
  (max 0.249), ISR 0.9999, KL ends at ~0.051 - real distribution movement,
  which at beta 0.001 will keep growing in a 150-300-step run and needs
  watching there. menu-2 last-25 mean climbs with lr (0.498 / 0.526 / 0.604
  - +0.106 over baseline on the same questions), so the higher lr helps most
  exactly where the headroom is. Notable side observation: at 5e-5 the mean
  completion length falls (1415 -> 1226) while reward rises, where the 5e-6
  run lengthens (1474 -> 1636) - task-success training alone already
  compresses at a working lr, a baseline behaviour E2 comparisons need to
  account for. 5e-5 is 10x the full-FT baseline, exactly the
  LoRA-without-regret heuristic; a 1e-4 rung would double KL movement for a
  probe question the ladder has already answered, so it is not run. Campaign
  lr: 5e-5 unless the B3/B2 probes contradict it.
  B3 family isolation (2026-08-13, `probe-b3-menuonly-lr5e5`, tasks
  [click-menu-2] only, lr 5e-5, same seed): **click-menu-2 climbs when it
  owns the batch** - 0.588 -> 0.619 -> 0.653 -> 0.641 -> 0.756 across
  10-step buckets, OLS +0.0038/step, the first positive within-run reward
  slope of the audit. The Phase-1 go/no-go ("does EnvReward climb, on menu-2
  specifically") is finally answered yes; the recipe is token_truncate +
  lr 5e-5 + an undiluted batch. Paired on the even-seed questions shared
  with b1b: +0.034 mean, growing (first half +0.023, second +0.043), 1.69 SE
  at 50 steps - direction consistent, significance needs the campaign
  length. B3 starts below b1b's menu trajectory (its odd seeds add
  never-seen menu questions), crosses over at step ~30 and finishes ahead
  (+0.074/+0.131 in the last two buckets). Health: KL 0.061 (all-menu
  gradient moves more than mixed), grad_norm 0.108 flat, ISR 1.0000,
  completion length 2290 -> 1998 - compression while improving, again.
  Confound to carry: owning the batch and doubled menu question diversity
  arrive together; the paired even-seed read is the controlled slice.
  Implication for C4: click-dialog-2 contributes near-dead groups and
  dilutes the signal the campaign needs; the task-set decision (menu-only
  vs menu + a mid-band replacement) is now the open Phase-3 item.
  B2 exploration probe (2026-08-13, `probe-b2-temp12-lr5e5`, temp 1.2 on the
  b1b recipe, A6 processed_logprobs patch active, ISR 1.0000 all run - the
  probe is valid): **temperature 1.2 refuted**. Paired vs b1b on identical
  prompts: -0.021 mean / -0.016 median, 11 pos / 25 neg / 14 tie, 2.2 SE
  below zero. The mechanism fired as hypothesized - live-group fraction
  0.480 vs 0.410, entropy 0.207 vs ~0.165 - but the extra exploration does
  not pay: hotter rollouts fail more than the added signal density gains,
  and menu-2 ends identically (0.599 vs 0.604). Hotter sampling also
  lengthens completions (1405 -> 1627 while b1b compressed). **Phase 2 is
  closed.** The campaign recipe from the B-ladder: `token_truncate`,
  `learning_rate: 5e-5`, temperature 1.0 (default), task set per the C4
  decision. All four probes pair on seed 42's prompt order; dumps and
  train logs are harvested to the session scratchpad and the run dirs
  stay on the box.
- **Training at `temperature != 1.0` breaks the vLLM logprob pairing (found
  2026-08-12, never yet triggered).** TRL scales its own logits by
  `1/temperature` before taking logprobs (`grpo_trainer.py:1123`) but never
  sets vLLM's `logprobs_mode`, which defaults to `raw_logprobs` - the
  *unscaled* distribution. At temperature 1.0 the two coincide and the ~0.018
  per-token drift is pure numerics; at any other temperature they disagree
  systematically per token, the disagreement sums with completion length, and
  the IS correction (any mode) turns it into a length-dependent gradient
  distortion again. Every run on disk trained at the 1.0 default, so nothing
  is invalidated. Any non-1.0 run must set vLLM
  `logprobs_mode="processed_logprobs"` (vLLM >= 0.10.2; TRL 1.6 has no
  passthrough, so probes monkeypatch `vllm.LLM.__init__` and a campaign needs
  a real engine-kwarg passthrough first) or disable the correction. Watchdog:
  ISR mean drifting off ~1.0 under `token_truncate` means the pairing is
  wrong.
- **A leftover env server on the shared port silently serves the next run.** Every
  env's `server/app.py` binds one fixed port, so the new server dies on bind while
  the readiness probe passes against the old one. The first e27 smoke trained to
  completion against a day-old reasoning_gym server: every browsergym action came
  back `VALIDATION_ERROR`, giving `tools/failure_frequency` 1.0 and reward 0 with
  no traceback anywhere. `EnvServerProcess.start()` now refuses an occupied port.
- **Difficulty measured under conditions the run does not use has now cost three
  measurements**: the five-tool probe surface, the 2048 budget read per-turn when
  TRL applies it per-trajectory, and greedy decoding when training samples at
  temperature 1.0. Any future selection probe runs `do_sample: true` at the
  training temperature, through the real adapter, at the real budget.
- **`--smoke` overrides the budget geometry** to `max_seq_length=2048`,
  `max_prompt_length=1024`. A smoke's clipped_ratio does not transfer.
- **`pkill -f <pattern>` over ssh matches the remote shell running it** when the
  pattern appears in that command line, killing the session before the work runs.
  Kill by pid. The same aliasing makes `pgrep -af <pattern>` report your own shell
  as a hit - a "port busy" that is only your check.
- **`Connection refused` on ssh does not mean the box died, and it is never a
  local networking problem.** Three-command proof, no sudo:

  ```
  route -n get 130.149.248.103     # expect: interface utun8, gateway 130.149.212.110
  nc -z -v -G 4 -w 4 130.149.248.103 22       # expect: OPEN
  nc -z -v -G 4 -w 4 130.149.248.103 30236    # the devpod port
  ```

  A refused connection arrives as a TCP RST from the host in about 130 ms, which
  means the SYN crossed the tunnel, reached `siena04.cit.tu-berlin.de`, and its
  kernel refused because nothing is bound to that port. A NordVPN killswitch or
  a stale pf rule produces a *timeout* or "no route to host" instead, never a
  fast RST from the destination. Port 22 answering while 30236 refuses localises
  the fault precisely: the machine is up, the devpod workspace's sshd is not.
  Controls worth keeping in the same check: `www.tu-berlin.de:443` (tunnel) and
  `1.1.1.1:443` (general internet).

  Gateway `130.149.212.110` is TU Berlin, so `utun8` is the TUB VPN even when
  NordVPN's Shield extension is loaded and holds its own default route. Seeing
  NordVPN in `pgrep` is not evidence it is the cause - check the route.

  **The pod does not die, and neither do its processes.** Measured 2026-08-03,
  not inferred: the container's PID 1 (`sshd -D -e`) started Thu Jun 4 13:31:54
  and has 60 days of elapsed time, so it has not restarted through any outage,
  and the e27 re-eval ran to completion at 22:31 UTC while the connection was
  down. Second confirmed survival (2026-08-02 was the first). Still check
  `pgrep` on reconnect rather than trusting this, and never relaunch on a
  refused connection - you will be starting a second copy of a live job.

  **Do not wait for someone to restart the workspace.** There is nothing to
  restart. The previous version of this note said the pod was down and the
  DevPod workspace needed a manual restart; that was wrong, and it cost a run's
  worth of waiting.

  **Port 22 is not a recovery path.** It is the host's own sshd and it rejects
  `~/.ssh/tub` as user `dev` with `Permission denied (publickey)`. The key is
  scoped to the workspace, not to `siena04`. So kubelet and kube-proxy logs are
  out of reach and the fault cannot be confirmed from the cluster side; no devpod
  CLI is installed locally and kubectl has no context. Wait it out, or use the
  exalsius console.

  **Best hypothesis, not yet confirmed.** `hostname` inside the workspace has
  the `<name>-<replicaset>-<pod>` shape of a k8s Deployment pod, and it sits
  behind NodePort 30236. A fast RST on the
  NodePort while the pod runs is the signature of kube-proxy's REJECT rule,
  which it installs when the Service has no ready endpoints - a failing
  readiness probe or a node briefly NotReady would both produce it, with the pod
  untouched. The competing explanation is a TUB firewall rejecting high ports
  for some VPN client addresses. These are distinguished by whether the client
  VPN address changes across the outage: on 2026-08-03 it did not
  (130.149.214.224 both at 19:46 before and 23:33 after), which is evidence
  against the client-side story, but `last` only records successful logins so it
  cannot see the middle of the window.

  Both ends are now instrumented so the next outage is measured rather than
  argued about. `/workspace/netwatch_inside.log` in the pod records a per-minute
  heartbeat plus egress; the outside probe logs port 22, port 30236, two
  controls and the client VPN address every minute. Pair them: no gap inside
  while outside reads `30236 refused` localises the fault to the ingress path,
  and a VPN address change at the boundary localises it to the client.
- **`eval.runner --base-model` used to write into `runs/<experiment_id>/`**
  regardless of whether an adapter was loaded, so pointing it at a trained run's
  config overwrote that run's `eval_report.json` and episode files. Now guarded:
  `base_model_conflict` refuses when the directory holds a `checkpoint-final/`, and
  `smoke_conflict` refuses a `--smoke` eval over a real report. A base-model eval
  still needs its own config with its own `experiment_id` (the `e0` / `e0b`
  pattern) - the guard makes that loud instead of silent.

- **A config that states a geometry key does not mean the run used it.** Configs
  in `configs/` get edited after their run; frozen configs in `runs/<exp>/` do not.
  `configs/e27-*.yaml` carries `batch_size: 4` (added by 86f9ce6) while
  `runs/e27-*/config.yaml` carries no `batch_size` at all, because the run predates
  a19b1ff and trained at 1. Reading the tracked config would have paired two bs=4
  treatment arms against a bs=1 baseline. Check the frozen config, and cross-check
  it against `train_log.json`: `epoch` at the final step over the dataset size gives
  the prompts per step directly (0.6 at step 300 over 500 questions is bs=1).

## Contract a new OpenEnv env must meet

Two requirements, both learned by finqa failing them. finqa is gone but the
contract is not: an env that misses either one breaks GRPO rather than the env.

1. **`create_app` must take `max_concurrent_envs` from `MAX_CONCURRENT_ENVS`, and
   the env class must set `SUPPORTS_CONCURRENT_SESSIONS = True`.** Omitting it
   defaults the cap to 1, and the server then closes every WebSocket session after
   the first: the second rollout slot's `reset()` dies with `ConnectionClosedOK`.
   The pipeline runs one server for `batch_size * n_rollouts` clients.
   reasoning_gym and browsergym both wire this through; finqa did not, and needed
   a patch.
2. **`reset(seed=N)` must be a deterministic function of N.** finqa picked its
   question from an unseeded global shuffle and ignored `seed` entirely, so rollout
   slots sharing a server got different questions and the GRPO group was not a
   group - eight rollouts of eight different problems, z-scored against each other.
   This fails silently: the run trains, the loss moves, the advantage is noise.
   `pipeline/probes/bg_seed_check.py` is the check; run it against any new env.

## Standing rule: recipe defaults since 2026-08-24

Moved to `docs/decisions/0007-recipe-defaults-2026-08-24.md`.

## Standing rule: batch_size 4 everywhere

Moved to `docs/decisions/0001-batch-size-4-everywhere.md`.

## Standing rule: truncation is a reported outcome, not a confound to remove

Moved to `docs/decisions/0003-truncation-is-a-reported-outcome.md`.

## Standing decision: the campaign trains click-menu-2 only (C4, 2026-08-13)

Moved to `docs/decisions/0004-train-click-menu-2-only.md`.

## Standing decision: no poly re-runs; reasoning_gym is calibration only (2026-08-17)

Moved to `docs/decisions/0005-reasoning-gym-is-calibration-only.md`.

## Standing rule: the dependency stack is pinned (2026-08-22)

Moved to `docs/decisions/0006-pinned-dependency-stack.md`.

## Reading a campaign: the paired stats and the cross-arm figures (2026-09-01)

Every paired number in the findings files up to e36 was computed in a throwaway
snippet. `eval.paired` is that path, committed: it re-derives e31's 14/0 losses
at p=1.2e-4 and its -1130 paired median, and e32's 54/0 and shifted dialog-2
18/3, from the `episodes_<split>.jsonl` files. Run it before writing any
arm-vs-arm sentence, and quote it rather than a hand computation.

```bash
# from pipeline/ - paired flips, token medians, and the training noise floor
python -m eval.paired --base runs/<control> runs/<arm> ... --split held_out
python -m eval.paired --base runs/<control> runs/<arm> ... --split shifted --by-family

# figures; --base adds the dose-response and per-episode paired views
python -m eval.plots --glob 'runs/e3*' -o runs/plots_<campaign> \
  --base runs/<control> --ref runs/<E0 run>
```

`--family` is a filter, not a requirement: without it the dose figure gets one
accuracy panel per family in the shifted split, which is what the three-family
split needs. Pass it only to narrow the figure to a single family.

Two habits it is there to enforce. First, read `training_overlay.png` before the
eval report: the arms are on one axis, so "diverged at step 40 and stayed" is
distinguishable from "wandered around each other", which no per-run figure shows.
Second, check the delta against the run's own last-30-step SD - each step already
averages 32 rollouts, so that SD is a free noise floor, and e32's "5% weaker env
learning" does not clear it (0.806 +- 0.153 against e30's 0.891 +- 0.095).

`frac steps live` in the noise table is the gradient-share yardstick this file
already prefers over the mean of `frac_reward_zero_std`: e30 0.880, every E2 arm
1.000, E3 arms 0.90-0.95. The "reward plus more gradient" caveat is an E2-column
property at every lambda, and near-absent for E3.

Which figure answers which question:

| Question | Figure |
|---|---|
| RQ1: does the shaping buy tokens, and at what task cost | `comparison_<split>`, `efficiency_<split>`, `dose_response`, `paired_deltas` |
| RQ1: is the compression uniform or a few collapsed episodes | `paired_deltas` (sorted per-episode bars, not the median) |
| RQ2: what did it cost off-target | `offtarget_<split>` (the substitution rates, Wilson CIs) |
| Is a "wrong answer" really a truncation | `stop_reasons_<split>` (hit_generation_cap is its own colour) |
| Which tokens did the arm remove | `turn_profile_<split>` (per-turn, reasoning vs content) |
| Did the arms diverge, and when | `training_overlay` |
| Did this run go wrong | `training_curves_<exp>` (the diagnostics rows) |
| Is a delta bigger than seed noise | `dose_response` (replicates drawn individually) |

`turn_profile` needs the per-turn records the eval loop writes into
`episodes_<split>.jsonl`; runs evaluated before that existed (e30-e36 included)
simply get no such figure. The diagnostics rows of `training_curves_<exp>` are
`reward_std` (collapse), `clip_ratio/region_mean` (the update being clipped
away), `sampling/importance_sampling_ratio/mean` (a generation-vs-training
mismatch on the vLLM colocate path), `tools/failure_frequency` (the agent
breaking its own tool calls) and `step_time` (a stall).

The full read of e30-e36 through these views is in
`pipeline/runs/e30_e36_training_dynamics_findings.md`.

## Before the E2 / E3 arms - two knobs checked against e27's real numbers

**E3 is live.** `NonTerminationPenalty` reads `env.done`, and
`BrowserGymEnvAdapter` sets it (`__init__`, `_act`, `reset`). At the time the
component's docstring listed only the deleted domains' terminal tools and not
browsergym, so this was worth confirming rather than assuming: browsergym has no
terminal tool, the env reports `done` when the page task completes after a
`click`. E3 runs under `naive_sum`, matching e27.

**E2's `max_len` should be 4096.** Completion lengths over all 300 steps:

```
per-step mean : min 351  p25 557  med 1518  p75 2254  max 3091
global        : min 242                                max 3969
within-group spread: p25 500  med 1066  p75 1572  max 2834
steps whose longest rollout exceeds 1024 / 2048 / 3072 / 4096: 216 / 160 / 77 / 0
```

The e25 rule is that `max_len` must not sit far above where completions live,
because the cosine is flat near both endpoints and the whole distribution would
land in the dead zone. Here it does not: the observed maximum is 3969, 97% of
4096, so the distribution fills the range and the median lands at progress 0.37,
on the sloped part of the curve. 3072 would centre the median better but sends
the longest rollouts of 77 of 300 steps to the flat endpoint, where the reward
cannot tell 3072 from 3969 - and those are exactly the rollouts it exists to
push down.

The within-group spread is what the reward actually has to bite on, since GRPO
compares rollouts inside one prompt-group: median 1066 tokens, p75 1572. There
is real length variance to shape at fixed correctness.

**The cosine's weight is a structurally weak lever under naive_sum.** Raising
`w` scales the cosine's length term and its own correctness gating equally; only
env_reward's fixed 1.0 stays put. Computed numerically against the real
`CosineLengthReward` on e27's own within-group spread (985 to 2051 tokens,
max_len 4096), length's share of the total advantage range reads:

```
w      1      2      4      8     16     -> asymptote
share  0.063  0.077  0.086  0.091  0.094    0.097
```

A sixteenfold weight change buys a factor of 1.5, and no weight puts length past
a tenth of the range. This does *not* explain the e9-e21 flat dose-response -
that was the token-counting bug, and a weak lever and a blind reward are
different failures. It is only the reason e28 runs one weight (1.0) rather than
a sweep: a null there would not be answered by a bigger weight, it would be
answered by the cosine's endpoint spread, which is Wu/Yeo's parameterisation and
not a knob to quietly retune.

**Both conditions act on the click-menu-2 half only.** click-dialog-2 terminates
in 50 of 50 eval episodes at 1.02 steps and 313 median tokens: no
non-termination for E3 to remove, and a cosine spread of about 0.01 against
env_reward differences of 1.0. It is gradient insurance, not a treatment family.
E2 and E3 results have to be read against the click-menu-2 half. Detail in
`pipeline/runs/e27_e1_baseline_findings.md`.

## Harvested

**e27bs4 / e28bs4 / e29bs4, the E1/E2/E3 campaign at batch_size 4** - done
2026-08-10 00:08 UTC, 52h39m for all six phases, 150 steps and 200 eval episodes
per arm. Held-out numbers, one seed, unpaired as stated:

```
arm                acc    non-term  tok(correct)   env_done  cap  no_tool  max_turns
e27bs4  E1 base    0.670    0.140       930.8         86      5      9        -
e28bs4  E2 cosine  0.650    0.220       776.3         78     18      3        1
e29bs4  E3 non-tm  0.640    0.090       845.4         91      0      9        -

shifted            0.800 / 0.820 / 0.790, tok(correct) 478.3 / 510.5 / 472.6
```

Accuracy is flat across all three and every Wilson interval overlaps, so nothing
is claimed there. The `stop_reason` column is where the arms differ, and it
differs in opposite directions: E2 moved its off-target mass from `no_tool_call`
(9 -> 3) into truncation (5 -> 18) while shortening correct episodes 17%, and E3
removed truncation entirely (5 -> 0) while leaving `no_tool_call` at 9 - so E3's
non-termination drop is a truncation drop, not a premature-stopping drop, which
is not the mechanism the penalty was written for. Both readings are provisional
until the paired analysis runs. Reports and episode files under
`pipeline/runs/e2{7,8,9}bs4-browsergym-*`; batch summary at
`pipeline/runs/batch_summary_20260810_000818.md`.

**Paired analysis done 2026-08-10**, in
`pipeline/runs/e27bs4_e28bs4_e29bs4_findings.md`. Both provisional readings above
survived, and the two that matter sharpened:

- E2's compression is paired-significant on the 55 both-correct held-out
  questions - median of per-question differences -60 tokens, CI [-160, -7], sign
  test p = 0.030. It is not gradient-matched though: `frac_reward_zero_std` is
  exactly 0.0 at all 150 steps against the control's 0.477, so E2 trained on 100%
  live prompt-groups against 52.3%. Same mechanism as e25bs4.
- E3's stop-reason transition table has exactly one off-diagonal cell in 100
  questions: 5 `hit_generation_cap` becoming `env_done`. `no_tool_call` stayed at
  9 and at the *same* 9 questions. The training indicator cannot tell truncation
  from silent stopping, and the policy took the cheaper one. E3 *is* gradient
  matched (58.0% vs 52.3%), so that finding is clean.
- Every `shifted` statistic is null. Correct episodes there run 470-510 tokens
  against 780-930 held-out, so the split cannot separate "does not transfer" from
  "no room to transfer into".

**e27paired-oldseeds** - done, 200 episodes, harvested into the section above.
Diagnostic, not an arm: config at `/workspace/e27paired-oldseeds.yaml`, kept
outside the repo on purpose. `seed_block(0) == 0`, so `seed: 0` with
`seed_offset: 100042 / 200042` reproduces the pre-fix seed bases exactly. The
run with the multi-call bug is preserved at
`runs/e27paired-oldseeds-MULTICALLBUG-qwen3-1_7b/`.

**The unpaired post-fix re-eval in `runs/e27-.../eval_report.json` must not be
quoted as a measurement of the fixes.** The seed-block fix moved eval seeds from
`seed + offset` to `seed_block(seed) + offset`, so it scored 42100000..42100099
and 42200000..42200099 against the pre-fix run's 100042..100141 and
200042..200141. Zero overlap, so its accuracy change mixes the code change with a
fresh draw of 100 MiniWoB instances - which is exactly how the multi-call bug
nearly got dismissed as sample noise. `eval_report_pre_fix.json` is the pre-fix
reference (held_out 0.780, shifted 0.790); keep it.

**e0 browsergym base model** - re-evaluated 2026-08-10, 1h31m, 200 episodes, no
adapter, on the current seed scheme (42100000.. / 42200000..). held_out 0.680,
shifted 0.810, correct-episode tokens 1035.6 / 490.5. Harvested to
`pipeline/runs/e0-browsergym-base-qwen3-1_7b/`.

**No trained arm beats it.** Paired McNemar on held_out: E1 8-vs-7 (p = 1.00), E2
15-vs-12 (p = 0.70), E3 14-vs-10 (p = 0.54), and E0's point estimate is nominally
the highest of the four. 150 GRPO steps of env-reward training did not make this
policy better at MiniWoB, so the whole bs4 campaign is a behavioural contrast at
equal competence. Say that wherever the arms are quoted.

Two structural facts the E0 pairing exposed, both per-family
(`held_out` alternates by seed parity, `tasks[seed % len(tasks)]`):

- **`click-dialog-2` is degenerate for RQ2** - 50 of 50 `env_done` in every
  trained arm. Every non-termination and truncation number in this campaign is a
  `click-menu-2` number, and a pooled rate over the split is half padding.
- **Training trades the hard family for the easy one**: `click-menu-2` accuracy
  0.58 -> 0.42-0.48, `click-dialog-2` 0.78 -> 0.84-0.88. Those cancel into the
  flat pooled number.

The 2026-08-03 e0 run (held_out 0.750, shifted 0.870) scored the pre-fix seed
bases 100042.. / 200042.. and pairs with nothing in the bs4 campaign; it is
archived on the box at `runs/_archive-e0-browsergym-base-oldseeds-20260803/`. Its
"+247 tokens of training-induced inflation on click-menu-2" **reverses** under the
bs4 geometry: E1 against E0 on that family is -286 tokens, 23 shorter against 1
longer, p < 0.0001. `e27_e1_baseline_findings.md` now carries a superseded header
saying so.

**e27 browsergym E1 baseline** - done, 300 steps + 200 eval episodes. held_out
0.780 success / 0.900 termination, shifted 0.790 / 0.850, one generation-cap hit
in 200 episodes. Findings in `pipeline/runs/e27_e1_baseline_findings.md`.

**BrowserGym difficulty probes e27probe1-4** - all done, fifteen families
measured under the real adapter. Findings in
`pipeline/runs/browsergym_difficulty_correction.md`, which supersedes the
difficulty numbers in `browsergym_feasibility_findings.md`.

**e26 finqa E1 qualification** - done. finqa disqualified (0/60 eval, 1%
per-rollout training accuracy, gradient on 10 of 300 steps). Findings in
`pipeline/runs/e26_finqa_qualification_findings.md`.

**e24/e25 4k pair** - done. Reports and train logs in
`pipeline/runs/e24-poly-4k-env-only-qwen3-1_7b/` and
`pipeline/runs/e25-poly-4k-cosine-w16-qwen3-1_7b/`; findings in
`pipeline/runs/e24_e25_4k_pair_findings.md`.

## Killed

**e27 first attempt, step 21/300 (was pid 246083).** `frac_reward_zero_std` 0.70
with mean reward 0.931 - saturated, no gradient, and success and termination had
collapsed onto one axis. Cause was difficulty measured under the first probe's
five tools and prompt rather than the adapter's two. Nothing to harvest. The
relaunched run on corrected numbers is the harvested e27 above.

## The E1/E2/E3 campaign relaunched as e27bs4/e28bs4/e29bs4

Launched 2026-08-07 19:30 UTC, batch pid 2309661, log
`/workspace/e27bs4_e28bs4_e29bs4_batch.log`. Three arms in order, train and eval
each, roughly 53h.

**The baseline had to be retrained, which is why e27bs4 exists.** The e27 run on
disk trained at `batch_size 1`: its frozen config records no `batch_size`, it ran
2026-08-05, and a19b1ff did not land until 2026-08-06. `train_log.json` settles it
without reference to any commit - `epoch 0.6` at step 300 over a 500-question set
is one prompt-group per optimizer step, and 47% of those steps had zero
within-group reward variance. Pairing a bs=4 E2 or E3 arm against it would have
mixed the reward's effect with four times the prompts and roughly twice the live
updates: the a19b1ff confound rebuilt after it was fixed. The trap is that
`configs/e27-*.yaml` says `batch_size: 4` - the config was edited after the run.

**150 steps, not 300.** At bs=4 this env costs ~365 s/it, interpolated from two
measurements that agree to 3% per completion: 94 s/it at bs=1 (e27, 28178s/300)
and 712 s/it at bs=8 (e27bs8probe, 28471s/40). 150 steps is 600 prompts and 150
optimizer updates per arm, against e27's 300 prompts and ~160 live updates - the
same count of real gradient steps on twice the data - and lands the campaign in
2.2 days instead of 4.1 on a box that has already been handed to a colleague
mid-run once.

**e28 and e29 configs were deleted rather than kept.** Neither ever produced a
number (e28's directory holds a step-83 partial with no checkpoint and no report),
so there is no void run for a header to warn about, and their descriptions carry
over verbatim into the bs4 files. `configs/e27-*.yaml` does keep a superseded
header, in the e24/e25 style, because its run is cited.

**Smoke first, and it was worth it.** Neither 86eb392's `MAX_CONCURRENT_ENVS`
sizing nor bc7c7dd's eval dispatch had ever run against browsergym. A throwaway
`e28bs4smoke` at `/workspace/e28bs4smoke.yaml` cleared the whole path in about
12 minutes: bs=4 training, env server, tool dispatch (`click` -> `env_done`,
reward 1.0), seed blocks (42100000 / 42200000), episode records, report write.
Its `hit_generation_cap` episodes are `--smoke`'s own 256-token eval cap, not a
finding. Deleted afterwards, along with its run directory.

## The poly cosine pair, re-run unconfounded

`batch_size: 4`, `max_steps: 150`, otherwise identical to e24/e25 - the `diff`
is three lines each. Log `/workspace/e24_e25_bs4.log`, configs
`/workspace/e2{4,5}bs4-*.yaml`.

This is the first cosine test that is clean on both known defects at once:

- **Token counting.** e24/e25 ran 2026-07-29 with `model_token_count` reading 8%
  of the real completion, because Qwen3 puts the think block in
  `reasoning_content`. Fixed since, verified on the box before the e28 launch.
- **The batch-size confound below.** At `batch_size: 4` a step is dead only if all
  four groups saturate (0.46^4 = 4.5%), so the env-only baseline gets a gradient
  on roughly 95% of steps instead of 43%, and stops being trained 300x less than
  the arm it is compared against.

150 steps at batch_size 4 is 600 prompts per arm, double the 300 the old runs
saw, with far better conditioned updates.

Cost, corrected: poly is **not** cheaper per step than browsergym. The stored
logs show e24 took 9h50m and e25 8h17m at 95-118 s/it, the same rate. The earlier
"~6h/arm" came from a 2048-budget run and was wrong. Poly wins only because the
pair is two arms rather than three: about 36h against 84h for browsergym.

ASSUMPTION: `gpu_memory_utilization: 0.23` leaves vLLM roughly 5 GB, which cannot
hold 32 sequences at 5120 tokens, so it schedules within budget and the run is
slower than 4x rather than failing. Same trade as the browsergym probe, where it
held. Watching the step rate.

## batch_size 1 confounded every treatment-vs-baseline comparison ever run

The batch-size probe passed, and checking whether the defect reached other runs
turned up something larger. **No config in this repo has ever set
`batch_size`**, so every experiment trained one prompt per optimizer step. That
does not hit all arms equally:

```
                                       gradient   grad_norm median
ENV-ONLY arms (baselines)
  e10  poly env-only                      41%        2.51e-04
  e12  poly env-only hibudget             41%        2.25e-04
  e24  poly env-only 4k                   43%        2.32e-04
  e20  countdown env-only                 50%        5.85e-03
  e27  browsergym env-only (x3)         50-54%    2.5e-03..9.5e-03
  e26  finqa                               3%        1.47e-04

COSINE / ENTROPY arms (treatments)
  e11  poly cosine hibudget                74%        8.70e-02
  e13  poly cosine w4                      79%        7.89e-02
  e17  poly cosine w16                     71%        7.63e-02
  e18  poly cosine w16 naive_sum           73%        8.16e-02
  e25  poly cosine 4k                      77%        5.11e-02
  e21  countdown cosine                    68%        4.44e-02
  e19  poly entropy                       100%        1.22e-01
```

Three matched pairs - e12/e11, e24/e25, e20/e21 - and the split is clean along
env-only versus shaped-reward. Every treatment arm got roughly twice the steps
with a gradient, at a magnitude about 300x larger.

**The mechanism is not a bug, which is why it went unseen.** `env_reward` is
binary, so a prompt-group whose 8 rollouts share a correctness label has zero
within-group variance and contributes nothing after z-scoring. The cosine reward
is continuous in length and always has variance. At batch_size 1, where a step is
one group, that difference *is* the training signal.

So the e9-e25 campaign never compared two versions of one training run. It
compared a baseline that barely trained against a treatment arm that did, and any
difference between them mixes the reward's shape with 300x more gradient. e28
against e27 would have reproduced it exactly.

**Raising batch_size removes the confound as a side effect.** Not because
`env_reward` gains variance across prompts - it cannot help, because TRL centres
on the per-group mean (`grpo_trainer.py:2177`, `scale_rewards` defaults to
`"group"`), so cross-group differences never reach an advantage. It works because
an optimizer step accumulates gradient over every group in the batch, and is dead
only when *all* of them are internally uniform:

```
                        steps with gradient    grad_norm median   min        max
e27bs8probe (bs=8)         40/40 = 100%           0.0398        0.0103    0.0944
e27 run1    (bs=1)         20/40 =  50%           0.0005        0.00e+00  0.4231
e27 run2    (bs=1)         19/40 =  48%           0.0007        0.00e+00  0.8264
```

The baseline moves from 300x below the cosine arms to within 2x of them.
`frac_reward_zero_std` stayed at 0.419, confirming that individual prompts
saturate exactly as often as before - a step is simply no longer one prompt.
`tools/failure_frequency` was 0.000 across all 40 steps at 64 concurrent
browsers, and clipping averaged 0.025.

Measured cost: 674 s/it for 64 completions, so 300 steps is 56h. `batch_size: 4`
leaves 0.46^4 = 4.5% dead steps, still about 95% coverage, at roughly half the
rate - near 28h for 300 steps, which looks like the better point on the curve.

40 steps cannot show whether training now *learns*; the reward curve is still
flat (0.725 / 0.648 / 0.631 / 0.713 by quarter). The probe answers the gradient
question only.

Also worth recording: e26 finqa trained on 3% of its steps. Its disqualification
stands - 1% per-rollout accuracy means nearly every group is uniformly wrong -
but the stated cause should be that the task is too hard to produce variance, not
that the model cannot learn it.

## The superseded probe writeup

`batch_size: 8`, `max_steps: 40`, everything else identical to e27 - the `diff`
is three lines. Train only: 40 steps cannot produce a good policy, so an eval
would burn 3h measuring nothing. The question is whether the gradient signal
works, and that is answered from `train_log.json`.

**The right yardstick is "steps with any gradient", not
`frac_reward_zero_std`.** That metric is the fraction of prompt-*groups* with
zero variance, so at batch_size 8 it should stay near 0.47 - roughly half of
individual prompts saturate either way. What must change is that a step now
draws on 8 groups instead of 1, so a step is dead only if all 8 saturate at
once: expected to go from ~50% of steps to ~99%.

Pass looks like: steps-with-gradient near 100%, and a reward curve that acquires
a trend instead of wandering. Fail looks like either unchanged, which would mean
the batch size was never the constraint.

Resource check before launch: 188 GB RAM with 174 free, 48 CPUs, GPU empty, so
64 concurrent playwright browsers are affordable. `max_concurrent=64` confirmed
in the launch banner.

ASSUMPTION: `gpu_memory_utilization: 0.30` leaves vLLM about 7 GB of KV cache,
which cannot hold 64 sequences at 4096 tokens simultaneously. vLLM schedules
within its budget rather than failing, so this costs step rate, not correctness.
The step rate is being watched to confirm; if it scales linearly with completions
(about 750 s/it) the run takes 8.4h, and if vLLM batches well it is far less.

## ROOT CAUSE: every optimizer step trains on a single prompt

`batch_size` is not set in any browsergym config, and `grpo_runner.py:105`
defaults it to 1:

```
total_completions = batch_size(1) * n_rollouts(8) = 8
micro = 1  ->  grad_accum = 8  ->  one optimizer step = ONE prompt-group
```

When all 8 rollouts of that one prompt share a correctness label the group has
zero advantage variance and the step contributes nothing. Measured across three
runs, that is about half of them:

```
        reward by third              frac_reward_zero_std   steps with ANY gradient
run1    0.746  0.650  0.708                0.473                158/300
run2    0.750  0.674  0.723                0.500                150/300
old     0.631  0.677  0.728                0.460                162/300
```

So each run is roughly 150 gradient updates, each derived from a single
question. That explains all three symptoms at once and needs no other cause: no
learning trend in any run, half the steps dead, and a parameter trajectory
dominated by which few prompts happened to produce signal.

**e27rep2 measured the consequence.** Identical config, identical seed 42,
identical question set - `diff` against the run that produced 0.650 is one line,
`experiment_id`:

```
held_out    click-menu-2     0.400 -> 0.280   lost 7 gained 1   p=0.070
            click-dialog-2   0.900 -> 0.840   lost 3 gained 0   p=0.250
            OVERALL          0.650 -> 0.560
shifted     OVERALL          0.820 -> 0.800
```

Run nondeterminism alone moves held_out 9pp. The question draw was never the
main cause, and one seed per arm is not defensible as things stand.

**Token noise is smaller than accuracy noise**, which matters because token
efficiency is the actual outcome:

```
correct-episode median tokens, two identical runs        n
  click-dialog-2               244 ->  278   +14%       42
  click-checkboxes-transfer    581 ->  513   -12%       45
  navigate-tree                312 ->  312     0%       34
  click-menu-2                1290 -> 1636   +27%       13  (small n)
```

About +/-13% on the well-populated families, against the -24% the e24/e25 poly
pair measured for a cosine arm. Roughly 2x noise: marginal at one seed,
workable at three - but only once training does something at all.

**Nothing should launch until batch_size is decided.** Raising it to 4-8 makes
zero-variance steps nearly impossible (every prompt in the batch would have to
saturate) and cuts gradient variance proportionally, but multiplies generation
cost per step. At a fixed ~8h budget the trade is 300 single-prompt steps
against roughly 37 eight-prompt steps, and 37 optimizer steps at LoRA LR 5e-6 is
probably too few. Doing this properly looks like 20-60h per run, which is a
change to the compute budget of the whole thesis, not a config tweak.

## ANSWERED TWICE: no bug. e27 at n=1 is not a usable baseline.

The zero point landed. All three on identical seeds under post-fix code:

```
click-menu-2 (n=50)     acc     non-term   correct-tok med   vs base
  base (e0)            0.600     17/50         2106           -
  old policy           0.660     11/50         1861           lost 0 gained 3  p=0.250
  new policy           0.480     18/50         1262           lost 6 gained 0  p=0.031

click-dialog-2 (n=50)
  base 0.840 / old 0.840 / new 0.760          base->old: 5 lost 5 gained, p=1.000

OVERALL held_out    base 0.720   old 0.750   new 0.620
```

The retrained policy is significantly worse than **not training at all** on
click-menu-2. The old run's entire benefit was termination (non-term 17/50 ->
11/50); the new run failed to learn it (17/50 -> 18/50).

The shifted split shows nothing at all - base is as good as both policies:

```
shifted (n=50 each)          base    old policy   new policy
  navigate-tree              0.660     0.620        0.640     both p>=0.625 vs base
  click-checkboxes-transfer  0.940     0.940        0.960     both p=1.000  vs base
  OVERALL                    0.800     0.780        0.800
```

Put together, 300 steps of task-success GRPO on this domain does nothing on the
untrained families and, on the trained ones, ranges from nothing (old run: 0
lost, 3 gained on click-menu-2, p=0.250) to significant harm (new run: 6 lost, 0
gained, p=0.031). The harvested e27 finding said training bought no measurable
accuracy; with the base model measured under the same code on the same seeds,
the stronger statement holds.

**The cause is not a bug.** Every training-path change in `8a01cc8` was traced:

- `max_tool_calling_iterations` reads as the obvious suspect from the commit
  message, but the old code was `if max_turns > 0: kwargs[...] = max_turns` and
  browsergym sets `max_turns: 8`. Both versions pass 8. The fix only changes
  domains that leave `max_turns` unset.
- `token_entropy` was deleted and `cosine_length` changed; e27 uses neither.
  `env_reward` is untouched.
- The rest is log dumping, smoke handling and checkpoint marking - no gradient
  path.
- The two frozen `config.yaml` files differ by one eval-only key
  (`reference_report`).

One difference remains: `seed_base=seed_block(seed)` changed which 500 questions
seed 42 trains on. Same code, same hyperparameters, different draw.

**So this is run-to-run variance, and it is large enough to invalidate the
experimental design as it stands.** One run of this config landed at +0.03
against base, another at -0.10 and significantly so. e28 and e29 at one seed each
cannot be read against an e27 that swings 13pp on question draw alone - the
noise is bigger than the token-efficiency effect they exist to measure.

Note for the design: under the old scheme seeds 42/43/44 shared 499 of 500
questions, so a seed sweep would have measured training noise only. Under the
fixed scheme a seed sweep measures question draw and training noise together,
which is the honest quantity but a larger one.

## Superseded observation, kept for the record

`e27retrain-oldseeds` landed. Paired on identical seeds, post-fix code on both
sides, so the policy is the only difference:

```
held_out                     old policy -> new policy   flips        p       non-term
  click-menu-2                  0.660  ->  0.480        lost 9 gain 0  0.004   11/50 -> 18/50
  click-dialog-2                0.840  ->  0.760        lost 7 gain 3  0.344    0/50 ->  1/50
  OVERALL                       0.750  ->  0.620

shifted
  navigate-tree                 0.620  ->  0.640        lost 0 gain 1  1.000   19/50 -> 17/50
  click-checkboxes-transfer     0.940  ->  0.960        lost 0 gain 1  1.000    3/50 ->  2/50
  OVERALL                       0.780  ->  0.800
```

Nine losses and zero gains on click-menu-2. Both untrained shifted families are
strictly non-worse - zero losses, one gain each. So the damage is confined to
click-menu-2, the harder of the two families the run trains on.

The earlier unpaired 0.660 -> 0.400 splits into both causes, policy dominating:

```
0.660  old policy, old seeds
0.480  new policy, old seeds   <- policy  -0.18  (significant)
0.400  new policy, new seeds   <- seeds   -0.08
```

The failure mode is termination, not wrong answers. click-menu-2 non-termination
went 11/50 to 18/50, with five `hit_generation_cap` where the old policy had
none, while correct-episode tokens *fell* from 1861 to 1262.

**Zero point running.** Neither policy tells us whether the retrain fell below
where training started, because e0's only report is pre-fix code on pre-fix
seeds. `e0-oldseeds` runs the base model with no adapter over the same question
set under post-fix code. Config `/workspace/e0-oldseeds.yaml`, log
`/workspace/e0_oldseeds.log`. Base near 0.66 on click-menu-2 means this retrain
actively damaged the policy; base near 0.48 means training never helped there and
the old run's 0.66 was the outlier.

Two candidates once the zero point lands, in order: the seed-block fix moved
training onto different click-menu-2 instances, or one of the other fifteen
training-path fixes changed the gradient. `checkpoint-100/200/300` are on disk,
so the regression can be bisected across training without retraining anything.

**e28/e29 stay held.**

## Original observation, kept for the record

e27 retrained cleanly - 300 steps in 7h50m, training curve indistinguishable from
the pre-fix run (both wander 0.62-0.75, both end at 0.756 over the last 50 steps,
`frac_reward_zero_std` 0.41-0.53 in both). Then the eval came back split:

```
held_out              NEW      OLD pre-fix   OLD post-fix(old seeds)
  click-menu-2       0.400       0.700           0.660      <- trained on
  click-dialog-2     0.900       0.860           0.840      <- trained on
  overall            0.650       0.780           0.750

shifted
  navigate-tree      0.680       0.620           0.620      <- never trained
  click-checkbox-tr  0.960       0.960           0.940      <- never trained
  overall            0.820       0.790           0.780
```

Better on both untrained families, worse only on click-menu-2. Wilson intervals
on click-menu-2 do not overlap: 0.400 [0.267, 0.549] against 0.660 [0.521,
0.777]. Its non-terminating episodes went 10/50 to 15/50, including four
`hit_generation_cap` where both older runs had none.

The task mix is not the explanation, checked rather than assumed:
`adapter.py:122` is `self._tasks[s % len(self._tasks)]` and both seed bases are
even, so every run above is exactly 50/50.

**The comparison is unpaired, which is the whole problem.** The seed-block fix
moved the eval to 42100000 / 42200000 while the older reports scored 100042 /
200042 - disjoint question sets, so the difference mixes the new policy with a
fresh draw. Two live candidates: the retrain regressed on click-menu-2, or the
new click-menu-2 instances are harder.

`e27retrain-oldseeds` separates them by running the retrained checkpoint over the
old question set, so the policy is the only thing that differs from
`e27paired-oldseeds`. Config at `/workspace/e27retrain-oldseeds.yaml`, log at
`/workspace/e27retrain_oldseeds.log`. click-menu-2 near 0.66 means the new seeds
are harder; near 0.40 means the retrain regressed.

**e28/e29 are held until this resolves.** They use e27 as their baseline, and
20 GPU-hours of arms against a baseline that cannot be explained is how the
e9-e21 sweep became uninterpretable.

**Also still true: the seed-block fix breaks the e0 pairing.** Training mean
reward ran 0.744 against the old run's 0.634 over the same steps - same config,
so that is seed 42 landing on different questions.
`runs/e0-browsergym-base-qwen3-1_7b/episodes_held_out.jsonl` holds seeds
100042..100141 while the retrained e27 scored 42100000..42100099, so the paired
McNemar in `e27_e1_baseline_findings.md` - what made the shifted transfer loss
significant at p=0.021 - cannot be recomputed against the new e27.

**Step-6 and step-98 health checks both passed** and are recorded here because
they rule out the cheap explanations for the drop. Gradient signal was live
(`frac_reward_zero_std` 0.47 at mean reward 0.744, against the 0.70 at 0.931 that
got attempt 1 killed for saturation). `tools/failure_frequency` was 0.000 on
every logged step, so the adapter was never talking to a stale server. Clipping
came in *below* the pre-fix run over the same 98 steps (mean 0.022 vs 0.026, max
0.375 both, longest completion 3842 against a 4096 cap), so e28's `max_len: 4096`
stands and the step-2 spike of 0.375 was noise.

One re-eval fixes both open problems, because e0's token figures also carry the
~400/episode multi-call inflation that the "+247 median tokens" result rests on.
Preserve the existing directory first, the same way e27's was, since
`--base-model` writes into `runs/<experiment_id>/` regardless:

```
mv runs/e0-browsergym-base-qwen3-1_7b runs/e0-PREFIXCODE-browsergym-base-qwen3-1_7b
cd /workspace/master-thesis-code/pipeline && setsid nohup ../.venv/bin/python -m eval.runner \
  --config configs/e0-browsergym-base-qwen3-1_7b.yaml --base-model \
  > /workspace/e0_reeval.log 2>&1 < /dev/null &
```

Log at `/workspace/e27_retrain.log`. The pre-fix-code run is preserved at
`runs/e27-PREFIXCODE-browsergym-e1-baseline-qwen3-1_7b/` rather than overwritten,
because it holds `eval_report_pre_fix.json` and the episode files the paired
probe was measured against, plus its own checkpoints. The retrain therefore
writes into a clean `runs/e27-browsergym-e1-baseline-qwen3-1_7b/` and the
overwrite guard stays armed.

## The eval dispatched one tool call per turn. TRL dispatches all of them.

Found 2026-08-04 by the paired probe, which is the only reason it was found: the
unpaired re-eval showed the same drop and blamed it on the sample.

The first paired run (kept at `runs/e27paired-oldseeds-MULTICALLBUG-qwen3-1_7b/`)
came back held_out 0.780 -> 0.750 and shifted 0.790 -> **0.600**, with **19
losses and 0 gains** on shifted. One-directional, so not noise.

Replaying the worst seed (200051, `python /workspace/debug_turn.py 200051 6`)
showed what happens. The model emits four clicks in one turn - bb, Gppj, Cxrb,
Submit, exactly the task. The loop dispatched the first and appended the parsed
message advertising all four. The next turn's prompt therefore held four
`<tool_call>` blocks answered by a single `<tool_response>`, and the model read
the three unanswered ones as having succeeded: *"The task is complete. The
checkboxes have been selected, and the Submit button has been clicked."* No tool
call, episode over, scored wrong.

Both eval behaviours were wrong, in different ways:

- **Before the review fixes**, the loop appended a stub rebuilt from the one
  dispatched call. Self-consistent, so the model just re-requested the dropped
  clicks over later turns and got there eventually - at 4 steps and 2848 tokens.
  Divergent from training, and it inflated tokens and steps on every multi-click
  task.
- **After them**, appending the parsed message while still dispatching one call
  made the transcript inconsistent, which is what cost the 19 episodes.

`trl/trainer/grpo_trainer.py` ("Call the tools, and build the new prompt")
appends the full assistant message and then loops over `tool_call_list`,
executing every call. Training has always done this. So the fix is to dispatch
all of them and append one tool response per call, which is now what
`_run_multiturn_episodes` does (`_first_tool_call` became `_tool_calls`).

Verified on the same seed: four calls dispatched, env done, reward 1.0, **915
tokens in one turn** against 2848 in four. 253 tests on the box, 240 locally,
including four new ones in `test_multiturn_eval.py` that pin the multi-call
transcript shape.

**Consequences for numbers already written up.** Training is unaffected - TRL
did this correctly all along, so e27's policy is fine. Every eval number ever
produced by this pipeline was measured one-call-per-turn, which on multi-click
families overstates tokens and steps by roughly 3x. e0-vs-e27 in
`e27_e1_baseline_findings.md` is still internally valid, since both arms were
measured the same way, but its absolute token figures are not comparable to
anything measured after today and the "+247 median tokens" result there needs
re-deriving before it is cited.

## The paired probe: the fixes are clean, and the eval got harder on purpose

`e27paired-oldseeds` finished 12:17 UTC, 200 episodes, post-fix code over the
pre-fix question set. Diff with `/workspace/paired_diff.py`.

```
                        held_out            shifted
accuracy         0.780 -> 0.750      0.790 -> 0.780
flips            3 lost / 0 gained   2 lost / 1 gained
both-correct     28 shorter/5 longer 34 shorter/0 longer
                 mean -319.4 tok     mean -271.2 tok

pooled n=200  McNemar lost 5 gained 1  p=0.219
token sign test  held_out p=6.6e-05   shifted p=1.2e-10
all episodes  mean -396.1 tokens
```

Accuracy does not move detectably. Token count does, hard, in one direction:
shifted has zero episodes that got *longer* out of 77 both-correct pairs. A
further 15 held_out and 10 shifted episodes were relabelled without changing
correctness, e.g. `no_tool_call/2st/3746tok -> max_turns/8st/2864tok` - same
failure, honest stop reason, 900 fewer phantom tokens. Mean steps rise (1.78 ->
2.33) because a step is now a dispatched call, so a four-click turn counts four.

**All five losses were replayed under both loop modes** (`debug_turn.py <seed>
10 [--first-only]`, where `--first-only` reproduces the pre-fix dispatch). Two
distinct mechanisms, both of them the old loop handing the model information
that training never gives it:

- **The pre-fix stub dropped `reasoning_content`.** Seed 100106, turn 0 is
  byte-identical in both modes. Turn 1's prompt is 1732 tokens post-fix against
  548 pre-fix, and the gap is the model's own 1204-token think block. Rebuilding
  a stub from `{name, arguments}` silently discarded it. With the think block in
  context the model clicks bid 44 and scores 0; without it, bid 41 and scores 1.
- **The pre-fix loop bought extra observations with the dropped calls.** Seed
  200063, the model asks for clicks 21/24/27/32 in one turn. Post-fix dispatches
  all four blind, the 4th bid is wrong, and the next turn declares the task
  complete. Pre-fix dispatched only 21, so the model saw three more page states
  and revised its way to 21/27/24/36, which is right.

**TRL concatenates, it does not re-render**, which settles which behaviour is
faithful: `grpo_trainer.py:1578` is commented "Build token IDs by concatenation:
prompt + completion + tool_suffix", and line 1590 does
`prompt_ids + completion_ids + suffix_ids`. The raw generated tokens carry the
think block forward verbatim, and every call in `tool_call_list` is dispatched.
The post-fix eval re-renders through `apply_chat_template` instead, but arrives
at the same content - 401 prompt + 1204 completion + ~127 tool and framing = the
1732 observed. So both flip mechanisms are the eval ceasing to be easier than
training. Pre-fix accuracy was optimistic by about 2pp (ns) and long by about 400
tokens.

## Queued

Note of 2026-11-25: this queue is run history from 2026-08-05. It belongs to
the development campaign archived under
`pipeline/runs/archive/development-2026-09-24/` and is not open work.

All 16 review fixes are applied and verified (`pipeline/FIX_PLAN.md`), and the
paired probe above clears them. Both the eval loop and the training path changed,
so nothing measured before today is comparable to anything measured after. Three
GPU jobs, in order:

1. **Done 2026-08-05 00:31.** Retrain e27 + eval. Required because the seed-block
   fix changes which questions seed 42 trains on, and e28/e29 must share e27's
   scheme. `runs/e27-browsergym-e1-baseline-qwen3-1_7b/` now carries
   `checkpoint-100/-200/-300/-final`, `train_log.json` and a 2-split
   `eval_report.json` (held_out 0.65, shifted 0.82).
2. **Still open.** Re-eval e0 on the new seed scheme (~3.3h), command above.
   Blocks the e0-vs-e27 pairing and the "+247 median tokens" re-derivation, both
   of which `e27_e1_baseline_findings.md` currently rests on. The only two
   browsergym e0 reports on the box are `e0-browsergym-base` (Aug 3, pre-fix,
   0.75 / 0.87 - the one the findings quote) and `e0-oldseeds` (Aug 5, 0.72 /
   0.80), which reproduces the *pre*-fix seed bases as e27paired-oldseeds' partner.
   Neither is the new-seed e0.
3. **Still open.** Launch e28/e29 (~20h). No `e29-*` run directory exists at all,
   and `e28-*` holds the step-83 partial: no checkpoint, no report.

`runs/e27-.../eval_report_pre_fix.json` is the pre-fix reference (100 episodes
per split, held_out 0.780, shifted 0.790). Do not delete it until step 1's diff
is written up. Its `.md` was removed on purpose - a re-eval rewrites it, and the
4-episode smoke numbers that briefly sat there were worse than nothing.

`--smoke` now refuses to write into a run dir holding a real report, so the
accident that produced that state cannot recur.

## e28/e29 stopped at step 83/300 - GPU handed to a colleague, not a failure

Stopped 10:40 UTC Aug 3 after 2h20m, by decision, to free the box for someone
else. The run was healthy: the cosine fix had already been confirmed live
(below), and there was no fault of any kind. Killed in order - batch parent
783675 first so it could not launch e29 as the trainer exited, then the watcher
786026, then train 783676; the browsergym env server 783870 orphaned rather than
following its parent and needed a separate SIGTERM. Verify with
`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader` returning
empty, not just with `ps`. The MiniWoB static server on :8080 (pid 217225) was
left up on purpose - it is shared infrastructure and does not survive a restart.

**Nothing to harvest, and nothing to resume from.** The run directory holds
`config.yaml` and `batch_train.log` only. The per-step reward curves survive as
text in that log; `train_log.json` does not, because `_save_train_log` runs after
`trainer.train()` returns and a kill never reaches it.

Relaunch from scratch, both arms, no code change needed - the batch skip
predicate wants `checkpoint-final` to skip training, so the partial directory
will not be mistaken for a finished run:

```
cd /workspace/master-thesis-code/pipeline && setsid nohup ../.venv/bin/python -m training.batch \
  configs/e28-browsergym-e2-cosine-qwen3-1_7b.yaml \
  configs/e29-browsergym-e3-nontermination-qwen3-1_7b.yaml \
  --train --eval --force > /workspace/e28_e29_batch.log 2>&1 < /dev/null &
```

The venv is at the repo root, so it is `../.venv/bin/python` from `pipeline/`;
an earlier version of this command said `.venv/bin/python` and would have died on
the spot. `setsid` and `< /dev/null` are what let the job outlive the ssh drops.

Budget about 8.7h for e28 train at the observed 105 s/it, then its eval, then e29
in full - roughly 20h for the pair. Check :8080 and :8000 first, per the launch
checklist below.

**Checkpoints do get written every 100 steps, and the runner's docstring says
otherwise.** `grpo_runner.py:186` claims "save_strategy is off (we save only the
final LoRA)". It is not: `GRPOConfig.save_strategy` defaults to `STEPS`, the
runner passes `save_steps=100`, and e27's directory carries `checkpoint-100`,
`-200`, `-300` and `-final` at 681M total. So this kill at step 83 missed the
first checkpoint by 17 steps, about 30 minutes. Worth knowing for the next
handover: stopping just past a hundred-step boundary costs far less than stopping
just before one. It would still not be resumable as things stand -
`resume_from_checkpoint` appears nowhere in the pipeline and `runner.train()`
calls `trainer.train()` with no resume argument - but `save_only_model` is False,
so the optimizer state is on disk and wiring it is small if it ever matters.

**The fix was verified on the box before this launch**, because it had never run
there:

```
before: model_token_count [18, 1024]   vs completion_ids [1024, 1024]   ratio 0.018
after : model_token_count [880, 1024]  vs completion_ids [1024, 1024]   ratio 0.86 / 1.00
```

0.86 is correct rather than residual error - `completion_ids` includes the
injected 332-character page and the chat framing, which the reward deliberately
excludes. 880 assistant tokens plus about 144 of tool and framing is 1024.

**Early check at step 12, 09:00 UTC: PASSED.** The signature was
`reward/CosineLengthReward/raw_std` on steps where `reward/EnvReward/raw_std` is
0 - under the bug it read 0.0002 there, because the cosine's only variance came
from the correctness gate.

```
uniform-correctness steps (env_std = 0): 5 of 12
cosine raw_std on those: min 0.0647  median 0.0944  max 0.1196
```

About 470x the buggy value, and the sign structure is right as well: step 5 is
all-wrong at mean_len 2336 with cos_mean -0.71, step 8 all-correct at mean_len
1909 with +0.78. Correct-and-short rewarded, wrong-and-long penalised least -
the Wu/Yeo cell structure, which a reward reading 8% of the length could not
produce. Mean lengths run 1900-2700 with within-group spreads of 1200-3000, so
there is real length variance for it to bite on.

The ssh outage ran 07:55-08:30 UTC and recurred briefly around 09:20, both times
self-healing. Neither touched the run: uptime reads 81 days, tqdm is continuous
across both windows, and `/workspace/completion_dump.json` from 07:56 survived.

## e28 first attempt, KILLED at step 8/300 - the cosine was measuring the wrong quantity

The earlier kill the same morning, not the handover above. Killed 07:47 UTC (was
batch 769998, train 769999). Not inert - wrong.

Decoding the logged cosine values against TRL's own length counter:

| step | mean_len | cos_mean | cos_std | env_mean | implied n_tokens |
|---|---|---|---|---|---|
| 4 | 508 | +0.9999 | 3.4e-05 | 1.0 all correct | ~37 |
| 3 | 2728 | -0.9996 | 2.0e-04 | 0 all wrong | ~73 |
| 6 | 2202 | -0.9998 | 1.6e-04 | 0 | ~52 |

`model_token_count` is counting 1-3% of the real completion. Every bit of the
cosine's variance comes from the correct/wrong split: when all eight rollouts
share a correctness label its std is about 0.0002, so it carries no length
information at all. Steps 1 and 2, which had mixed correctness, show std 0.66
and 0.97 - that is the correctness gate talking, not length.

The step-30 check caught this at step 8 only because it was armed to print
`contrib_l1` per component. Without it the run would have finished in 12 hours
looking like a clean null.

**Root cause, dumped rather than inferred.** The real completion object TRL
hands a reward function:

```
roles          : ['assistant', 'tool', 'assistant']
msg keys       : [['content', 'reasoning_content', 'role', 'tool_calls'],
                  ['content', 'name', 'role'],
                  ['content', 'role']]
msg 0: content 0 chars, tool_calls True     <- think block is in reasoning_content
msg 2: content '<think>\nOkay, so the user...'  <- final tool-less msg keeps it inline
model_token_count: [18, 1024]    completion_ids: [1024, 1024]
```

transformers' chat parser splits a Qwen3 response so the think block lands in
**`reasoning_content`** on any assistant message carrying a tool call.
`model_token_count` read `content` and `tool_calls` only, so it counted 18
tokens of a 1024-token completion. For Qwen3 the think block is the generation;
everything else is a ten-token tool call.

Two paths were consistent with the symptom and reasoning from the source picked
the wrong one - TRL guards `parse_response` on `tokenizer.response_schema`, and a
freshly loaded `Qwen/Qwen3-1.7B` reports that as None, which predicts the plain
`batch_decode` fallback and correct counting. The dump settled it in one run.
Third time in this project that reasoning about an interface beat looking at it,
and the third time it was wrong.

**Fixed** in `training/rewards/utils.py`: `reasoning_content` is now summed
alongside `content`, with a regression test built from the dumped shape rather
than a synthetic one. The old tests passed throughout - they exercised the
function against messages this pipeline never produces.

**e9-e25 measured the same thing - checked, confirmed.** The poly cosine
campaign ran the same model through the same multi-turn path (reasoning_gym's
`answer` tool produces an assistant + tool pair, so `_is_multiturn` is true and
this counter was used). Decoding e25's `train_log.json` over its 166 non-capped
uniform-correctness steps: actual median length 859, implied 71, ratio 0.083,
pearson r +0.671 between implied and actual, cosine `raw_std` median 0.00017.
The whole campaign is void. Write-up in
`pipeline/runs/cosine_token_count_bug_findings.md`; never cite that null.

**e29 is unaffected** - `NonTerminationPenalty` reads `env.done` and never
touches token counts. It was killed only because it shared the batch parent, and
can relaunch as soon as the GPU is free.

**ssh proxy dropped 05:30-07:25 UTC**, `Connection refused` on the forwarded port
while the host answered ICMP at 0% loss. Same devpod failure as 12:54-14:58 on
Aug 2. e0 ran through it untouched and finished at 07:25. Do not relaunch on a
refused connection.

## e0 landed: the E1 baseline is weaker than it looked

Paired on identical seeds, McNemar exact:

```
held_out accuracy  0.750 -> 0.780   lost 4  gained 7   p=0.549
shifted  accuracy  0.870 -> 0.790   lost 9  gained 1   p=0.021
click-menu-2 tokens, 33 both-correct seeds: +247 median, 23 longer / 10 shorter, p=0.035
```

Three hundred steps of task-success-only GRPO bought no measurable accuracy
where it trained and cost a significant amount where it did not, while inflating
length on the one family that has length to inflate. That last part is headroom
for E2 rather than a problem.

The probe-based version overstated the transfer loss: navigate-tree probed 0.85
at n=20 but pairs against 0.74 here, so the drop is 0.12, not 0.23. Second time
a 20-episode browsergym estimate has moved by more than a tenth.

Full analysis, including why the pooled per-split token median is an artifact of
the bimodal mix and must not be reported, is in
`pipeline/runs/e27_e1_baseline_findings.md`.

## Within-batch action-budget boundary, 2026-10-13

The tic-tac-toe review exposed an execution-boundary assumption that configured
caps and retained-token checks do not verify. The evaluator charges feedback
between actions but tests exhaustion only before the next model turn. The
pinned native training wrapper also executes a precommitted batch before its
continuation-length check, with terminal feedback retained for audit and
oversized continuation feedback rolled back after tool side effects. A model
can therefore obtain additional environment actions after feedback exhausts the
allowance, without another model generation. Distinguish this from a single
last feedback overshoot and from GPU model-input length.

The measured impact, original comparison, and explicitly exploratory saved-prefix
sensitivity belong in `pipeline/runs/tic_tac_toe_s4230_findings.md`. A CPU-only
reproduction and pinned-tokenizer recount are saved in the campaign's
`final-analysis-20261013/` directory. No pipeline source was changed. Resolve the
intended batch/continuation versus per-action boundary explicitly before changing
training/evaluation semantics; do not silently reinterpret old results or fix only
one side. Earlier campaigns share the path but have not been recounted for this
issue. Their scope of impact remains unassessed.

After reviewing this evidence on 2026-10-13, the user accepted the implemented
batch/continuation semantics for tic-tac-toe. The interpretation and sensitivity
are recorded in its findings; the earlier report is preserved in the campaign's
`interpretation-20261013/` directory. This resolves the campaign interpretation
blocker without changing training/evaluation semantics or replacing native scores.

## Checkbox E2 moved to the personal RTX 4090 host (2026-10-16)

The user authorized continuing the interrupted checkbox experiment on
`omarchy-home`. Work lives in `~/experiments/master-thesis`, with an immutable
pipeline snapshot in `code/` and user-owned runtime, model cache and browser
installation alongside it. No system package, driver or permanent power-setting
change was needed. The original GPU 0 deployment on gpu-l4 remains stopped.

The old E2 had no checkpoint, so the new `-home` ID starts fresh at seed 4232.
The source was copied from the frozen checkbox deployment and matched all 42
manifest hashes. The E2 config changes only its run ID and OpenEnv path. All 42
E0/E1 harvested artifact hashes were checked before transfer. Frozen-source CPU
tests passed (515 passed, seven skipped); all 16 native control records matched
the originals exactly on the new host. The new manifest preserves strict stack,
source, baseline and GPU checks. Runtime details and comparison qualifications
are in `pipeline/runs/click-checkboxes-soft-home-s4232-ops/CONTINUATION.md`.

Arch is not an officially supported Playwright host; the pinned installer used
its Ubuntu 20.04 Chromium build. Native adapter checks passed unchanged. The
Python/package versions match the L4 run, but the GPU, kernel and libc do not. Preserve this as a comparison confound, including for timing claims.

A direct SSH session could acquire an idle inhibitor but not a sleep inhibitor
without interactive authentication. The authorized run uses a transient user
service with no restart policy and a scoped idle inhibitor. Explicit suspend,
logout, reboot or power-off can still interrupt it. Do not automatically restart
a failed experiment.

Monitoring now combines tabs on gpu-l4 and checkbox on omarchy-home through
`click-checkboxes-soft-home-s4232-ops/monitor_hosts.py`. Each host retains its
own verified timestamp and snapshot when unreachable. A one-host mirror must
not replace the combined root RUNNING.md.

## Matched placebo deployment, 2026-10-18

Decision 0028 and `docs/plans/placebo-l010-campaign.md` own the five-family
weight-0.1 placebo protocol. L4 remains the primary training host; the private
home desktop is auxiliary. The final queues contain three L4 cells and two home
cells. A home inbox native-reset preflight changed the initial HTML for one of
three reference seeds despite matching pinned packages and sources. No inbox
training began there; retain the failed preflight under the placebo operations
directory and execute inbox on L4. Host acceptance does not replace observation
checks.

The first L4 controller exited at a port bind before creating a run directory.
Both required ports later bound successfully; the prelaunch evidence is retained
in `prelaunch-port-failure-20261018T080000/` on L4. No training was retried.
The allocation correction arrived while checkbox was running. Its original
queue supervisor held the old three-cell plan in memory. Replacing queue.json
alone would not change that plan. Only that supervisor was stopped with SIGSTOP;
a replacement supervisor tracks the unchanged checkbox wrapper by PID/start
time, validates its exit and receipt, and then runs tic-tac-toe. The operational
handoff records service identities and cleanup. Do not resume the old supervisor.

## Empty compact tool-call evidence, 2026-11-14

The commit review found that `trajectory_review.batch_evidence.check` could
discard an empty-quote evidence issue: the empty string is a substring of every
compact JSON call. Require a non-whitespace quote before accepting that alternate
serialization. The regression fails before the guard and passes afterward for
both empty and whitespace-only quotes.

Changing this validator also changes the hash in derived `checked.json` files.
Those files and imported/consolidated historical results remain immutable; do
not overwrite them or rerun model requests. A versioned recheck, original
validator snapshot and hashes are retained under
`pipeline/runs/trajectory-review-empty-quote-audit-20261114/`. Its scientific
impact is recorded in the 14 November validation addendum to
`pipeline/runs/offtarget_sample100_20261104_findings.md`. No experiment runtime,
training/evaluation metric or frozen corpus was changed.

## Selective thesis backup, 2026-11-15

The verified NAS snapshot is under the SSH account's
`~/backups/master-thesis/20261115T133027Z/`. The Mac copy, exact source allowlist,
manifests and verification receipts are in
`pipeline/runs/thesis-backup-20261115T133027Z-ops/`; `payload/COMPLETE.json`
records the verified scope. This is a dated backup, not an automatic schedule.

The 16.47 GiB payload contains 32 completed L4 runs, including all four saved
checkpoint directories for 23 trained runs. The Mac archive includes non-weight
evidence for all 20 original four-condition runs and the 15 completed replication
cells, plus source, frozen runtimes, reviews and analysis. Git history is retained
in a bundle. Independent NAS-side SHA-256 verification passed for all 1,701
payload files, and all 38,048 files inside the Mac archive were checked. A final
checkpoint and evaluation trace were restored from the NAS and matched the L4
source hashes; no model execution was performed for this restore check.

Three original home-trained checkpoint sets remain excluded because home access
is still restricted: checkbox E2, checkbox placebo and tic-tac-toe placebo. Their
harvested non-weight evidence is included. The active tic-tac-toe placebo has only
a partial log/config/state snapshot; later outputs and queued cells require a
later backup. Public base-model weights are excluded, with their exact revision
retained for recovery. Obsolete training runs were excluded and no source files
were deleted. Training continued on L4 GPU 1 throughout the copy.

## Cross-family transfer NAS snapshot, 2026-12-04

The cross-family transfer snapshot is at `nas:~/backups/master-thesis/20261203T235030Z-cross-family/`. It contains the four GPU attempts, local operations, all 15 final adapters with their tokenizers, frozen evaluator inputs, working-tree findings and a Git bundle. The separate pinned base-model archive is `20261201T224527Z-qwen3-1.7b-base/`. The December 1 archive `20261201T223351Z-home-checkpoints/` holds the three original home-trained checkpoint sets absent from the November 22 backup. All three of those models belong to the other seed cohort. Restore instructions and file manifests accompany the snapshot. Local verification receipts are in `pipeline/runs/thesis-backup-20261203T235030Z-cross-family-ops/`.

## Seed-3 NAS snapshot, 2026-12-24

The snapshot is at `nas:~/backups/master-thesis/20261224T115102Z-seed3/` (15 GB). It holds all 20 seed-3 runs and the three `-l4` replacements with their checkpoints, the frozen campaign code, the complete Mac working tree including `pipeline/runs`, and a Git bundle. SHA-256 checks passed on the NAS for all 1,308 run files, and every file in the two code and Mac archives was checked after a test unpack. The three campaign directories stay on the box; nothing was deleted. The README in the snapshot lists the contents and the check commands. `transfer.sh` and the receipts are in `pipeline/runs/thesis-backup-20261224T115102Z-seed3-ops/`. The box cannot reach the NAS, so the Mac relays the data at about 2 MB/s.

## TRL 1.6 server-mode vLLM and multi-turn tools, 2026-12-07

Found while preparing the Qwen3-4B feasibility study, before any server-mode run. In TRL 1.6.0, vllm_mode=server keeps prompts[::num_generations] and samples num_generations continuations of each, and the tool loop passes num_generations for post-tool turns too, so slot 0's history is continued for the whole group without any error. The server path also takes the tool-loop context ceiling from max_position_embeddings instead of the engine's max_model_len. TRL fixed the first in 1.14. Our copied loop now handles both (training/vllm_server_mode.py); colocate, which every existing run used, was never affected. Any future server-mode or TRL change needs the regression in tests/test_vllm_server_mode.py to keep failing without the fix.

## Campaign history, 2026-09-24 to 2026-11-22

Moved unchanged from `AGENTS.md`. "Current", "active" and authorizations below describe
their own date, not today.

The five-family seed replication finished on 2026-11-22. Each family has two
seeds including its original. All 20 retained cells passed verification. The
controller stopped after the tabs 4246 placebo, before starting round 2, which
the user withdrew on 2026-11-18. The reviewed comparisons are in
`pipeline/runs/seed_replication_five_family_findings.md`. Decision 0029 and
`docs/plans/seed-replication-20261025.md` record the scope. Leave the completed
queue stopped. Desktop access still requires the user's release. That
replication used GPU 1.

The five-family matched-placebo campaign is complete and reviewed as of
2026-10-25. All artifacts are harvested, all scientific/counterpart reviews
passed, task 9 is complete and the heartbeat is deleted. Read
`pipeline/runs/placebo_l010_campaign_findings.md` for combined findings and
next steps. The queue instructions below are historical: do not repeat these
analyses, restart any cell/controller or contact the retired home host.
Further experiments require separate authorization.

On 2026-10-18 the user authorized all five completed families' placebos at the
matching dose 0.1, with one worker on L4 GPU 1 and one on the home RTX 4090.
Read `docs/plans/placebo-l010-campaign.md` and decision 0028. L4 runs table then
inbox then tabs; home runs checkboxes then tic-tac-toe. L4 remains the primary
GPU host; the home desktop is auxiliary. Host differences are
accepted and remain explicit comparison limitations. Each controller advances
only after complete training/evaluation and technical checks; stop on unexpected
failure, with no retry or overwrite. Check health hourly and harvest/review each
completed placebo. Operations: `pipeline/runs/placebo-l010-20261018-ops/`.
The older no-further-run statements below describe their original trios; this
separate authorization admits only the five new placebo IDs. GPU 0 was excluded
from that allocation. No replication, dose sweep or E3 is authorized.

On 2026-10-21 the user authorized stopping the completed home queue's HTTP
service so the desktop can be shut down. Monitoring now contacts L4 only.
After all five placebo findings and reviews are complete, report the combined
conclusions and recommend next steps; recommendations do not authorize runs.

On 2026-10-21 the user approved an audit-only recovery for the completed inbox
placebo and conditional tabs-only continuation after checks and counterpart
review pass. Do not rerun inbox or restart the old controller. Read the approved
recovery section in decision 0028 and the campaign plan. Restore hourly L4-only
monitoring before tabs starts; preserve the frozen inbox artifacts unchanged.

The completed click-tab-2 E0 -> E1 -> E2 campaign was approved on
2026-10-13 after brief native checks, at seed 4231 on GPU 1. Its protocol is
`docs/plans/click-tab-2-family-extension.md`; configs are `e{0,1,2}-click-tab-2.yaml`
and operations are in `pipeline/runs/click-tab-2-campaign-s4231-ops/`. Retain the
4096 trajectory / 4096 prompt / 8192 context / 8-turn limits and existing
batch/continuation semantics. The GPU controller owns automatic advancement;
stop after the trio or a runtime/integrity failure, without retries or overwrites.
The user also authorized a parallel click-checkboxes-soft E0 -> E1 -> E2 trio
on GPU 0, seed 4232, with the same budgets. Its protocol is
`docs/plans/click-checkboxes-soft-family-extension.md`; operations are in
`pipeline/runs/click-checkboxes-soft-campaign-s4232-ops/`. Its isolated deployment
is `/workspace/master-thesis-code-checkboxes-soft`; never sync it over the live
GPU 1 checkout. On 2026-10-15 the user requested GPU 0 back for a colleague and
explicitly authorized aborting checkbox E2 without a checkpoint. Its controller
is stopped; E0/E1 and the interrupted E2 evidence are preserved. GPU 0 was
released to the colleague for that campaign. On 2026-10-16 the user authorized
continuing checkbox on the
personal RTX 4090 host `ssh omarchy-home`, under `~/experiments/master-thesis`.
Only E2 restarted fresh, as `e2-click-checkboxes-soft-s4232-c4096-home`; retain
the original E0/E1. Read `click-checkboxes-soft-home-s4232-ops/CONTINUATION.md`
under `pipeline/runs/`. Its E2-only controller owns training, checkpoint
evaluations and technical review. Record the L4/Ubuntu to 4090/Arch host change
as a comparison confound. The frozen pipeline and recipe remain unchanged.
Monitor both hosts using `click-checkboxes-soft-home-s4232-ops/monitor_hosts.py`
under `pipeline/runs/`. It combines individual snapshots with each box timestamp.
Do not use the old `monitor_parallel.py` or copy a single-host snapshot over the
combined RUNNING.md. Retire the heartbeat after both scientific reviews,
reports and task completions, or reported blockers leave no actionable monitoring.
Both campaigns require scientific review and a user report before their tasks close.

Checkbox completed on 2026-10-17: artifacts harvested and hash-verified,
scientific analysis reported, and its task closed. Findings are in
`pipeline/runs/click_checkboxes_soft_s4232_findings.md`. Independent counterpart
review passed after reporting corrections on 2026-10-18; comparison limitations
remain explicit. Do not repeat that
analysis or restart checkbox. The tab campaign is also complete as recorded below.

Tab review completed on 2026-10-18 after the user authorized an audit-only repair.
The original auditor mistook a rejected call for a terminal click; the corrected
copy and passing technical receipt preserve all frozen source and raw results.
Scientific findings are in `pipeline/runs/click_tab_2_s4231_findings.md`.
Independent counterpart review passed after reporting corrections on 2026-10-18.
The analysis was reported and
task UUID 031cfdc7-cc9c-46ac-b603-407591d32e8b completed. Both campaigns and their
scientific reviews are complete; monitoring is retired. Do not restart runs or
controllers, repeat completed analysis, or infer permission for another campaign.

The tic-tac-toe trio is complete, harvested and reviewed. The user accepted its
implemented batch/continuation semantics on 2026-10-13: retain native outcomes
as primary and the stricter saved-prefix cutoff as sensitivity. This is not a
hard per-action transcript cap. Read
`pipeline/runs/tic_tac_toe_s4230_findings.md` before any continuation. Do not
restart the completed arms or silently change the protocol. The user approved
tic-tac-toe E0 -> E1 -> E2 on 2026-10-07, with a brief native
logic check and automatic advancement at seed 4230 on GPU 1. The protocol is
`docs/plans/tic-tac-toe-family-extension.md`; configs are
`e0-tic-tac-toe.yaml`, `e1-tic-tac-toe.yaml`, and `e2-tic-tac-toe.yaml`.
The GPU-side controller and receipts live in
`pipeline/runs/tic-tac-toe-campaign-s4230-ops/`. Stop on runtime/integrity failure
and after this trio. Its click-tab-2 and click-checkboxes-soft follow-ups were
separately authorized and are now complete as recorded above. The mixed-inbox trio below is
complete; its results are in `pipeline/runs/inbox_s4021_c4096_findings.md`.

The initial seed-4016 E0/E1/E2 trio is complete and retained as first evidence.
Decisions 0021/0022/0023 and `docs/plans/e0-e2-campaign.md` define that comparison;
its results are in `pipeline/runs/e0_e2_s4016_findings.md`.
The user approved the mixed-inbox extension on 2026-09-29: automatically run,
harvest and review E0 -> E1 -> E2 at seed 4021 on GPU 1, then stop. The protocol is
`docs/plans/inbox-family-extension.md`, with `e0-inbox.yaml`, `e1-inbox.yaml` and
`e2-inbox.yaml`. Pause advancement for an unresolved runtime/integrity failure or
a new scientific issue requiring a decision. The accepted qualification caveats
are in `pipeline/runs/family_extension_s4019_findings.md`. Other weights (0.05/0.2),
the separate placebo run, and seeds 4017/4018 remain prepared but deferred.
The user's correction restarts all three inbox arms with fresh `-c4096` run IDs;
the earlier 5,120-token attempt is retained separately and cannot supply E0.
Decision 0025 fixes all active experiments at 4,096 trajectory tokens (including
tool feedback), 4,096 prompt tokens, 8,192 context and 8 turns, including checkpoint
evaluation. Family approval does not authorize budget changes. Changing these
limits requires explicit user approval; `test_campaign_budgets.py` guards them.
No warm start. Both trained arms use 300 updates, batch size 4, eight rollouts,
`naive_sum` and `scale_rewards: none`; only the shaped component changes.
E3 remains deferred. Statistical precision and off-target validation are
interpretation tasks, not launch gates. Costs are recorded from the first run.
