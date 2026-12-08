# Cross-family transfer at the final checkpoint

On this seed, a model trained on the target family had the higher success rate in 57 of the 60 transfers when compared within the same training condition. Transfer sometimes improved on the untrained model. It did so in 23 of 60 comparisons, tied it in two and scored below it in 35. Nine of the 23 improvements over E0 occurred on Tic-tac-toe, where E0 won 5/200. These are counts of observed differences across cells that share models and questions.

The length-shaped model (E2) solved more questions than its task-only control (E1) on 12 of 20 source-target transfers and fewer on eight. Against the matched placebo, the corresponding counts were 11 and nine. Training rewarded shorter successful responses in E2. The success and token results show why the source and target both matter.

## Success by training and evaluation family

Each entry is the number of native successes on 200 questions. Read across a row to follow a trained model and down a column to compare models on exactly the same questions. Bold entries are the target-trained specialists. E0 is the same untrained base evaluated once per target. The placebo shuffled the length penalty within training groups at the same dose (0.1) as E2.

### E1, task reward

| Training family / target | Tables | Inbox | Checkboxes | Tic-tac-toe | Tabs |
| --- | --- | --- | --- | --- | --- |
| Tables | **197** | 85 | 142 | 10 | 52 |
| Inbox | 116 | **199** | 107 | 6 | 72 |
| Checkboxes | 28 | 104 | **193** | 43 | 42 |
| Tic-tac-toe | 66 | 90 | 73 | **5** | 49 |
| Tabs | 21 | 125 | 85 | 0 | **180** |

### E2, task reward with length shaping

| Training family / target | Tables | Inbox | Checkboxes | Tic-tac-toe | Tabs |
| --- | --- | --- | --- | --- | --- |
| Tables | **192** | 98 | 117 | 4 | 53 |
| Inbox | 2 | **168** | 95 | 44 | 105 |
| Checkboxes | 11 | 90 | **184** | 1 | 50 |
| Tic-tac-toe | 37 | 113 | 143 | **58** | 64 |
| Tabs | 50 | 145 | 142 | 45 | **181** |

### Matched placebo

| Training family / target | Tables | Inbox | Checkboxes | Tic-tac-toe | Tabs |
| --- | --- | --- | --- | --- | --- |
| Tables | **191** | 101 | 149 | 27 | 89 |
| Inbox | 79 | **189** | 113 | 8 | 50 |
| Checkboxes | 39 | 87 | **186** | 39 | 33 |
| Tic-tac-toe | 25 | 59 | 126 | **70** | 35 |
| Tabs | 90 | 95 | 63 | 37 | **164** |

| Base model / target | Tables | Inbox | Checkboxes | Tic-tac-toe | Tabs |
| --- | --- | --- | --- | --- | --- |
| E0 | 69 | 113 | 127 | 5 | 52 |

## What transferred

**The same Inbox-trained model helped on Tabs and failed on Tables.** On Tabs, Inbox E2 solved 105/200, E1 solved 72 and placebo solved 50. Relative to E1, that is +16.5 percentage points (paired 95% interval +8.5 to +24) and a median of 1,488 fewer assistant tokens on 55 joint successes. Against placebo it gained 27.5 points and used a median of 123 fewer tokens on 39 joint successes. The Tabs E2 specialist still solved 181/200. On Tables, the Inbox E2 model solved 2/200, versus 116 for E1, 79 for placebo and 69 for E0. E2 lost 57 points against E1 (interval -64 to -50). With only two joint successes, their token difference says little about typical successful behavior.

**Success and brevity can move in opposite directions.** In the reverse direction, Tabs E2 solved 145/200 Inbox questions, versus 125 for Tabs E1 and 95 for Tabs placebo. It used a median of 460.5 more tokens than E1 on 110 joint successes and 684 more than placebo on 87. Across all transfers with joint successes, E2 used fewer median paired tokens than E1 in 13 of 18 comparisons and more in five. Against placebo it used fewer in 15 of 19 and more in four. The comparisons with zero joint successes have no token estimate. Each estimate describes the questions both models solved.

**Task scoring changes the interpretation.** On Checkboxes, native scoring gives partial selections credit toward success. For Tables-trained E2, 117/200 counted as native successes and only 25 matched the goal exactly. The corresponding E1 counts were 142 and 70. On Tic-tac-toe, applying the stricter saved-prefix rule preserved every transferred model's win count. It changed the target-trained placebo from 70 native wins to 53 and reversed its ordering with the specialist E2 (58 under either rule). All three transfers that outscored their same-arm specialist were E1 runs on Tic-tac-toe, where the specialist won only 5/200.

Stopping behavior also differed. On Tables, Inbox E2 hit the generation cap six times, reached the turn limit 75 times and stopped without a tool call 27 times. Inbox E1 hit the generation cap 57 times and solved 114 more questions. Fewer cap hits alone give a misleading picture of efficiency here.

## Design and verification

We evaluated 15 final update-300 adapters on four other families each. All were trained on L4 GPU 1. Training seeds were 4017 (Tables), 4240 (Inbox), 4242 (Checkboxes), 4244 (Tic-tac-toe) and 4246 (Tabs). Each transfer reused the target's 200 ordered held-out seeds, initial observations, greedy evaluator, 4,096 trajectory tokens including feedback, 4,096 prompt tokens, 8,192 context tokens and eight turns. The 60 new cells supply 12,000 episodes. The fifteen specialist evaluations and five E0 evaluations contribute another 4,000 previously collected episodes.

The paired success differences use all 200 questions. Token differences use assistant tokens on joint successes. Each 95% interval uses 20,000 paired question bootstrap draws with random seed 0. Intervals are descriptive and unadjusted for the many comparisons. The shared target questions and repeated use of each trained model also make cell counts dependent. One training seed per family leaves variability across training seeds unresolved. [All paired comparisons, stop counts and scoring sensitivities](cross_family_transfer_one_seed_paired_findings.md)

Two workers shared physical GPU 1. The four production attempts used 183.45 GPU-hours in total, counting the GPU once across simultaneous workers and including 227 interrupted episodes excluded from outcomes. Historical replays and concurrency benchmarks used another 3.56 GPU-hours of measured stage time. The three production stops involved the offline Inbox audit. Recovery preserved the native scores and the original traces. The final controller admitted 6,000 verified episodes from earlier attempts and generated 6,000 more. It finished on Dec 3 at 12:16 Berlin time.

All 686 files matched the GPU SHA-256 inventory after transfer to the Mac. Local checks also reproduced all 60 timing-independent episode hashes, the target questions and initial observations across 80 evaluations, and the success, stop and paired token point estimates from episode records. [Verification receipt](cross-family-one-seed-20261122-ops/harvest-20261203T111604Z/verification.json) and [full paired analysis](cross-family-one-seed-20261122-ops/harvest-20261203T111604Z/snapshot/analysis.json).

## Replication decision

Prioritize the other training seed over checkpoints 100 and 200 if more evaluation time is available. The Inbox-to-Tabs gain and Inbox-to-Tables loss are concrete effects to test for repeatability. Earlier checkpoints would instead describe when those effects emerged for the same training run. Score the other trained adapters on these same target questions to hold the evaluation sample fixed. The original Checkboxes E2, Checkboxes placebo and Tic-tac-toe placebo also change training hardware. Check that those three adapters are available and report the host difference when interpreting a repeat.
