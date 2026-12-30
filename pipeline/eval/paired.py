"""Paired arm-vs-arm statistics over episode records.

`compare()` pairs two runs seed for seed, never mean against mean: unpaired means
shift when one arm solves questions the other missed, which are usually the long
ones. It reports the win/loss flips with an exact McNemar p and the token
difference on the jointly correct episodes with a sign test and a paired
bootstrap CI.

The statistics are pure functions of plain lists; only `load_episodes` and the
CLI touch disk. Nothing here re-scores an episode: `correct` is read as the eval
wrote it.

  python -m eval.paired --split <split> --base runs/<e1 run> runs/<e2 run>
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binomtest

# Replicates for the paired bootstrap. 20k puts the Monte-Carlo error on a
# percentile bound at ~0.3% of the interval.
N_BOOTSTRAP = 20_000
# Fixed so a re-run reproduces a published CI exactly.
BOOTSTRAP_SEED = 0


@dataclass
class PairedComparison:
    """One arm against one control, on the episodes both actually ran."""

    base_id: str
    arm_id: str
    split: str
    n_paired: int = 0
    base_correct: int = 0
    arm_correct: int = 0
    wins: int = 0  # arm correct, control wrong
    losses: int = 0  # control correct, arm wrong
    mcnemar_p: float | None = None
    n_joint_correct: int = 0
    median_token_diff: float | None = None
    median_ci_low: float | None = None
    median_ci_high: float | None = None
    mean_token_diff: float | None = None
    sign_p: float | None = None
    base_nonterm: float | None = None
    arm_nonterm: float | None = None
    # arm minus control token count, per jointly-correct seed, seed-sorted. The
    # per-episode view reads this.
    token_diffs: list[float] = field(default_factory=list)


def exact_binomial_p(k: int, n: int) -> float:
    """Two-sided exact binomial p for k successes in n trials at p=0.5.

    The engine under both the McNemar test on flips and the sign test on token
    differences: with n discordant pairs, k of them in one direction, the null is
    a fair coin. Exact rather than the chi-square approximation because the
    interesting cells here are tiny (0 wins against 14 losses) and the
    approximation is unreliable there. n=0 (no discordant pairs at all) is not
    evidence of anything, so it returns 1.0 rather than raising.
    """
    if n == 0:
        return 1.0
    return float(binomtest(int(k), int(n), 0.5).pvalue)


def sign_test_p(diffs) -> float:
    """Two-sided sign test on paired differences. Zeros are dropped (ties carry
    no directional information), so an all-ties vector returns 1.0."""
    d = np.asarray(list(diffs), dtype=float)
    nz = d[d != 0]
    return exact_binomial_p(int((nz < 0).sum()), int(nz.size))


def bootstrap_median_ci(
    diffs, n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED, ci: float = 0.95
):
    """(median, lo, hi) for the median of paired differences.

    Resamples the PAIRS, not the two arms independently: the pairing is the whole
    point of the design, and resampling the arms separately would throw it away
    and widen the interval for no reason. Returns (None, None, None) for an empty
    input.
    """
    d = np.asarray(list(diffs), dtype=float)
    if d.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_bootstrap, d.size))
    boot = np.median(d[idx], axis=1)
    alpha = (1 - ci) / 2
    return (
        float(np.median(d)),
        float(np.percentile(boot, 100 * alpha)),
        float(np.percentile(boot, 100 * (1 - alpha))),
    )


def compare(
    base_episodes: dict,
    arm_episodes: dict,
    *,
    base_id: str = "base",
    arm_id: str = "arm",
    split: str = "?",
) -> PairedComparison:
    """Pair two runs' episodes on their seeds and compute the paired statistics.

    Both arguments map seed -> episode record (`load_episodes` produces them).
    Only seeds present in both are used; a seed one arm never ran contributes
    nothing rather than being counted as a failure. Episodes are compared as the
    eval scored them - this never re-thresholds a reward.
    """
    seeds = sorted(set(base_episodes) & set(arm_episodes))
    wins = losses = 0
    diffs = []
    for s in seeds:
        b, a = base_episodes[s], arm_episodes[s]
        if a["correct"] and not b["correct"]:
            wins += 1
        elif b["correct"] and not a["correct"]:
            losses += 1
        if b["correct"] and a["correct"]:
            diffs.append(float(a["n_tokens"] - b["n_tokens"]))
    med, lo, hi = bootstrap_median_ci(diffs)
    return PairedComparison(
        base_id=base_id,
        arm_id=arm_id,
        split=split,
        n_paired=len(seeds),
        base_correct=sum(1 for s in seeds if base_episodes[s]["correct"]),
        arm_correct=sum(1 for s in seeds if arm_episodes[s]["correct"]),
        wins=wins,
        losses=losses,
        # k = wins among the discordant pairs: the McNemar statistic is exactly
        # the fair-coin question about which direction the flips went.
        mcnemar_p=exact_binomial_p(wins, wins + losses),
        n_joint_correct=len(diffs),
        median_token_diff=med,
        median_ci_low=lo,
        median_ci_high=hi,
        mean_token_diff=float(np.mean(diffs)) if diffs else None,
        sign_p=sign_test_p(diffs) if diffs else None,
        base_nonterm=_nonterm_rate(base_episodes, seeds),
        arm_nonterm=_nonterm_rate(arm_episodes, seeds),
        token_diffs=diffs,
    )


def _nonterm_rate(episodes: dict, seeds) -> float | None:
    """Fraction of the paired episodes that never reported env_done. None when
    the records carry no termination field (absent, not zero)."""
    known = [episodes[s] for s in seeds if episodes[s].get("terminated") is not None]
    if not known:
        return None
    return sum(1 for e in known if not e["terminated"]) / len(known)


def load_episodes(run_dir: str, split: str) -> dict:
    """seed -> episode record from runs/<exp>/episodes_<split>.jsonl.

    Raises FileNotFoundError when the split was never evaluated. A duplicated
    seed (a resumed or re-run split appending to the same file) keeps the LAST
    record, which is the one the run's own report was computed from.
    """
    path = os.path.join(run_dir, f"episodes_{split}.jsonl")
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[int(rec["seed"])] = rec
    return out


def _label(run_dir: str) -> str:
    """Run id, or `<run id>/checkpoint-<step>` for an intermediate evaluation."""
    path = os.path.normpath(run_dir)
    parts = path.split(os.sep)
    if len(parts) > 2 and parts[-2] == "checkpoint-evals":
        return f"{parts[-3]}/{parts[-1]}"
    return parts[-1]


def _fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fmt_p(p):
    return "n/a" if p is None else (f"{p:.1e}" if p < 1e-4 else f"{p:.3g}")


def comparison_rows(comparisons) -> str:
    """Markdown table: one row per comparison."""
    head = (
        "| arm | n | acc base | acc arm | wins | losses | McNemar p "
        "| n joint | median dtok | 95% CI | sign p | nonterm base | nonterm arm |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for c in comparisons:
        if not c.n_paired:
            rows.append(f"| {c.arm_id} | 0 |" + " - |" * 11)
            continue
        ci = (
            "n/a"
            if c.median_ci_low is None
            else f"[{c.median_ci_low:.0f}, {c.median_ci_high:.0f}]"
        )
        rows.append(
            f"| {c.arm_id} | {c.n_paired} "
            f"| {c.base_correct / c.n_paired:.3f} | {c.arm_correct / c.n_paired:.3f} "
            f"| {c.wins} | {c.losses} | {_fmt_p(c.mcnemar_p)} | {c.n_joint_correct} "
            f"| {_fmt(c.median_token_diff, 0)} | {ci} | {_fmt_p(c.sign_p)} "
            f"| {_fmt(c.base_nonterm, 3)} | {_fmt(c.arm_nonterm, 3)} |"
        )
    return head + "\n".join(rows) + "\n"


def render_markdown(comparisons, base_dir, split) -> str:
    """The full paired-comparison report for one split."""
    return (
        f"# Paired comparison vs {_label(base_dir)} [{split}]\n\n"
        f"Exact McNemar on the correctness flips; sign test and a {N_BOOTSTRAP}-replicate "
        f"paired bootstrap (RNG seed {BOOTSTRAP_SEED}) on the token difference over the "
        "jointly correct episodes. `dtok` is arm minus control, so negative is shorter.\n\n"
        + comparison_rows(comparisons)
    )


def main():
    ap = argparse.ArgumentParser(description="Paired arm-vs-control statistics.")
    ap.add_argument("arms", nargs="+", help="arm run dirs")
    ap.add_argument("--base", required=True, help="control run dir (e.g. the E1 run)")
    ap.add_argument("--split", required=True, help="split name in the eval config")
    ap.add_argument("-o", "--out", help="write markdown here instead of stdout")
    args = ap.parse_args()

    base_eps = load_episodes(args.base, args.split)
    comparisons = [
        compare(
            base_eps,
            load_episodes(arm, args.split),
            base_id=_label(args.base),
            arm_id=_label(arm),
            split=args.split,
        )
        for arm in args.arms
    ]
    md = render_markdown(comparisons, args.base, args.split)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(md)


if __name__ == "__main__":
    main()
