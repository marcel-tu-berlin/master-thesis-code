"""Build the blinded trace packages that the LLM reviewer reads.

Writes every held-out episode of the given runs as a readable trace, shuffles the
traces and splits them into packages of 20. No package holds two traces of the
same question. A package shows neither condition, seed, score nor token count;
`key.json` maps each trace id to its run and episode and stays with the author.

Run from `pipeline/`. The order of the run folders matters, because it is the
order before the shuffle (see README.md for the calls of the study):

  python -m trajectory_review.build_packages --shuffle-seed 20261224 \
      --out <folder> runs/<run> runs/<run> ...
"""

import argparse
import json
import random
from pathlib import Path

PACKAGE_SIZE = 20

ENDINGS = {
    "env_done": "The environment ended the episode after the last action.",
    "no_tool_call": "The agent answered without a tool call, which ends the episode.",
    "max_turns": "The episode hit the turn limit (8 turns).",
    "hit_generation_cap": (
        "The episode hit the token budget (4,096 tokens incl. tool feedback) "
        "and was cut off."
    ),
}


def _shorten_error(feedback: str) -> str:
    """Cut the log of a rejected action to its first line; keep the page."""
    if not feedback.startswith("Action error"):
        return feedback
    head = feedback.split("\n")[0][:300]
    _, found, page = feedback.partition("Page now:")
    if not found:
        return head
    return f"{head}\n[playwright call log omitted]\nPage now:{page}"


def render(episode: dict, trace_id: str) -> str:
    """One episode as text: first page, then reasoning, calls and results."""
    first_page = episode["initial_observation"]
    out = [f"### TRACE {trace_id}", "INITIAL OBSERVATION (turn -1):", first_page]
    last_page = first_page.split("Page:", 1)[-1].strip()
    for i, turn in enumerate(episode["turns"]):
        out.append(f"--- turn {i} ---")
        if turn["reasoning"]:
            out.append("[reasoning]\n" + turn["reasoning"])
        if turn["content"]:
            out.append("[content]\n" + turn["content"])
        calls, results = turn["tool_calls"], turn["tool_results"]
        for j, call in enumerate(calls):
            out.append(f"[call {i}.{j}] {call['name']}({call['arguments']})")
        for j, result in enumerate(results):
            text = _shorten_error(result["content"])
            before, found, page = text.partition("Page now:")
            if found:
                page = page.strip()
                if page == last_page:
                    text = before + "Page now: [identical to the previous page shown]"
                last_page = page
            out.append(f"[result {i}.{j}] {text}")
        if len(results) < len(calls):
            missing = len(calls) - len(results)
            out.append(
                f"[note] {missing} call(s) of this turn have no recorded result."
            )
    out.append("ENDING: " + ENDINGS[episode["stop_reason"]])
    return "\n".join(out)


def pack(episodes: list[dict], shuffle_seed: int) -> list[list[dict]]:
    """Shuffle, then fill packages in order, skipping a repeated question."""
    pending = episodes[:]
    random.Random(shuffle_seed).shuffle(pending)
    packages = []
    while pending:
        package: list[dict] = []
        questions: set[int] = set()
        rest = []
        for episode in pending:
            if len(package) < PACKAGE_SIZE and episode["seed"] not in questions:
                package.append(episode)
                questions.add(episode["seed"])
            else:
                rest.append(episode)
        packages.append(package)
        pending = rest
    return packages


def load_run(run_dir: Path) -> list[dict]:
    """The held-out episodes of one run, each with the name of its folder."""
    (path,) = run_dir.glob("episodes_*.jsonl")
    with path.open() as f:
        return [{**json.loads(line), "folder": run_dir.name} for line in f]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blinded trace packages.")
    ap.add_argument("runs", nargs="+", type=Path, help="run folders, in order")
    ap.add_argument("--shuffle-seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new output folder")
    args = ap.parse_args()

    episodes = [episode for run in args.runs for episode in load_run(run)]
    args.out.mkdir(parents=True)
    key = {}
    packages = pack(episodes, args.shuffle_seed)
    for i, package in enumerate(packages):
        traces = []
        for j, episode in enumerate(package):
            trace_id = f"P{i:04d}-{j:02d}"
            key[trace_id] = {
                "folder": episode["folder"],
                "question": episode["seed"],
                "index": episode["index"],
            }
            traces.append(render(episode, trace_id))
        (args.out / f"pkg{i:04d}.txt").write_text("\n\n".join(traces))
    (args.out / "key.json").write_text(json.dumps(key, indent=0))
    print(f"{len(episodes)} traces in {len(packages)} packages")


if __name__ == "__main__":
    main()
