"""The human-check UI: trace parsing, kappa and the human-vs-LLM comparison."""

from trajectory_review.human_check_ui import cohen_kappa, compare, parse_traces


def test_parse_traces_splits_blocks() -> None:
    text = (
        "## TRACE H01\nINITIAL OBSERVATION\nTask: x\n--- turn 0 ---\n"
        "[reasoning]\nthink\n[call 0.0] click({'bid': '1'})\n"
        "[result 0.0]\nAction error\nENDING: done\n"
    )
    (t,) = parse_traces(text)
    assert t["id"] == "H01"
    kinds = [b["kind"] for b in t["blocks"]]
    assert kinds == ["observation", "turn", "reasoning", "call", "result", "ending"]


def test_cohen_kappa() -> None:
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) is None
    assert cohen_kappa([True, False, True, False], [False, True, False, True]) == -1.0


def test_compare_counts_agreement() -> None:
    labels = {
        "premature_disengagement": True,
        "unstable_actions": False,
        "analysis_paralysis": False,
        "reason": "r",
    }
    key = {"H01": {**labels, "fable": labels}}
    answers = {"H01": {"premature": "y", "unstable": "y", "paralysis": "n"}}
    res = compare(["H01"], answers, key)
    agree = {(s["model"], s["bucket"]): s["agree"] for s in res["summary"]}
    assert agree[("fable", "premature")] == 1
    assert agree[("fable", "unstable")] == 0
    assert res["rows"][0]["fable"]["premature"] == "y"
