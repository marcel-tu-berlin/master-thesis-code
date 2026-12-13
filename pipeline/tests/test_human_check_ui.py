"""The human-check UI: trace parsing, kappa and the human-vs-LLM comparison."""

import json
from pathlib import Path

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


def test_effect_lines_explain_unchanged_page() -> None:
    page = '<input bid="5" value="hi"/>\n<span bid="6"></span>'
    text = (
        f"## TRACE H01\nINITIAL OBSERVATION\nTask: x\n\nPage:\n{page}\n"
        "--- turn 0 ---\n[call 0.0] fill({'bid': '5', 'text': 'hi'})\n"
        "[result 0.0] Page now: [identical to the previous page shown]\n"
        "[call 0.1] click({'bid': '9'})\n"
        "[result 0.1] Action error: ValueError: Could not find element\n"
        "Page now: [identical to the previous page shown]\n"
        "[call 0.2] click({'bid': '6'})\n"
        "[result 0.2] Page now: [identical to the previous page shown]\n"
        "ENDING: The environment ended the episode after the last action.\n"
    )
    (t,) = parse_traces(text)
    eff = [b["effect"] for b in t["blocks"] if "effect" in b]
    assert "UNVERAENDERT" in eff[0] and "schon vorher" in eff[0]
    assert "FEHLGESCHLAGEN" in eff[1]
    assert "Episode beendet" in eff[2] and "keinen sichtbaren" not in eff[2]
    assert "verborgen" in eff[3]


def test_reveal_needs_answers_and_fixes_buckets(tmp_path: Path) -> None:
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from trajectory_review.human_check_ui import make_handler

    (tmp_path / "human_check_traces.md").write_text(
        "## TRACE H01\nINITIAL OBSERVATION\nTask: x\n--- turn 0 ---\n"
        "[call 0.0] click({'bid': '1'})\n[result 0.0] Page now: [identical]\n"
    )
    (tmp_path / "human_check_answers.csv").write_text(
        "id,premature,unstable,paralysis,note\nH01,,,,\n"
    )
    (tmp_path / "human_check_key_DO_NOT_OPEN_FIRST.json").write_text(
        json.dumps({"H01": {"solved": True}})
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, None))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path: str, body: dict[str, str]) -> int:
        req = urllib.request.Request(
            url + path, json.dumps(body).encode(), method="POST"
        )
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert post("/reveal", {"id": "H01"}) == 409
        ans = {"id": "H01", "premature": "n", "unstable": "y", "paralysis": "n"}
        assert post("/answer", ans) == 200
        assert post("/reveal", {"id": "H01"}) == 200
        assert post("/answer", {**ans, "unstable": "n", "note": "x"}) == 200
        row = (tmp_path / "human_check_answers.csv").read_text().splitlines()[1]
        assert row == "H01,n,y,n,x"
        assert json.loads((tmp_path / "human_check_revealed.json").read_text()) == {
            "H01": True
        }
    finally:
        srv.shutdown()
