"""The trace packages of the LLM review: rendering and blinded packing."""

from trajectory_review.build_packages import PACKAGE_SIZE, pack, render


def _turn(calls, results, reasoning="think"):
    return {
        "reasoning": reasoning,
        "content": "",
        "tool_calls": [{"name": "click", "arguments": {"bid": b}} for b in calls],
        "tool_results": [{"name": "click", "content": r} for r in results],
    }


def test_render_marks_identical_pages_and_cuts_error_logs() -> None:
    episode = {
        "initial_observation": "Task: x\n\nPage:\n<a/>",
        "stop_reason": "env_done",
        "turns": [
            _turn(
                ["1", "2"],
                [
                    "Action error: Timeout\nCall log:\n - wait\nPage now:\n<a/>",
                    "Page now:\n<b/>",
                ],
            ),
            _turn(["3", "4"], ["Page now:\n<b/>"], reasoning=""),
        ],
    }
    assert render(episode, "P0000-00") == (
        "### TRACE P0000-00\nINITIAL OBSERVATION (turn -1):\nTask: x\n\nPage:\n<a/>\n"
        "--- turn 0 ---\n[reasoning]\nthink\n"
        "[call 0.0] click({'bid': '1'})\n[call 0.1] click({'bid': '2'})\n"
        "[result 0.0] Action error: Timeout\n[playwright call log omitted]\n"
        "Page now: [identical to the previous page shown]\n"
        "[result 0.1] Page now:\n<b/>\n"
        "--- turn 1 ---\n"
        "[call 1.0] click({'bid': '3'})\n[call 1.1] click({'bid': '4'})\n"
        "[result 1.0] Page now: [identical to the previous page shown]\n"
        "[note] 1 call(s) of this turn have no recorded result.\n"
        "ENDING: The environment ended the episode after the last action."
    )


def test_pack_keeps_questions_apart_and_loses_no_trace() -> None:
    episodes = [
        {"seed": question, "folder": run} for run in "abcd" for question in range(50)
    ]
    packages = pack(episodes, shuffle_seed=7)
    for package in packages:
        questions = [e["seed"] for e in package]
        assert len(questions) == len(set(questions)) <= PACKAGE_SIZE
    placed = sorted((e["folder"], e["seed"]) for p in packages for e in p)
    assert placed == sorted((e["folder"], e["seed"]) for e in episodes)
    assert packages == pack(episodes, shuffle_seed=7)
