"""End-to-end wire-format parsing, against the real tokenizer.

Eval scores a completion with `trl.chat_template_utils.parse_response`, the same
function TRL applies during training. Above all, a TRUNCATED tool call must not
count as a tool call: it keeps a cap-hit episode labelled `hit_generation_cap`.

Needs transformers + trl and the tokenizer on disk, so it is skipped where they
are not installed.
"""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("trl")

from transformers import AutoTokenizer
from trl.chat_template_utils import add_response_schema, parse_response

from eval.agentic_eval import _tool_calls

QWEN = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


@pytest.fixture(scope="module")
def qwen():
    tok = AutoTokenizer.from_pretrained(QWEN, revision=REVISION)
    add_response_schema(tok)
    return tok


def _parse(tok, text):
    return parse_response(tok, tok.encode(text, add_special_tokens=False))


def test_qwen_complete_call_is_parsed(qwen):
    msg = _parse(
        qwen,
        "<think>17+25</think>\n<tool_call>\n"
        '{"name": "answer", "arguments": {"answer": "42"}}\n</tool_call>',
    )
    assert _tool_calls(msg) == [("answer", {"answer": "42"})]
    assert msg.get("reasoning_content") == "17+25"


def test_qwen_truncated_call_is_not_a_call(qwen):
    # Cut after the closing brace, before </tool_call>: the episode filled its
    # generation budget. It must NOT read as a finished answer.
    msg = _parse(
        qwen,
        "<think>17+25</think>\n<tool_call>\n"
        '{"name": "answer", "arguments": {"answer": "42"}}',
    )
    assert _tool_calls(msg) == []


def test_qwen_json_quoted_in_think_is_not_a_call(qwen):
    msg = _parse(
        qwen,
        '<think>maybe {"name": "answer", "arguments": '
        '{"answer": "0"}} hmm</think>\nI give up.',
    )
    assert _tool_calls(msg) == []


def test_qwen_prose_only_is_not_a_call(qwen):
    assert _tool_calls(_parse(qwen, "I think the answer is 42.")) == []


# --- the context the multi-turn loop rebuilds must keep the reasoning ---


def test_qwen_template_preserves_reasoning_on_a_prior_turn(qwen):
    # _run_multiturn_episodes appends the parsed message and re-renders. If the
    # template dropped reasoning_content here, turn N+1 would run on a context
    # training never produced and the fix would be cosmetic.
    rendered = qwen.apply_chat_template(
        [
            {"role": "user", "content": "Q1"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "LONG REASONING",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "answer", "arguments": {"answer": "42"}},
                    }
                ],
            },
            {"role": "tool", "content": "Recorded 42"},
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert "LONG REASONING" in rendered
