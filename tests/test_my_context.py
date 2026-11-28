from copy import deepcopy

from pa4.context import (
    truncate_output,
    compact_history,
    COMPACT_PREFIX
)


# ==========================================
# TRUNCATE OUTPUT
# ==========================================

def test_truncate_short_text():
    assert truncate_output("hello", 10) == "hello"


def test_truncate_exact_limit():
    assert truncate_output("hello", 5) == "hello"


def test_truncate_long_text():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    assert truncate_output(text, 10) == (
        "ABCDE\n"
        "[... 16 characters omitted ...]\n"
        "VWXYZ"
    )


def test_truncate_odd_limit():
    assert truncate_output("abcdefghij", 5) == (
        "ab\n"
        "[... 6 characters omitted ...]\n"
        "ij"
    )


def test_truncate_empty_text():
    assert truncate_output("", 10) == ""


def test_truncate_zero_limit():
    assert truncate_output("hello", 0) == (
        "\n[... 5 characters omitted ...]\n"
    )


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def assistant_call(name, call_id):
    """Construct an assistant tool-call message."""

    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": "{}"
                }
            }
        ]
    }


def tool_result(call_id, content):
    """Construct the corresponding tool result."""

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": content
    }


def example_history():
    """Construct an eight-message conversation."""

    return [
        {
            "role": "system",
            "content": "You are a coding agent."
        },
        {
            "role": "user",
            "content": "Fix the bug."
        },
        assistant_call("view_file", "call_1"),
        tool_result("call_1", "File contents"),
        assistant_call("edit_file", "call_2"),
        tool_result("call_2", "OK: edited file"),
        assistant_call("run_tests", "call_3"),
        tool_result(
            "call_3",
            "passed: 5, failed: 0, errors: 0"
        )
    ]


# ==========================================
# COMPACT HISTORY
# ==========================================

def test_history_already_fits():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=10000
    )

    assert result == messages

    # The returned list must be a different list.
    assert result is not messages


def test_history_preserves_system_and_task():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=5,
        count_fn=len
    )

    assert result[0] == messages[0]
    assert result[1] == messages[1]


def test_history_respects_budget():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=5,
        count_fn=len
    )

    assert len(result) <= 5


def test_history_keeps_earliest_valid_tail():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=7,
        count_fn=len
    )

    # Keep the latest two complete tool interactions.
    assert result[3:] == messages[4:]


def test_history_does_not_orphan_tool_result():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=4,
        count_fn=len
    )

    # An assistant request must precede its tool result.
    assert result[3]["role"] == "assistant"

    assert result[4]["role"] == "tool"

    assert (
        result[3]["tool_calls"][0]["id"]
        == result[4]["tool_call_id"]
    )


def test_history_compaction_note():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=5,
        count_fn=len
    )

    note = result[2]

    assert note["role"] == "user"

    assert note["content"].startswith(COMPACT_PREFIX)

    assert "4 messages removed" in note["content"]

    assert "view_file x1" in note["content"]

    assert "edit_file x1" in note["content"]


def test_history_preserves_latest_test_result():
    messages = example_history()

    messages.append({
        "role": "assistant",
        "content": "The bug has been fixed."
    })

    result = compact_history(
        messages,
        max_tokens=4,
        count_fn=len
    )

    note = result[2]["content"]

    assert "run_tests x1" in note

    assert (
        "last test result: "
        "passed: 5, failed: 0, errors: 0"
    ) in note


def test_history_does_not_mutate_input():
    messages = example_history()

    original = deepcopy(messages)

    compact_history(
        messages,
        max_tokens=5,
        count_fn=len
    )

    assert messages == original


def test_history_extremely_small_budget():
    messages = example_history()

    result = compact_history(
        messages,
        max_tokens=1,
        count_fn=len
    )

    # Original system and user task must remain.
    assert result[:2] == messages[:2]

    # The final complete tool interaction must remain.
    assert result[-2:] == messages[-2:]


def test_history_multiple_system_prompts():
    messages = example_history()

    messages.insert(
        1,
        {
            "role": "system",
            "content": "Always verify your work."
        }
    )

    result = compact_history(
        messages,
        max_tokens=6,
        count_fn=len
    )

    # Both system messages and the original task remain.
    assert result[:3] == messages[:3]