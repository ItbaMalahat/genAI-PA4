"""Context engineering (A3). YOURS, except count_tokens.

An agent's context grows with every tool result. Two defences:
- truncate_output: keep any single tool result from flooding the context;
- compact_history: when the whole conversation gets too long, replace the middle with a short note.

The hidden tests check the exact rules in the docstrings.
"""
from __future__ import annotations

COMPACT_PREFIX = "[Earlier conversation compacted:"


def count_tokens(messages: list[dict]) -> int:
    """PROVIDED. Rough token count: 4 per message, plus 1 per 4 characters of content and of tool-call names
    and arguments. Deterministic and tokenizer-free; good enough for budgeting."""
    total = 0
    for m in messages:
        total += 4
        if isinstance(m.get("content"), str):
            total += len(m["content"]) // 4
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            total += len(fn.get("name", "")) // 4 + len(fn.get("arguments") or "") // 4
    return total


def truncate_output(text: str, max_chars: int = 4000) -> str:
    """Shorten a tool result for the model.

    If len(text) <= max_chars, return it unchanged. Otherwise keep the first max_chars // 2 and the last
    max_chars // 2 characters, joined by the marker f"\\n[... {k} characters omitted ...]\\n", where k is the
    number of characters dropped. (Head and tail both matter: errors are often at the end.)
    """
        # Return unchanged text if it is within the limit.
    if len(text) <= max_chars:
        return text

    # Calculate how many characters to keep on each side.
    half = max_chars // 2

    # Keep the beginning and end of the text.
    head = text[:half]
    tail = text[-half:] if half > 0 else ""

    # Calculate how many characters were removed.
    k = len(text) - len(head) - len(tail)

    return f"{head}\n[... {k} characters omitted ...]\n{tail}"


def compact_history(messages: list[dict], max_tokens: int, count_fn=count_tokens) -> list[dict]:
    """Shrink a conversation to fit max_tokens (as measured by count_fn). Never mutates the input.

    - If count_fn(messages) <= max_tokens, return a new list with the same messages.
    - Otherwise the result is: head + [note] + tail.
      * head: the leading system message(s) plus the first user message (the task). Always kept.
      * tail: the shortest-to-drop suffix of the remaining messages, i.e. start the tail as EARLY as possible
        such that the whole result fits in max_tokens, under one constraint: the tail must not start with a
        'tool' message (a tool result without the assistant message that asked for it is rejected by the
        API). If no start fits, use the latest allowed start, so the last message is always kept.
      * note: one {"role": "user"} message replacing everything dropped. Its content starts with
        COMPACT_PREFIX, says how many messages were removed (f"{k} messages removed"), and lists the tools
        called in them with counts (f"tools used: view_file x3, run_tests x1"). If a run_tests result was
        dropped, it also includes the first line of the latest one (f"last test result: {line}").
    """
        # If the conversation already fits, return a new list
    # containing the same messages.
    if count_fn(messages) <= max_tokens:
        return list(messages)

    # ==========================================
    # 1. PRESERVE THE SYSTEM PROMPTS AND TASK
    # ==========================================

    head_end = 0

    # Preserve all leading system messages.
    while (
        head_end < len(messages)
        and messages[head_end]["role"] == "system"
    ):
        head_end += 1

    # Preserve the original user task.
    if (
        head_end < len(messages)
        and messages[head_end]["role"] == "user"
    ):
        head_end += 1

    head = messages[:head_end]

    # ==========================================
    # 2. CREATE A SUMMARY OF REMOVED MESSAGES
    # ==========================================

    def make_note(dropped):
        tool_counts = {}
        tool_names = {}
        last_test_result = None

        for message in dropped:

            # Count tools requested by assistant messages.
            if message["role"] == "assistant":

                for call in message.get("tool_calls") or []:

                    name = call["function"]["name"]

                    # Count how often each tool was requested.
                    tool_counts[name] = (
                        tool_counts.get(name, 0) + 1
                    )

                    # Remember which tool belongs to each ID.
                    tool_names[call["id"]] = name

            # Identify results belonging to run_tests.
            elif message["role"] == "tool":

                call_id = message.get("tool_call_id")

                if tool_names.get(call_id) == "run_tests":

                    content = message.get("content") or ""
                    lines = content.splitlines()

                    last_test_result = (
                        lines[0] if lines else ""
                    )

        # Format the tool usage counts.
        tools_used = ", ".join(
            f"{name} x{count}"
            for name, count in tool_counts.items()
        )

        if not tools_used:
            tools_used = "none"

        # Construct the compaction note.
        content = (
            f"{COMPACT_PREFIX} "
            f"{len(dropped)} messages removed; "
            f"tools used: {tools_used}"
        )

        # Include the latest removed test result.
        if last_test_result is not None:
            content += (
                f"; last test result: {last_test_result}"
            )

        content += "]"

        return {
            "role": "user",
            "content": content
        }

    # ==========================================
    # 3. FIND THE EARLIEST VALID TAIL
    # ==========================================

    fallback = head + [make_note([])]

    # Try removing progressively more old messages.
    for start in range(head_end, len(messages)):

        # Never begin the retained history with a tool result.
        if messages[start]["role"] == "tool":
            continue

        # Messages that will be removed.
        dropped = messages[head_end:start]

        # Recent messages that will be preserved.
        tail = messages[start:]

        # Summarize the removed messages.
        note = make_note(dropped)

        # Construct the candidate conversation.
        candidate = head + [note] + tail

        # Remember the latest valid candidate.
        fallback = candidate

        # Return immediately when a candidate fits.
        # This preserves as much history as possible.
        if count_fn(candidate) <= max_tokens:
            return candidate

    # ==========================================
    # 4. HANDLE AN EXTREMELY SMALL TOKEN LIMIT
    # ==========================================

    # If no candidate fits, keep the latest valid suffix,
    # even if the conversation exceeds the token budget.
    return fallback
