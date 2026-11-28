"""The from-scratch agent loop (A1, A4). YOURS.

No frameworks in this file: plain Python over an LLMFn (see llm.py). Section B reuses this agent as a worker.

The loop, in one paragraph: send the conversation and the tool specs to the model; if it asks for tools, run
each one and append the results; if it replies without a tool call, decide whether that really ends the
attempt (A4); repeat until a stop condition. Every number in the returned dict is something you will
aggregate later, so keep the bookkeeping exact.

You may reword the prompt and the nudges below.
"""
from __future__ import annotations
import re
import json
from pathlib import Path

from .context import compact_history, count_tokens, truncate_output
from .llm import LLMFn
from .tasks import is_solved
from .tools import LocalToolBox
from .trace import null_tracer

SYSTEM_PROMPT = (
    "You are a software engineering agent fixing a bug in a small Python repository.\n"
    "Use the tools to read the code, make small targeted edits, and run the tests. You cannot read the tests; "
    "run_tests tells you what fails.\n"
    "Run the tests after every change. When all tests pass, reply with a one-line summary and no tool call."
)

NUDGE_UNVERIFIED = (
    "You have not finished: the tests are not passing yet, or you have changed the code since you last ran "
    "them. Do not just describe a plan. Continue by calling a tool.")
NUDGE_CUT_OFF = "Your last reply was cut off by the length limit before you called a tool. Be brief and call a tool now."

STOP_REASONS = ("final_answer", "max_steps", "token_budget", "stopped_after_nudges", "llm_error")


def parse_tool_calls(message: dict) -> list[dict]:
    """Decode the tool calls of one LLMFn response (A1).

    Returns one dict per entry of message["tool_calls"], in order:
        {"id": str, "name": str, "args": dict | None, "error": str | None}
    - args is the decoded JSON object, and error is None, when `arguments` is a JSON object. An empty or
      whitespace-only `arguments` string means no arguments: args = {}.
    - Otherwise args is None and error is a short message for the model that starts with
      "arguments were not valid JSON" (undecodable) or "arguments must be a JSON object" (valid JSON but
      not an object, e.g. a list).
    - A missing or empty id becomes f"call_{index}" (index in the list), so every tool result can refer back.
    A response with no "tool_calls" key, or None, gives [].
    """
    parsed_calls = []

    # Handle missing or empty tool-call lists.
    raw_calls = message.get("tool_calls") or []

    for index, call in enumerate(raw_calls):

        # Generate an ID if the model did not provide one.
        call_id = call.get("id") or f"call_{index}"

        name = call["name"]
        raw_args = call.get("arguments", "")

        args = None
        error = None

        try:
            # Empty arguments represent an empty dictionary.
            if not raw_args.strip():
                decoded = {}
            else:
                decoded = json.loads(raw_args)

            # Tool arguments must be a JSON object.
            if isinstance(decoded, dict):
                args = decoded
            else:
                error = "arguments must be a JSON object"

        except (json.JSONDecodeError, TypeError, AttributeError):
            error = "arguments were not valid JSON"

        # Store the parsed call, including any error.
        parsed_calls.append({
            "id": call_id,
            "name": name,
            "args": args,
            "error": error
        })

    return parsed_calls


def run_agent(task_dir, llm_fn: LLMFn, tools=None, max_steps: int = 30, max_tokens: int = 300_000,
              verify: bool = True, max_nudges: int = 3, compact_at: int | None = 16_000,
              max_tool_chars: int = 4000, system_prompt: str = SYSTEM_PROMPT, user_extra: str = "",
              tracer=null_tracer) -> dict:
    """Run one attempt on the task in task_dir and return its record (A1, A4).

    Setup: messages = [system_prompt, user "Fix this issue.\\n\\n" + ISSUE.md], with "\\n\\n" + user_extra
    appended to that user message when user_extra is non-empty (Section B uses it to pass a worker its
    instructions). tools defaults to LocalToolBox(task_dir). A tool box has .specs (sent to the model) and
    .names, and .call(name, args) -> str.

    Each step (at most max_steps model calls):
    1. Stop with "token_budget" BEFORE calling the model if prompt_tokens + completion_tokens spent so far
       >= max_tokens.
    2. If compact_at is not None and count_tokens(messages) > compact_at, replace messages with
       compact_history(messages, compact_at). It is on by default: prompt tokens dominate the cost, because the
       whole conversation is re-sent at every step.
    3. Call llm_fn(messages, tools.specs). If it raises, stop with "llm_error". Add its usage to the totals.
    4. Append the assistant message in OpenAI format: {"role": "assistant", "content": content or "",
       "tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}]} (omit "tool_calls"
       when there are none). Keep the raw arguments string, even if invalid.
    5. If there are tool calls, answer EVERY one, in order, with {"role": "tool", "tool_call_id": id,
       "content": text}, where text is:
       - for arguments parse_tool_calls could not decode (args None, either error): "ERROR: " + the parse error
         (counts in malformed_calls and tool_errors)
       - for a name not in tools.names: "ERROR: unknown tool '<name>'. Available tools: a, b, ..."
       - otherwise tools.call(name, args), or "ERROR: <ExceptionType>: <message>" if it raises;
       then truncate_output(text, max_tool_chars). Every text starting with "ERROR" counts in tool_errors.
    6. If there are no tool calls, the model wants to stop:
       - verify=False: stop with "final_answer".
       - verify=True (A4): accept ("final_answer") only if the latest run_tests result in this attempt was
         green (passed > 0, failed 0, errors 0) and no edit tool (edit_file, edit_lines, write_file) has
         returned a result starting with "OK" since then. Track both as the loop runs: compaction can drop the
         messages that held them. Otherwise, if max_nudges nudges were already used, stop with
         "stopped_after_nudges"; else append {"role": "user", "content": NUDGE_CUT_OFF if
         finish_reason == "length" else NUDGE_UNVERIFIED}, count a nudge, and continue.
    After max_steps calls without stopping: "max_steps".

    Returns {"task" (the task directory's name), "solved" (is_solved(task_dir), checked once at the end), "stop"
    (one of STOP_REASONS), "steps" (model calls that returned; a call that raised does not count), "tool_calls"
    (every tool call the model asked for, malformed and unknown ones included), "malformed_calls", "tool_errors",
    "nudges", "prompt_tokens", "completion_tokens", "messages" (the final conversation)}. The record must be
    JSON-serialisable: plain strings, numbers, booleans, lists and dicts only.
    Emit tracer events as described in trace.py (they help you debug and are not graded).
    """
    # ==========================================
    # 1. INITIALIZE THE AGENT
    # ==========================================

    task_dir = Path(task_dir)

    # Use the default toolbox if none was supplied.
    if tools is None:
        tools = LocalToolBox(task_dir)

    # Read the original bug report.
    issue = (task_dir / "ISSUE.md").read_text(
        encoding="utf-8"
    )

    user_content = "Fix this issue.\n\n" + issue

    # Additional instructions are used by Section B.
    if user_extra:
        user_content += "\n\n" + user_extra

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    # ==========================================
    # 2. INITIALIZE COUNTERS
    # ==========================================

    steps = 0
    tool_calls = 0
    malformed_calls = 0
    tool_errors = 0
    nudges = 0

    prompt_tokens = 0
    completion_tokens = 0

    # Verification is initially unsuccessful.
    tests_green = False

    # Default reason if the loop exhausts its steps.
    stop = "max_steps"

    # ==========================================
    # 3. MAIN AGENT LOOP
    # ==========================================

    for _ in range(max_steps):

        # --------------------------------------
        # 3.1 CHECK TOKEN BUDGET
        # --------------------------------------

        if prompt_tokens + completion_tokens >= max_tokens:
            stop = "token_budget"
            break

        # --------------------------------------
        # 3.2 COMPACT CONVERSATION HISTORY
        # --------------------------------------

        if (
            compact_at is not None
            and count_tokens(messages) > compact_at
        ):
            messages = compact_history(
                messages,
                compact_at
            )

        # --------------------------------------
        # 3.3 CALL THE LANGUAGE MODEL
        # --------------------------------------

        try:
            response = llm_fn(messages, tools.specs)

        except Exception:
            stop = "llm_error"
            break

        # Only successful model calls count as steps.
        steps += 1

        # Record actual token usage.
        usage = response["usage"]

        prompt_tokens += usage["prompt_tokens"]
        completion_tokens += usage["completion_tokens"]

        finish_reason = response.get(
            "finish_reason", ""
        )

        tracer({
            "type": "llm_call",
            "step": steps,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "finish_reason": finish_reason
        })

        # --------------------------------------
        # 3.4 PARSE THE MODEL'S TOOL CALLS
        # --------------------------------------

        parsed_calls = parse_tool_calls(response)

        raw_calls = response.get("tool_calls") or []

        # Construct an assistant message using
        # the OpenAI conversation format.
        assistant_message = {
            "role": "assistant",
            "content": response.get("content") or ""
        }

        if parsed_calls:

            assistant_message["tool_calls"] = []

            for raw, parsed in zip(
                raw_calls, parsed_calls
            ):

                assistant_message["tool_calls"].append({
                    "id": parsed["id"],
                    "type": "function",
                    "function": {
                        "name": parsed["name"],

                        # Preserve the original raw arguments,
                        # even when the JSON is malformed.
                        "arguments": raw.get("arguments", "")
                    }
                })

        messages.append(assistant_message)

        # ======================================
        # 4. EXECUTE ALL REQUESTED TOOLS
        # ======================================

        if parsed_calls:

            for call in parsed_calls:

                tool_calls += 1

                name = call["name"]
                args = call["args"]
                call_id = call["id"]

                # ------------------------------
                # 4.1 MALFORMED ARGUMENTS
                # ------------------------------

                if args is None:

                    malformed_calls += 1

                    text = "ERROR: " + call["error"]

                # ------------------------------
                # 4.2 UNKNOWN TOOL
                # ------------------------------

                elif name not in tools.names:

                    available = ", ".join(tools.names)

                    text = (
                        f"ERROR: unknown tool '{name}'. "
                        f"Available tools: {available}"
                    )

                # ------------------------------
                # 4.3 EXECUTE VALID TOOL
                # ------------------------------

                else:

                    try:
                        text = tools.call(name, args)

                    except Exception as e:

                        text = (
                            f"ERROR: {type(e).__name__}: {e}"
                        )

                # ------------------------------
                # 4.4 COUNT TOOL ERRORS
                # ------------------------------

                is_error = text.startswith("ERROR")

                if is_error:
                    tool_errors += 1

                tracer({
                    "type": "tool_call",
                    "step": steps,
                    "name": name,
                    "ok": not is_error
                })

                # ==================================
                # 5. UPDATE VERIFICATION STATE (A4)
                # ==================================

                if name == "run_tests":

                    # A new unsuccessful or unrecognizable
                    # test result invalidates verification.
                    tests_green = False

                    first_line = (
                        text.splitlines()[0]
                        if text.splitlines()
                        else ""
                    )

                    match = re.fullmatch(
                        r"passed:\s*(\d+),\s*"
                        r"failed:\s*(\d+),\s*"
                        r"errors:\s*(\d+)",
                        first_line.strip()
                    )

                    if match is not None:

                        passed, failed, errors = map(
                            int, match.groups()
                        )

                        tests_green = (
                            passed > 0
                            and failed == 0
                            and errors == 0
                        )

                # A successful edit invalidates any
                # previously successful test run.
                elif (
                    name in {
                        "edit_file",
                        "edit_lines",
                        "write_file"
                    }
                    and text.startswith("OK")
                ):
                    tests_green = False

                # ------------------------------
                # 5.1 TRUNCATE TOOL OUTPUT
                # ------------------------------

                text = truncate_output(
                    text,
                    max_tool_chars
                )

                # ------------------------------
                # 5.2 APPEND TOOL RESULT
                # ------------------------------

                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": text
                })

            # After answering every requested tool,
            # proceed to the next model call.
            continue

        # ======================================
        # 6. MODEL WANTS TO FINISH
        # ======================================

        # Verification disabled: accept immediately.
        if not verify:
            stop = "final_answer"
            break

        # Verification enabled: accept only when the
        # latest test result remains valid.
        if tests_green:
            stop = "final_answer"
            break

        # Do not exceed the allowed number of nudges.
        if nudges >= max_nudges:
            stop = "stopped_after_nudges"
            break

        # Choose the appropriate reminder.
        if finish_reason == "length":
            nudge = NUDGE_CUT_OFF
            reason = "cut_off"

        else:
            nudge = NUDGE_UNVERIFIED
            reason = "unverified"

        messages.append({
            "role": "user",
            "content": nudge
        })

        nudges += 1

        tracer({
            "type": "nudge",
            "step": steps,
            "reason": reason
        })

    # ==========================================
    # 7. FINAL INDEPENDENT EVALUATION
    # ==========================================

    # Check the actual repository state once at
    # the end, independently of the model's claims.
    solved = is_solved(task_dir)

    tracer({
        "type": "stop",
        "step": steps,
        "stop": stop
    })

    # ==========================================
    # 8. RETURN THE FINAL RECORD
    # ==========================================

    return {
        "task": task_dir.name,
        "solved": solved,
        "stop": stop,
        "steps": steps,
        "tool_calls": tool_calls,
        "malformed_calls": malformed_calls,
        "tool_errors": tool_errors,
        "nudges": nudges,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": messages
    }
