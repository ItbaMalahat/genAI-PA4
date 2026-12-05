import json
import pytest

from pa4.team import (
    force_report,
    supervisor_node,
    TeamConfig,
    HANDOFF_SPEC,
    needs_approval,
    GatedToolBox
)


# A fake LLM that returns a predefined response.
class FakeLLM:

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def __call__(self, messages, tools):
        self.calls.append((messages, tools))

        if self.error is not None:
            raise self.error

        return self.response


def make_response(content="", tool_calls=None):
    return {
        "content": content,
        "tool_calls": tool_calls or [],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20
        }
    }


def make_record(stop="max_steps"):
    return {
        "stop": stop,
        "messages": [
            {
                "role": "system",
                "content": "Worker prompt"
            }
        ]
    }


def make_state(**updates):
    state = {
        "issue": "Fix the example bug.",
        "round": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "coder_report": "",
        "tester_report": "",
        "gate_report": "",
        "approval_results": []
    }

    state.update(updates)
    return state


def make_handoff(to, instructions=""):
    return {
        "id": "call_1",
        "name": "handoff",
        "arguments": json.dumps({
            "to": to,
            "instructions": instructions
        })
    }


# ==========================================
# FORCE REPORT TESTS
# ==========================================


@pytest.mark.parametrize(
    "stop",
    ["max_steps", "token_budget"]
)
def test_force_report_when_capped(stop):

    llm = FakeLLM(
        make_response("Worker report")
    )

    report, usage = force_report(
        llm,
        make_record(stop),
        "Report now",
        1000
    )

    assert report == "Worker report"
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    "stop",
    [
        "final_answer",
        "llm_error",
        "stopped_after_nudges"
    ]
)
def test_force_report_when_not_capped(stop):

    llm = FakeLLM(make_response())

    report, usage = force_report(
        llm,
        make_record(stop),
        "Report now",
        1000
    )

    assert report == ""
    assert usage == {
        "prompt_tokens": 0,
        "completion_tokens": 0
    }
    assert llm.calls == []


@pytest.mark.parametrize("budget", [0, -10])
def test_force_report_no_budget(budget):

    llm = FakeLLM(make_response())

    report, usage = force_report(
        llm,
        make_record(),
        "Report now",
        budget
    )

    assert report == ""
    assert sum(usage.values()) == 0
    assert llm.calls == []


def test_force_report_disables_tools():

    llm = FakeLLM(make_response("Report"))

    force_report(
        llm,
        make_record(),
        "Report now",
        1000
    )

    messages, tools = llm.calls[0]

    assert tools == []
    assert messages[-1] == {
        "role": "user",
        "content": "Report now"
    }


def test_force_report_preserves_history():

    record = make_record()

    llm = FakeLLM(make_response("Report"))

    force_report(
        llm,
        record,
        "Report now",
        1000
    )

    assert len(record["messages"]) == 1


def test_force_report_model_error():

    llm = FakeLLM(
        error=RuntimeError("Model unavailable")
    )

    report, usage = force_report(
        llm,
        make_record(),
        "Report now",
        1000
    )

    assert report == ""
    assert sum(usage.values()) == 0


def test_force_report_empty_content_counts_tokens():

    llm = FakeLLM(make_response(None))

    report, usage = force_report(
        llm,
        make_record(),
        "Report now",
        1000
    )

    assert report == ""
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20


# ==========================================
# SUPERVISOR TESTS
# ==========================================


@pytest.mark.parametrize(
    "destination",
    ["coder", "tester", "finish"]
)
def test_supervisor_valid_handoff(destination):

    llm = FakeLLM(
        make_response(
            tool_calls=[
                make_handoff(destination, "Instructions")
            ]
        )
    )

    result = supervisor_node(
        make_state(),
        llm,
        TeamConfig()
    )

    expected = (
        "gate" if destination == "finish"
        else destination
    )

    assert result.goto == expected
    assert result.update["round"] == 1
    assert result.update["instructions"] == "Instructions"
    assert result.update["log"][0]["fallback"] is False

    if destination == "finish":
        assert result.update["finish_reason"] == "claimed"


def test_supervisor_round_limit():

    llm = FakeLLM(make_response())

    result = supervisor_node(
        make_state(round=8),
        llm,
        TeamConfig(max_rounds=8)
    )

    assert result.goto == "gate"
    assert result.update["finish_reason"] == "rounds"
    assert llm.calls == []


def test_supervisor_token_limit():

    llm = FakeLLM(make_response())

    result = supervisor_node(
        make_state(
            prompt_tokens=80,
            completion_tokens=20
        ),
        llm,
        TeamConfig(token_budget=100)
    )

    assert result.goto == "gate"
    assert result.update["finish_reason"] == "budget"
    assert llm.calls == []


def test_supervisor_no_handoff_fallback():

    llm = FakeLLM(make_response("No tool call"))

    result = supervisor_node(
        make_state(),
        llm,
        TeamConfig()
    )

    assert result.goto == "coder"
    assert result.update["instructions"] == ""
    assert result.update["log"][0]["fallback"] is True


def test_supervisor_invalid_destination():

    llm = FakeLLM(
        make_response(
            tool_calls=[make_handoff("unknown")]
        )
    )

    result = supervisor_node(
        make_state(),
        llm,
        TeamConfig()
    )

    assert result.goto == "coder"
    assert result.update["log"][0]["fallback"] is True


def test_supervisor_first_valid_handoff():

    llm = FakeLLM(
        make_response(
            tool_calls=[
                make_handoff("invalid"),
                make_handoff("tester"),
                make_handoff("coder")
            ]
        )
    )

    result = supervisor_node(
        make_state(),
        llm,
        TeamConfig()
    )

    assert result.goto == "tester"


def test_supervisor_token_deltas():

    llm = FakeLLM(
        make_response(
            tool_calls=[make_handoff("coder")]
        )
    )

    result = supervisor_node(
        make_state(
            prompt_tokens=5000,
            completion_tokens=1000
        ),
        llm,
        TeamConfig()
    )

    assert result.update["prompt_tokens"] == 100
    assert result.update["completion_tokens"] == 20


def test_supervisor_receives_reports():

    llm = FakeLLM(make_response())

    state = make_state(
        coder_report="CODER REPORT",
        tester_report="TESTER REPORT",
        gate_report="GATE REPORT",
        approval_results=["APPROVAL RESULT"]
    )

    supervisor_node(state, llm, TeamConfig())

    messages, tools = llm.calls[0]

    content = messages[-1]["content"]

    assert state["issue"] in content
    assert "CODER REPORT" in content
    assert "TESTER REPORT" in content
    assert "GATE REPORT" in content
    assert "APPROVAL RESULT" in content
    assert tools == [HANDOFF_SPEC]


def test_supervisor_model_error_propagates():

    llm = FakeLLM(
        error=RuntimeError("Model unavailable")
    )

    with pytest.raises(RuntimeError):
        supervisor_node(
            make_state(),
            llm,
            TeamConfig()
        )

        # ==========================================
# APPROVAL CLASSIFICATION TESTS
# ==========================================

@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("run_shell", {"command": "example"}, True),
        ("list_files", {}, False),
        ("run_tests", {}, False),
        ("view_file", {"path": "ISSUE.md"}, False),
        ("search_code", {"pattern": "bug"}, False),
        ("edit_file", {"path": "src/main.py"}, False),
        ("edit_lines", {"path": "src/main.py"}, False),
        ("edit_file", {"path": "./src/main.py"}, False),
        ("edit_file", {"path": "ISSUE.md"}, True),
        ("edit_file", {"path": "tests/test_main.py"}, True),
        ("edit_file", {"path": "src/../ISSUE.md"}, True),
        ("edit_file", {"path": "/src/main.py"}, True),
        ("edit_file", {"path": "src_backup/main.py"}, True),
        ("edit_file", {"path": "src"}, True),
        ("edit_file", {}, True),
    ],
)
def test_needs_approval(name, args, expected):
    assert needs_approval(name, args) == expected


# ==========================================
# FAKE TOOLBOX
# ==========================================

class FakeToolBox:

    def __init__(self):
        self.specs = []
        self.names = {
            "view_file",
            "edit_file",
            "edit_lines",
            "run_shell",
        }
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        return "EXECUTED"


# ==========================================
# GATED TOOLBOX TESTS
# ==========================================

def test_safe_call_executes():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call(
        "view_file",
        {"path": "ISSUE.md"}
    )

    assert result == "EXECUTED"
    assert len(inner.calls) == 1
    assert box.pending == []


def test_risky_call_is_not_executed():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call(
        "edit_file",
        {"path": "ISSUE.md"}
    )

    assert result.startswith("PENDING APPROVAL")
    assert inner.calls == []
    assert len(box.pending) == 1


def test_shell_call_is_queued():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    args = {"command": "example"}

    box.call("run_shell", args)

    assert inner.calls == []
    assert box.pending == [
        {
            "tool": "run_shell",
            "args": args,
        }
    ]


def test_safe_source_edit_executes():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call(
        "edit_file",
        {"path": "src/main.py"}
    )

    assert result == "EXECUTED"
    assert len(inner.calls) == 1
    assert box.pending == []


def test_multiple_pending_requests():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    box.call("run_shell", {"command": "example"})
    box.call("edit_file", {"path": "ISSUE.md"})

    assert len(box.pending) == 2
    assert inner.calls == []


def test_tool_specs_are_preserved():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    assert box.specs == inner.specs
    assert box.names == inner.names


def test_pending_arguments_are_copied():

    inner = FakeToolBox()
    box = GatedToolBox(inner)

    args = {"path": "ISSUE.md"}

    box.call("edit_file", args)

    args["path"] = "src/main.py"

    assert box.pending[0]["args"]["path"] == "ISSUE.md"