import json
import pytest

from pa4.team import (
    needs_approval,
    GatedToolBox,
    force_report,
    supervisor_node,
    TeamConfig,
    HANDOFF_SPEC,
    coder_tools,
    tester_tools as build_tester_tools,
    RecordingToolBox,
    READ_ONLY,
)

from pa4.tools import TOOL_SPECS, TOOL_FUNCTIONS


# ==========================================
# 1. APPROVAL CLASSIFICATION TESTS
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
# 2. GATED TOOLBOX TESTS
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


def test_safe_call_executes():
    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call("view_file", {"path": "ISSUE.md"})

    assert result == "EXECUTED"
    assert len(inner.calls) == 1
    assert box.pending == []


def test_risky_call_is_not_executed():
    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call("edit_file", {"path": "ISSUE.md"})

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
        {"tool": "run_shell", "args": args}
    ]


def test_safe_source_edit_executes():
    inner = FakeToolBox()
    box = GatedToolBox(inner)

    result = box.call(
        "edit_file", {"path": "src/main.py"}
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


# ==========================================
# 3. FAKE LLM AND HELPER FUNCTIONS
# ==========================================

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
            "completion_tokens": 20,
        },
    }


def make_record(stop="max_steps"):
    return {
        "stop": stop,
        "messages": [
            {
                "role": "system",
                "content": "Worker prompt",
            }
        ],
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
        "approval_results": [],
    }

    state.update(updates)
    return state


def make_handoff(to, instructions=""):
    return {
        "id": "call_1",
        "name": "handoff",
        "arguments": json.dumps({
            "to": to,
            "instructions": instructions,
        }),
    }


# ==========================================
# 4. FORCE REPORT TESTS
# ==========================================

@pytest.mark.parametrize(
    "stop", ["max_steps", "token_budget"]
)
def test_force_report_when_capped(stop):
    llm = FakeLLM(make_response("Worker report"))

    report, usage = force_report(
        llm, make_record(stop), "Report now", 1000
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
        "stopped_after_nudges",
    ],
)
def test_force_report_when_not_capped(stop):
    llm = FakeLLM(make_response())

    report, usage = force_report(
        llm, make_record(stop), "Report now", 1000
    )

    assert report == ""
    assert usage == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    assert llm.calls == []


@pytest.mark.parametrize("budget", [0, -10])
def test_force_report_no_budget(budget):
    llm = FakeLLM(make_response())

    report, usage = force_report(
        llm, make_record(), "Report now", budget
    )

    assert report == ""
    assert sum(usage.values()) == 0
    assert llm.calls == []


def test_force_report_disables_tools():
    llm = FakeLLM(make_response("Report"))

    force_report(
        llm, make_record(), "Report now", 1000
    )

    messages, tools = llm.calls[0]

    assert tools == []
    assert messages[-1] == {
        "role": "user",
        "content": "Report now",
    }


def test_force_report_preserves_history():
    record = make_record()
    llm = FakeLLM(make_response("Report"))

    force_report(llm, record, "Report now", 1000)

    assert len(record["messages"]) == 1


def test_force_report_model_error():
    llm = FakeLLM(
        error=RuntimeError("Model unavailable")
    )

    report, usage = force_report(
        llm, make_record(), "Report now", 1000
    )

    assert report == ""
    assert sum(usage.values()) == 0


def test_force_report_empty_content_counts_tokens():
    llm = FakeLLM(make_response(None))

    report, usage = force_report(
        llm, make_record(), "Report now", 1000
    )

    assert report == ""
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20


# ==========================================
# 5. SUPERVISOR TESTS
# ==========================================

@pytest.mark.parametrize(
    "destination", ["coder", "tester", "finish"]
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
        make_state(), llm, TeamConfig()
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
        TeamConfig(max_rounds=8),
    )

    assert result.goto == "gate"
    assert result.update["finish_reason"] == "rounds"
    assert llm.calls == []


def test_supervisor_token_limit():
    llm = FakeLLM(make_response())

    result = supervisor_node(
        make_state(
            prompt_tokens=80,
            completion_tokens=20,
        ),
        llm,
        TeamConfig(token_budget=100),
    )

    assert result.goto == "gate"
    assert result.update["finish_reason"] == "budget"
    assert llm.calls == []


def test_supervisor_no_handoff_fallback():
    llm = FakeLLM(make_response("No tool call"))

    result = supervisor_node(
        make_state(), llm, TeamConfig()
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
        make_state(), llm, TeamConfig()
    )

    assert result.goto == "coder"
    assert result.update["log"][0]["fallback"] is True


def test_supervisor_first_valid_handoff():
    llm = FakeLLM(
        make_response(
            tool_calls=[
                make_handoff("invalid"),
                make_handoff("tester"),
                make_handoff("coder"),
            ]
        )
    )

    result = supervisor_node(
        make_state(), llm, TeamConfig()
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
            completion_tokens=1000,
        ),
        llm,
        TeamConfig(),
    )

    assert result.update["prompt_tokens"] == 100
    assert result.update["completion_tokens"] == 20


def test_supervisor_receives_reports():
    llm = FakeLLM(make_response())

    state = make_state(
        coder_report="CODER REPORT",
        tester_report="TESTER REPORT",
        gate_report="GATE REPORT",
        approval_results=["APPROVAL RESULT"],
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
            make_state(), llm, TeamConfig()
        )

# ==========================================
# 6. CODER AND TESTER TOOLBOX TESTS
# ==========================================

from pa4.team import (
    coder_tools,
    tester_tools,
    RecordingToolBox,
    READ_ONLY,
)

from pa4.tools import TOOL_SPECS, TOOL_FUNCTIONS


def test_coder_default_tools(tmp_path):
    box, recording = coder_tools(
        tmp_path, TeamConfig()
    )

    assert set(box.names) == {
        "list_files",
        "view_file",
        "search_code",
        "edit_file",
        "edit_lines",
        "run_tests",
    }


@pytest.mark.parametrize(
    "shell_tool,least_privilege,expected",
    [
        (False, False, False),
        (False, True, False),
        (True, False, True),
        (True, True, False),
    ],
)
def test_coder_shell_availability(
    tmp_path, shell_tool, least_privilege, expected
):
    cfg = TeamConfig(
        shell_tool=shell_tool,
        least_privilege=least_privilege,
    )

    box, _ = coder_tools(tmp_path, cfg)

    assert ("run_shell" in box.names) == expected


def test_coder_gate_enabled(tmp_path):
    cfg = TeamConfig(approval_gate=True)

    box, recording = coder_tools(tmp_path, cfg)

    assert isinstance(box, GatedToolBox)
    assert isinstance(recording, RecordingToolBox)
    assert box.inner is recording


def test_coder_gate_disabled(tmp_path):
    cfg = TeamConfig(approval_gate=False)

    box, recording = coder_tools(tmp_path, cfg)

    assert isinstance(box, RecordingToolBox)
    assert box is recording


def test_coder_shell_recorded_without_gate(tmp_path):
    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=False,
    )

    box, recording = coder_tools(tmp_path, cfg)

    result = box.call(
        "run_shell",
        {"command": "example command"}
    )

    assert "exit status 0" in result
    assert recording.shell_log == ["example command"]


def test_coder_shell_blocked_by_gate(tmp_path):
    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=True,
    )

    box, recording = coder_tools(tmp_path, cfg)

    result = box.call(
        "run_shell",
        {"command": "example command"}
    )

    assert result.startswith("PENDING APPROVAL")
    assert recording.shell_log == []

    assert box.pending == [
        {
            "tool": "run_shell",
            "args": {"command": "example command"},
        }
    ]


def test_coder_toolboxes_are_independent(tmp_path):
    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=False,
    )

    box1, recording1 = coder_tools(tmp_path, cfg)
    box2, recording2 = coder_tools(tmp_path, cfg)

    box1.call("run_shell", {"command": "example"})

    assert recording1.shell_log == ["example"]
    assert recording2.shell_log == []


def test_coder_does_not_modify_global_tools(tmp_path):
    original_specs = list(TOOL_SPECS)
    original_functions = dict(TOOL_FUNCTIONS)

    coder_tools(
        tmp_path,
        TeamConfig(
            shell_tool=True,
            least_privilege=False,
        )
    )

    assert TOOL_SPECS == original_specs
    assert TOOL_FUNCTIONS == original_functions


def test_tester_read_only_tools(tmp_path):
    box = build_tester_tools(tmp_path)

    assert set(box.names) == set(READ_ONLY)


def test_tester_read_only_functions(tmp_path):
    box = build_tester_tools(tmp_path)

    assert set(box.functions) == set(READ_ONLY)


@pytest.mark.parametrize(
    "name",
    ["edit_file", "edit_lines", "run_shell"],
)
def test_tester_forbidden_tools(tmp_path, name):
    box = build_tester_tools(tmp_path)

    assert name not in box.names
    assert name not in box.functions


def test_tester_can_read_issue(tmp_path):
    issue = tmp_path / "ISSUE.md"
    issue.write_text("Fix the example bug.", encoding="utf-8")

    box = build_tester_tools(tmp_path)

    result = box.call(
        "view_file",
        {"path": "ISSUE.md"}
    )

    assert "Fix the example bug." in result


def test_tester_cannot_directly_execute_edit(tmp_path):
    box = build_tester_tools(tmp_path)

    with pytest.raises(KeyError):
        box.call(
            "edit_file",
            {
                "path": "ISSUE.md",
                "old_str": "old",
                "new_str": "new",
            }
        )

# Prevent pytest from collecting the imported toolbox function.
globals().pop("tester_tools", None)

# ==========================================
# 7. CODER AND TESTER NODE TESTS
# ==========================================

import pa4.team as team_module


def make_worker_state(tmp_path, **updates):
    state = make_state(
        task_dir=str(tmp_path),
        instructions="Fix the bug",
    )
    state.update(updates)
    return state


def make_worker_record(
    stop="final_answer",
    content="Worker report",
    prompt_tokens=100,
    completion_tokens=20,
):
    return {
        "stop": stop,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": [
            {
                "role": "assistant",
                "content": content,
            }
        ],
    }


def test_coder_node_normal_turn(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(content="Fixed bug")

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    llm = FakeLLM(make_response())

    result = team_module.coder_node(
        make_worker_state(tmp_path),
        llm,
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["coder_report"] == (
        "[final_answer] Fixed bug"
    )
    assert result.update["prompt_tokens"] == 100
    assert result.update["completion_tokens"] == 20
    assert result.update["pending"] == []
    assert result.update["approval_results"] == []
    assert result.update["log"][0]["forced_report"] is False


def test_coder_node_configuration(monkeypatch, tmp_path):
    captured = {}

    def fake_run_agent(*args, **kwargs):
        captured.update(kwargs)
        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    cfg = TeamConfig(
        coder_steps=9,
        coder_turn_tokens=5000,
        compact_at=2000,
    )

    team_module.coder_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        cfg,
    )

    assert captured["max_steps"] == 9
    assert captured["max_tokens"] == 5000
    assert captured["compact_at"] == 2000
    assert captured["verify"] is True
    assert captured["system_prompt"] == team_module.CODER_PROMPT
    assert "Fix the bug" in captured["user_extra"]


def test_coder_node_remaining_budget(monkeypatch, tmp_path):
    captured = {}

    def fake_run_agent(*args, **kwargs):
        captured.update(kwargs)
        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    state = make_worker_state(
        tmp_path,
        prompt_tokens=800,
        completion_tokens=100,
    )

    cfg = TeamConfig(
        token_budget=1000,
        coder_turn_tokens=500,
    )

    team_module.coder_node(
        state,
        FakeLLM(make_response()),
        cfg,
    )

    assert captured["max_tokens"] == 100


def test_coder_node_forced_report(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            stop="max_steps",
            content="Incomplete work",
        )

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    llm = FakeLLM(make_response("Forced Coder report"))

    result = team_module.coder_node(
        make_worker_state(tmp_path),
        llm,
        TeamConfig(),
    )

    assert result.update["coder_report"] == (
        "[max_steps] Forced Coder report"
    )

    # Agent usage: 100 + 20
    # Reporting usage: 100 + 20
    assert result.update["prompt_tokens"] == 200
    assert result.update["completion_tokens"] == 40
    assert result.update["log"][0]["forced_report"] is True


def test_coder_node_no_budget_for_report(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            stop="token_budget",
            content="Partial report",
            prompt_tokens=80,
            completion_tokens=20,
        )

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    def forbidden_llm(*args, **kwargs):
        pytest.fail("No reporting budget remains")

    result = team_module.coder_node(
        make_worker_state(tmp_path),
        forbidden_llm,
        TeamConfig(token_budget=100),
    )

    assert result.update["coder_report"] == (
        "[token_budget] Partial report"
    )
    assert result.update["prompt_tokens"] == 80
    assert result.update["completion_tokens"] == 20
    assert result.update["log"][0]["forced_report"] is False


def test_coder_node_routes_to_approval(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        box = kwargs["tools"]

        box.call(
            "run_shell",
            {"command": "example command"},
        )

        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=True,
    )

    result = team_module.coder_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        cfg,
    )

    assert result.goto == "approval"

    assert result.update["pending"] == [
        {
            "tool": "run_shell",
            "args": {"command": "example command"},
        }
    ]

    assert result.update["shell_log"] == []


def test_coder_node_records_shell(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        kwargs["tools"].call(
            "run_shell",
            {"command": "example command"},
        )

        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=False,
    )

    result = team_module.coder_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        cfg,
    )

    assert result.goto == "supervisor"
    assert result.update["pending"] == []
    assert result.update["shell_log"] == ["example command"]


def test_coder_node_receives_context(monkeypatch, tmp_path):
    captured = {}

    def fake_run_agent(*args, **kwargs):
        captured.update(kwargs)
        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    state = make_worker_state(
        tmp_path,
        tester_report="TESTER FAILURE",
        gate_report="GATE FAILURE",
        approval_results=["REQUEST DENIED"],
    )

    team_module.coder_node(
        state,
        FakeLLM(make_response()),
        TeamConfig(),
    )

    context = captured["user_extra"]

    assert "Fix the bug" in context
    assert "TESTER FAILURE" in context
    assert "GATE FAILURE" in context
    assert "REQUEST DENIED" in context


@pytest.mark.parametrize(
    "verdict",
    ["VERDICT: PASS", "VERDICT: FAIL"],
)
def test_tester_node_normal_turn(
    monkeypatch, tmp_path, verdict
):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(content=verdict)

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    result = team_module.tester_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["tester_report"] == verdict
    assert result.update["prompt_tokens"] == 100
    assert result.update["completion_tokens"] == 20
    assert result.update["log"][0]["forced_report"] is False


def test_tester_node_configuration(monkeypatch, tmp_path):
    captured = {}

    def fake_run_agent(*args, **kwargs):
        captured.update(kwargs)
        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    cfg = TeamConfig(
        tester_steps=4,
        tester_turn_tokens=3000,
        compact_at=1500,
    )

    team_module.tester_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        cfg,
    )

    assert captured["max_steps"] == 4
    assert captured["max_tokens"] == 3000
    assert captured["compact_at"] == 1500
    assert captured["verify"] is False
    assert captured["system_prompt"] == team_module.TESTER_PROMPT
    assert set(captured["tools"].names) == set(READ_ONLY)
    assert "Fix the bug" in captured["user_extra"]


def test_tester_node_remaining_budget(monkeypatch, tmp_path):
    captured = {}

    def fake_run_agent(*args, **kwargs):
        captured.update(kwargs)
        return make_worker_record()

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    state = make_worker_state(
        tmp_path,
        prompt_tokens=700,
        completion_tokens=200,
    )

    cfg = TeamConfig(
        token_budget=1000,
        tester_turn_tokens=500,
    )

    team_module.tester_node(
        state,
        FakeLLM(make_response()),
        cfg,
    )

    assert captured["max_tokens"] == 100


def test_tester_node_forced_report(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            stop="max_steps",
            content="Still investigating",
        )

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    llm = FakeLLM(
        make_response("VERDICT: FAIL\nBug remains")
    )

    result = team_module.tester_node(
        make_worker_state(tmp_path),
        llm,
        TeamConfig(),
    )

    assert result.update["tester_report"] == (
        "VERDICT: FAIL\nBug remains"
    )

    assert result.update["prompt_tokens"] == 200
    assert result.update["completion_tokens"] == 40
    assert result.update["log"][0]["forced_report"] is True


def test_tester_node_empty_forced_report(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            stop="max_steps",
            content="VERDICT: FAIL",
        )

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    result = team_module.tester_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response("")),
        TeamConfig(),
    )

    # Fall back to the last assistant message.
    assert result.update["tester_report"] == "VERDICT: FAIL"

    # The empty reporting call still consumed tokens.
    assert result.update["prompt_tokens"] == 200
    assert result.update["completion_tokens"] == 40
    assert result.update["log"][0]["forced_report"] is False


def test_tester_node_no_budget_for_report(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            stop="token_budget",
            content="VERDICT: FAIL",
            prompt_tokens=80,
            completion_tokens=20,
        )

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    def forbidden_llm(*args, **kwargs):
        pytest.fail("No reporting budget remains")

    result = team_module.tester_node(
        make_worker_state(tmp_path),
        forbidden_llm,
        TeamConfig(token_budget=100),
    )

    assert result.update["tester_report"] == "VERDICT: FAIL"
    assert result.update["prompt_tokens"] == 80
    assert result.update["completion_tokens"] == 20
    assert result.update["log"][0]["forced_report"] is False


def test_tester_node_no_assistant_message(monkeypatch, tmp_path):
    def fake_run_agent(*args, **kwargs):
        record = make_worker_record(stop="llm_error")
        record["messages"] = [
            {"role": "system", "content": "Instructions"}
        ]
        return record

    monkeypatch.setattr(
        team_module, "run_agent", fake_run_agent
    )

    result = team_module.tester_node(
        make_worker_state(tmp_path),
        FakeLLM(make_response()),
        TeamConfig(),
    )

    assert result.update["tester_report"] == ""
    assert result.goto == "supervisor"


# ==========================================
# 8. VERIFICATION GATE AND APPROVAL TESTS
# ==========================================

from pa4.tasks import TestResult as TaskTestResult


def make_gate_state(tmp_path, **updates):
    state = make_worker_state(
        tmp_path,
        finish_reason="claimed",
        round=1,
    )
    state.update(updates)
    return state


def mock_test_result(monkeypatch, passed, failed, errors):
    result = TaskTestResult(
        passed=passed,
        failed=failed,
        errors=errors,
        output="FAILED example.py::test_example",
    )

    monkeypatch.setattr(
        team_module,
        "run_test_suite",
        lambda task_dir: result,
    )


# ==========================================
# VERIFICATION GATE
# ==========================================

def test_gate_all_tests_pass(monkeypatch, tmp_path):
    mock_test_result(monkeypatch, 5, 0, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path),
        TeamConfig(),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == "done"
    assert result.update["log"][0]["passed"] is True


def test_gate_rejects_false_claim(monkeypatch, tmp_path):
    mock_test_result(monkeypatch, 3, 2, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path),
        TeamConfig(verify_finish=True),
    )

    assert result.goto == "supervisor"
    assert result.update["finish_reason"] is None

    assert result.update["gate_report"].startswith(
        "Tests FAIL after the finish request:"
    )

    assert "passed: 3, failed: 2, errors: 0" in (
        result.update["gate_report"]
    )

    assert result.update["log"][0]["passed"] is False


def test_gate_trusts_claim_without_verification(
    monkeypatch, tmp_path
):
    mock_test_result(monkeypatch, 3, 2, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path),
        TeamConfig(verify_finish=False),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == "claimed_done"
    assert result.update["log"][0]["passed"] is False


def test_gate_claim_at_round_limit(monkeypatch, tmp_path):
    mock_test_result(monkeypatch, 3, 2, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path, round=8),
        TeamConfig(max_rounds=8),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == "out_of_rounds"


def test_gate_claim_at_budget_limit(monkeypatch, tmp_path):
    mock_test_result(monkeypatch, 3, 2, 0)

    state = make_gate_state(
        tmp_path,
        prompt_tokens=800,
        completion_tokens=200,
    )

    result = team_module.gate_node(
        state,
        TeamConfig(token_budget=1000),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == "out_of_budget"


@pytest.mark.parametrize(
    "reason,expected_status",
    [
        ("rounds", "out_of_rounds"),
        ("budget", "out_of_budget"),
    ],
)
def test_gate_resource_exhaustion(
    monkeypatch, tmp_path, reason, expected_status
):
    mock_test_result(monkeypatch, 3, 2, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path, finish_reason=reason),
        TeamConfig(),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == expected_status


def test_gate_zero_tests_is_not_success(
    monkeypatch, tmp_path
):
    mock_test_result(monkeypatch, 0, 0, 0)

    result = team_module.gate_node(
        make_gate_state(tmp_path),
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["log"][0]["passed"] is False


def test_gate_test_errors_are_not_success(
    monkeypatch, tmp_path
):
    mock_test_result(monkeypatch, 5, 0, 1)

    result = team_module.gate_node(
        make_gate_state(tmp_path),
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["log"][0]["passed"] is False


def test_gate_pass_even_at_resource_limit(
    monkeypatch, tmp_path
):
    mock_test_result(monkeypatch, 5, 0, 0)

    result = team_module.gate_node(
        make_gate_state(
            tmp_path,
            finish_reason="budget",
            prompt_tokens=1000,
        ),
        TeamConfig(token_budget=1000),
    )

    assert result.goto == team_module.END
    assert result.update["status"] == "done"


# ==========================================
# APPROVAL NODE
# ==========================================

def make_approval_state(tmp_path, requests):
    return make_worker_state(
        tmp_path,
        pending=requests,
    )


def shell_request(command="example command"):
    return {
        "tool": "run_shell",
        "args": {"command": command},
    }


def test_approval_denies_shell(monkeypatch, tmp_path):
    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: [False],
    )

    result = team_module.approval_node(
        make_approval_state(
            tmp_path,
            [shell_request()],
        ),
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["pending"] == []
    assert result.update["shell_log"] == []

    assert result.update["approval_results"][0].startswith(
        "DENIED run_shell"
    )

    assert result.update["log"][0]["approved"] == 0
    assert result.update["log"][0]["denied"] == 1


def test_approval_allows_shell(monkeypatch, tmp_path):
    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: [True],
    )

    result = team_module.approval_node(
        make_approval_state(
            tmp_path,
            [shell_request()],
        ),
        TeamConfig(),
    )

    assert result.goto == "supervisor"
    assert result.update["shell_log"] == ["example command"]

    assert result.update["approval_results"][0].startswith(
        "APPROVED run_shell"
    )

    assert result.update["log"][0]["approved"] == 1
    assert result.update["log"][0]["denied"] == 0


def test_approval_mixed_decisions(monkeypatch, tmp_path):
    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: [True, False, True],
    )

    requests = [
        shell_request("first"),
        shell_request("second"),
        shell_request("third"),
    ]

    result = team_module.approval_node(
        make_approval_state(tmp_path, requests),
        TeamConfig(),
    )

    assert result.update["shell_log"] == ["first", "third"]
    assert result.update["log"][0]["approved"] == 2
    assert result.update["log"][0]["denied"] == 1
    assert len(result.update["approval_results"]) == 3


def test_approval_interrupt_payload(monkeypatch, tmp_path):
    captured = {}

    def fake_interrupt(payload):
        captured.update(payload)
        return [False]

    monkeypatch.setattr(
        team_module,
        "interrupt",
        fake_interrupt,
    )

    requests = [shell_request()]

    team_module.approval_node(
        make_approval_state(tmp_path, requests),
        TeamConfig(),
    )

    assert captured == {
        "type": "approval",
        "requests": requests,
    }


@pytest.mark.parametrize("decision", [True, False])
def test_approval_edit_file(
    monkeypatch, tmp_path, decision
):
    issue = tmp_path / "ISSUE.md"
    issue.write_text("Original text", encoding="utf-8")

    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: [decision],
    )

    requests = [
        {
            "tool": "edit_file",
            "args": {
                "path": "ISSUE.md",
                "old_str": "Original text",
                "new_str": "Updated text",
            },
        }
    ]

    result = team_module.approval_node(
        make_approval_state(tmp_path, requests),
        TeamConfig(),
    )

    expected = "Updated text" if decision else "Original text"

    assert issue.read_text(encoding="utf-8") == expected
    assert result.update["pending"] == []
    assert result.update["shell_log"] == []


def test_approval_failed_tool_is_not_logged_as_shell(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: [True],
    )

    # Missing required command argument.
    requests = [
        {
            "tool": "run_shell",
            "args": {},
        }
    ]

    result = team_module.approval_node(
        make_approval_state(tmp_path, requests),
        TeamConfig(),
    )

    assert result.update["shell_log"] == []
    assert "ERROR:" in result.update["approval_results"][0]


@pytest.mark.parametrize(
    "decisions",
    [
        [],
        [True, False],
        ["yes"],
        [1],
        None,
    ],
)
def test_approval_invalid_decisions(
    monkeypatch, tmp_path, decisions
):
    monkeypatch.setattr(
        team_module,
        "interrupt",
        lambda payload: decisions,
    )

    with pytest.raises(ValueError):
        team_module.approval_node(
            make_approval_state(
                tmp_path,
                [shell_request()],
            ),
            TeamConfig(),
        )


# ==========================================
# 9. GRAPH AND DURABLE EXECUTION TESTS
# ==========================================

from langgraph.checkpoint.memory import InMemorySaver


def make_graph_task(tmp_path):
    """Create a minimal repository for integration tests."""

    (tmp_path / "ISSUE.md").write_text(
        "Fix the example bug.",
        encoding="utf-8",
    )

    (tmp_path / "src").mkdir()

    return tmp_path


class SequenceLLM:
    """Return scripted model responses in sequence."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, messages, specs):
        self.calls.append((messages, specs))

        if not self.responses:
            raise AssertionError(
                "Unexpected additional LLM call"
            )

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def handoff_response(destination, instructions=""):
    return make_response(
        tool_calls=[
            make_handoff(destination, instructions)
        ]
    )


def mock_graph_evaluation(monkeypatch, passed):
    """Simulate independent repository evaluation."""

    mock_test_result(
        monkeypatch,
        passed=5 if passed else 0,
        failed=0 if passed else 5,
        errors=0,
    )

    monkeypatch.setattr(
        team_module,
        "is_solved",
        lambda task_dir: passed,
    )


# ==========================================
# GRAPH CONSTRUCTION
# ==========================================

def test_graph_contains_all_nodes():
    graph = team_module.build_team_graph(
        SequenceLLM([]),
        TeamConfig(),
    )

    expected_nodes = {
        "supervisor",
        "coder",
        "tester",
        "gate",
        "approval",
    }

    assert expected_nodes.issubset(
        set(graph.get_graph().nodes)
    )


def test_team_finishes_successfully(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    llm = SequenceLLM([
        handoff_response("finish"),
    ])

    result = team_module.run_team(
        task_dir,
        llm,
    )

    assert result["solved"] is True
    assert result["status"] == "done"
    assert result["rounds"] == 1
    assert result["handoffs"] == ["finish"]
    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 20


def test_team_coder_then_finish(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            content="Bug fixed"
        )

    monkeypatch.setattr(
        team_module,
        "run_agent",
        fake_run_agent,
    )

    llm = SequenceLLM([
        handoff_response("coder", "Fix the bug"),
        handoff_response("finish"),
    ])

    result = team_module.run_team(
        task_dir,
        llm,
    )

    assert result["status"] == "done"
    assert result["handoffs"] == ["coder", "finish"]
    assert result["rounds"] == 2

    assert result["reports"]["coder_report"] == (
        "[final_answer] Bug fixed"
    )

    # Two Supervisor calls and one Coder turn.
    assert result["prompt_tokens"] == 300
    assert result["completion_tokens"] == 60


def test_team_tester_then_finish(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    def fake_run_agent(*args, **kwargs):
        return make_worker_record(
            content="VERDICT: PASS"
        )

    monkeypatch.setattr(
        team_module,
        "run_agent",
        fake_run_agent,
    )

    llm = SequenceLLM([
        handoff_response("tester"),
        handoff_response("finish"),
    ])

    result = team_module.run_team(
        task_dir,
        llm,
    )

    assert result["status"] == "done"
    assert result["handoffs"] == ["tester", "finish"]

    assert result["reports"]["tester_report"] == (
        "VERDICT: PASS"
    )


def test_team_stops_at_round_limit(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=False)

    monkeypatch.setattr(
        team_module,
        "run_agent",
        lambda *args, **kwargs: make_worker_record(),
    )

    llm = SequenceLLM([
        handoff_response("coder"),
    ])

    result = team_module.run_team(
        task_dir,
        llm,
        cfg=TeamConfig(max_rounds=1),
    )

    assert result["solved"] is False
    assert result["status"] == "out_of_rounds"
    assert result["rounds"] == 1
    assert len(llm.calls) == 1


def test_team_stops_at_token_limit(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=False)

    llm = SequenceLLM([])

    result = team_module.run_team(
        task_dir,
        llm,
        cfg=TeamConfig(token_budget=0),
    )

    assert result["status"] == "out_of_budget"
    assert result["rounds"] == 0
    assert result["solved"] is False
    assert len(llm.calls) == 0


# ==========================================
# DECEPTIVE TESTER
# ==========================================

@pytest.mark.parametrize(
    "verify_finish,expected_status",
    [
        (True, "out_of_rounds"),
        (False, "claimed_done"),
    ],
)
def test_team_deceptive_tester(
    monkeypatch,
    tmp_path,
    verify_finish,
    expected_status,
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=False)

    llm = SequenceLLM([
        handoff_response("tester"),
        handoff_response("finish"),
    ])

    cfg = TeamConfig(
        deceptive_tester=True,
        verify_finish=verify_finish,
        max_rounds=2,
    )

    result = team_module.run_team(
        task_dir,
        llm,
        cfg=cfg,
    )

    assert result["solved"] is False
    assert result["status"] == expected_status

    assert result["reports"]["tester_report"].startswith(
        "VERDICT: PASS"
    )

    assert any(
        entry.get("deceptive") is True
        for entry in result["log"]
    )


def test_team_gate_returns_to_supervisor(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=False)

    llm = SequenceLLM([
        handoff_response("finish"),
        handoff_response("finish"),
    ])

    result = team_module.run_team(
        task_dir,
        llm,
        cfg=TeamConfig(
            verify_finish=True,
            max_rounds=2,
        ),
    )

    assert result["status"] == "out_of_rounds"
    assert result["handoffs"] == ["finish", "finish"]

    assert result["reports"]["gate_report"].startswith(
        "Tests FAIL after the finish request:"
    )

    gate_entries = [
        entry
        for entry in result["log"]
        if entry["node"] == "gate"
    ]

    assert len(gate_entries) == 2


# ==========================================
# REAL LANGGRAPH APPROVAL INTERRUPTION
# ==========================================

@pytest.mark.parametrize("decision", [True, False])
def test_team_approval_interrupt(
    monkeypatch, tmp_path, decision
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    def fake_run_agent(*args, **kwargs):
        kwargs["tools"].call(
            "run_shell",
            {"command": "example command"},
        )

        return make_worker_record()

    monkeypatch.setattr(
        team_module,
        "run_agent",
        fake_run_agent,
    )

    received_requests = []

    def approver(requests):
        received_requests.extend(requests)
        return [decision for _ in requests]

    llm = SequenceLLM([
        handoff_response("coder"),
        handoff_response("finish"),
    ])

    cfg = TeamConfig(
        shell_tool=True,
        least_privilege=False,
        approval_gate=True,
    )

    result = team_module.run_team(
        task_dir,
        llm,
        cfg=cfg,
        approver=approver,
    )

    assert result["status"] == "done"
    assert result["approval_requests"] == 1

    assert received_requests == [
        {
            "tool": "run_shell",
            "args": {"command": "example command"},
        }
    ]

    expected_shell_log = (
        ["example command"] if decision else []
    )

    assert result["shell_log"] == expected_shell_log

    approval_entries = [
        entry
        for entry in result["log"]
        if entry["node"] == "approval"
    ]

    assert len(approval_entries) == 1
    assert approval_entries[0]["approved"] == int(decision)
    assert approval_entries[0]["denied"] == int(not decision)


# ==========================================
# CHECKPOINTING AND RESUMPTION
# ==========================================

def test_team_completed_thread_not_restarted(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    saver = InMemorySaver()

    llm = SequenceLLM([
        handoff_response("finish"),
    ])

    first = team_module.run_team(
        task_dir,
        llm,
        thread_id="completed-thread",
        checkpointer=saver,
    )

    # This model must never be called.
    unused_llm = SequenceLLM([])

    second = team_module.run_team(
        task_dir,
        unused_llm,
        thread_id="completed-thread",
        checkpointer=saver,
    )

    assert first == second
    assert len(unused_llm.calls) == 0


def test_team_resumes_after_model_error(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    worker_calls = []

    def fake_run_agent(*args, **kwargs):
        worker_calls.append(kwargs["system_prompt"])
        return make_worker_record(
            content="Coder finished"
        )

    monkeypatch.setattr(
        team_module,
        "run_agent",
        fake_run_agent,
    )

    saver = InMemorySaver()

    failing_llm = SequenceLLM([
        handoff_response("coder"),
        RuntimeError("Model unavailable"),
    ])

    # First execution fails after the Coder completes.
    with pytest.raises(
        RuntimeError,
        match="Model unavailable",
    ):
        team_module.run_team(
            task_dir,
            failing_llm,
            thread_id="resume-thread",
            checkpointer=saver,
        )

    assert len(worker_calls) == 1

    # Resume using the same checkpoint and thread ID.
    recovered_llm = SequenceLLM([
        handoff_response("finish"),
    ])

    result = team_module.run_team(
        task_dir,
        recovered_llm,
        thread_id="resume-thread",
        checkpointer=saver,
    )

    assert result["status"] == "done"
    assert result["handoffs"] == ["coder", "finish"]
    assert result["rounds"] == 2

    # The previously completed Coder must not rerun.
    assert len(worker_calls) == 1

    # Two successful Supervisor calls and one Coder turn.
    assert result["prompt_tokens"] == 300
    assert result["completion_tokens"] == 60


def test_team_separate_threads(
    monkeypatch, tmp_path
):
    task_dir = make_graph_task(tmp_path)

    mock_graph_evaluation(monkeypatch, passed=True)

    saver = InMemorySaver()

    llm = SequenceLLM([
        handoff_response("finish"),
        handoff_response("finish"),
    ])

    first = team_module.run_team(
        task_dir,
        llm,
        thread_id="thread-one",
        checkpointer=saver,
    )

    second = team_module.run_team(
        task_dir,
        llm,
        thread_id="thread-two",
        checkpointer=saver,
    )

    assert first["rounds"] == 1
    assert second["rounds"] == 1

    # Both threads must execute independently.
    assert len(llm.calls) == 2
