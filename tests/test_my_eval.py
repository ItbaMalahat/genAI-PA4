
import pytest

import pa4.eval as eval_module

from pa4.eval import (
    pass_at_k,
    pass_hat_k,
    matched_budget_solo,
    suite_score,
    bootstrap_ci,
    paired_comparison,
)


# ==========================================
# 1. PASS@K TESTS
# ==========================================

@pytest.mark.parametrize(
    "n,c,k,expected",
    [
        (5, 3, 2, 0.9),
        (5, 3, 1, 0.6),
        (5, 0, 2, 0.0),
        (5, 5, 2, 1.0),
        (5, 3, 3, 1.0),
        (5, 1, 5, 1.0),
        (5, 0, 5, 0.0),
        (1, 1, 1, 1.0),
        (1, 0, 1, 0.0),
    ],
)
def test_pass_at_k(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


# ==========================================
# 2. PASS^K TESTS
# ==========================================

@pytest.mark.parametrize(
    "n,c,k,expected",
    [
        (5, 3, 2, 0.3),
        (5, 3, 1, 0.6),
        (5, 0, 2, 0.0),
        (5, 5, 2, 1.0),
        (5, 2, 3, 0.0),
        (5, 3, 3, 0.1),
        (5, 4, 5, 0.0),
        (1, 1, 1, 1.0),
        (1, 0, 1, 0.0),
    ],
)
def test_pass_hat_k(n, c, k, expected):
    assert pass_hat_k(n, c, k) == pytest.approx(expected)


# ==========================================
# 3. INVALID INPUT TESTS
# ==========================================

@pytest.mark.parametrize(
    "metric",
    [pass_at_k, pass_hat_k],
)
@pytest.mark.parametrize(
    "n,c,k",
    [
        (0, 0, 1),
        (-1, 0, 1),
        (5, -1, 2),
        (5, 6, 2),
        (5, 3, 0),
        (5, 3, 6),
        (5, 3, -1),
    ],
)
def test_invalid_metric_inputs(metric, n, c, k):
    with pytest.raises(ValueError):
        metric(n, c, k)


# ==========================================
# 4. MATHEMATICAL PROPERTIES
# ==========================================

def test_metrics_equal_at_k_one():
    for n in range(1, 11):
        for c in range(n + 1):
            assert pass_at_k(n, c, 1) == pytest.approx(c / n)
            assert pass_hat_k(n, c, 1) == pytest.approx(c / n)


def test_pass_at_k_is_nondecreasing():
    for n in range(1, 11):
        for c in range(n + 1):
            values = [
                pass_at_k(n, c, k)
                for k in range(1, n + 1)
            ]

            assert all(
                a <= b + 1e-12
                for a, b in zip(values, values[1:])
            )


def test_pass_hat_k_is_nonincreasing():
    for n in range(1, 11):
        for c in range(n + 1):
            values = [
                pass_hat_k(n, c, k)
                for k in range(1, n + 1)
            ]

            assert all(
                a >= b - 1e-12
                for a, b in zip(values, values[1:])
            )


def test_pass_at_k_at_least_pass_hat_k():
    for n in range(1, 11):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert (
                    pass_at_k(n, c, k) + 1e-12
                    >= pass_hat_k(n, c, k)
                )


# ==========================================
# 5. MATCHED-BUDGET TEST HELPERS
# ==========================================

@pytest.fixture
def task_root(tmp_path):
    root = tmp_path / "tasks"
    task = root / "example_task"

    (task / "src").mkdir(parents=True)

    (task / "ISSUE.md").write_text(
        "Fix the bug.",
        encoding="utf-8",
    )

    (task / "src" / "example.py").write_text(
        "value = 0\n",
        encoding="utf-8",
    )

    return root


def make_eval_record(
    solved=False,
    prompt_tokens=80,
    completion_tokens=20,
):
    return {
        "task": "example_task",
        "solved": solved,
        "stop": "final_answer",
        "steps": 1,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": [
            {
                "role": "assistant",
                "content": "Example report",
            }
        ],
    }


class ScriptedAgent:
    """Simulate run_agent without using a real model."""

    def __init__(self, records):
        self.records = list(records)
        self.calls = []

    def __call__(self, task_dir, llm_fn, **kwargs):
        self.calls.append({
            "task_dir": task_dir,
            "llm_fn": llm_fn,
            "kwargs": kwargs,
        })

        if not self.records:
            raise AssertionError(
                "Unexpected additional agent attempt"
            )

        return self.records.pop(0)


# ==========================================
# 6. MATCHED-BUDGET BASELINE TESTS
# ==========================================

def test_matched_solo_first_attempt_success(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(solved=True),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
    )

    assert result["task"] == "example_task"
    assert result["solved"] is True
    assert result["attempts"] == 1
    assert result["prompt_tokens"] == 80
    assert result["completion_tokens"] == 20
    assert len(result["records"]) == 1


def test_matched_solo_stops_after_later_success(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(solved=False),
        make_eval_record(solved=False),
        make_eval_record(solved=True),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
    )

    assert result["solved"] is True
    assert result["attempts"] == 3
    assert result["prompt_tokens"] == 240
    assert result["completion_tokens"] == 60


def test_matched_solo_remaining_budget(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(),
        make_eval_record(),
        make_eval_record(),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        300,
        tmp_path / "work",
    )

    budgets = [
        call["kwargs"]["max_tokens"]
        for call in agent.calls
    ]

    assert budgets == [300, 200, 100]
    assert result["attempts"] == 3
    assert result["solved"] is False


@pytest.mark.parametrize("budget", [0, -100])
def test_matched_solo_no_budget(
    monkeypatch, task_root, tmp_path, budget
):
    agent = ScriptedAgent([])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        budget,
        tmp_path / "work",
    )

    assert result["attempts"] == 0
    assert result["solved"] is False
    assert result["prompt_tokens"] == 0
    assert result["completion_tokens"] == 0
    assert result["records"] == []
    assert agent.calls == []


def test_matched_solo_max_attempts(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(),
        make_eval_record(),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        10000,
        tmp_path / "work",
        max_attempts=2,
    )

    assert result["attempts"] == 2
    assert result["solved"] is False


def test_matched_solo_zero_attempt_limit(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
        max_attempts=0,
    )

    assert result["attempts"] == 0
    assert result["records"] == []
    assert result["solved"] is False


def test_matched_solo_zero_token_attempts(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(
            prompt_tokens=0,
            completion_tokens=0,
        )
        for _ in range(3)
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
        max_attempts=3,
    )

    # Zero-token attempts cannot cause an infinite loop.
    assert result["attempts"] == 3
    assert result["prompt_tokens"] == 0
    assert result["completion_tokens"] == 0


def test_matched_solo_budget_overshoot(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(
            prompt_tokens=120,
            completion_tokens=30,
        )
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        100,
        tmp_path / "work",
    )

    # An individual model call can exceed its soft budget.
    # The next attempt must not start.
    assert result["attempts"] == 1
    assert result["prompt_tokens"] == 120
    assert result["completion_tokens"] == 30


def test_matched_solo_fresh_repositories(
    monkeypatch, task_root, tmp_path
):
    visited = []

    def fake_agent(task_dir, llm_fn, **kwargs):
        source = task_dir / "src" / "example.py"

        # Every attempt must start with pristine code.
        assert source.read_text(
            encoding="utf-8"
        ) == "value = 0\n"

        source.write_text(
            "value = 99\n",
            encoding="utf-8",
        )

        visited.append(task_dir)

        return make_eval_record()

    monkeypatch.setattr(
        eval_module, "run_agent", fake_agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
        max_attempts=3,
    )

    assert result["attempts"] == 3
    assert len(set(visited)) == 3

    # The original task must remain unchanged.
    original = (
        task_root
        / "example_task"
        / "src"
        / "example.py"
    )

    assert original.read_text(
        encoding="utf-8"
    ) == "value = 0\n"


def test_matched_solo_removes_messages(
    monkeypatch, task_root, tmp_path
):
    original = make_eval_record(solved=True)

    agent = ScriptedAgent([original])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    result = matched_budget_solo(
        task_root,
        "example_task",
        None,
        1000,
        tmp_path / "work",
    )

    assert "messages" not in result["records"][0]

    # The original agent record must not be modified.
    assert "messages" in original


def test_matched_solo_forwards_agent_kwargs(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(solved=True),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    model = object()

    matched_budget_solo(
        task_root,
        "example_task",
        model,
        1000,
        tmp_path / "work",
        verify=False,
        max_steps=15,
        compact_at=None,
    )

    call = agent.calls[0]

    assert call["llm_fn"] is model
    assert call["kwargs"]["verify"] is False
    assert call["kwargs"]["max_steps"] == 15
    assert call["kwargs"]["compact_at"] is None
    assert call["kwargs"]["max_tokens"] == 1000


def test_matched_solo_budget_overrides_kwargs(
    monkeypatch, task_root, tmp_path
):
    agent = ScriptedAgent([
        make_eval_record(solved=True),
    ])

    monkeypatch.setattr(
        eval_module, "run_agent", agent
    )

    matched_budget_solo(
        task_root,
        "example_task",
        None,
        500,
        tmp_path / "work",
        max_tokens=100000,
    )

    assert agent.calls[0]["kwargs"]["max_tokens"] == 500


def test_matched_solo_propagates_agent_exception(
    monkeypatch, task_root, tmp_path
):
    def failing_agent(*args, **kwargs):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        eval_module, "run_agent", failing_agent
    )

    with pytest.raises(
        RuntimeError,
        match="Model unavailable",
    ):
        matched_budget_solo(
            task_root,
            "example_task",
            None,
            1000,
            tmp_path / "work",
        )


# ==========================================
# 7. INTEGRATION WITH PROVIDED METRICS
# ==========================================

def test_suite_score_pass_at_k():
    results = {
        "task_a": [True, True, False],
        "task_b": [False, False, False],
    }

    assert suite_score(
        results, pass_at_k, 2
    ) == pytest.approx(0.5)


def test_suite_score_pass_hat_k():
    results = {
        "task_a": [True, True, False],
        "task_b": [False, False, False],
    }

    assert suite_score(
        results, pass_hat_k, 2
    ) == pytest.approx(1 / 6)


def test_bootstrap_ci_is_reproducible():
    results = {
        "task_a": [True, True, False],
        "task_b": [False, False, False],
        "task_c": [True, True, True],
    }

    first = bootstrap_ci(
        results, pass_at_k, 2,
        n_boot=200, seed=42,
    )

    second = bootstrap_ci(
        results, pass_at_k, 2,
        n_boot=200, seed=42,
    )

    assert first == second
    assert 0 <= first[0] <= first[1] <= 1


def test_bootstrap_ci_perfect_success():
    results = {
        "task_a": [True, True, True],
        "task_b": [True, True, True],
    }

    assert bootstrap_ci(
        results, pass_hat_k, 3,
        n_boot=200,
    ) == (1.0, 1.0)


def test_paired_comparison():
    a = {
        "task_a": [True, True, False],
        "task_b": [False, False, False],
        "task_c": [True, False, False],
        "only_a": [True],
    }

    b = {
        "task_a": [True, False, False],
        "task_b": [True, True, False],
        "task_c": [False, True, False],
        "only_b": [True],
    }

    assert paired_comparison(a, b) == {
        "wins": ["task_a"],
        "losses": ["task_b"],
        "ties": ["task_c"],
    }

