import pytest

from pa4.tasks import ToolError

from pa4.tools import (
    view_file,
    search_code,
    edit_file,
    edit_lines,
    TOOL_SPECS
)


@pytest.fixture
def repo(tmp_path):
    """Create a temporary repository for testing."""

    src = tmp_path / "src"
    src.mkdir()

    (src / "math.py").write_text(
        "def add(a, b):\n"
        "    return a - b\n"
        "\n"
        "def multiply(a, b):\n"
        "    return a * b\n",
        encoding="utf-8"
    )

    (src / "empty.txt").write_text(
        "", encoding="utf-8"
    )

    (src / "fruits.txt").write_text(
        "apple\nbanana\norange\nmango\n",
        encoding="utf-8"
    )

    return tmp_path


# ==========================================
# VIEW FILE
# ==========================================

def test_view_normal(repo):
    result = view_file(
        repo, "src/math.py", start=1, window=2
    )

    assert result == (
        "src/math.py (lines 1-2 of 5)\n"
        "   1 | def add(a, b):\n"
        "   2 |     return a - b"
    )


def test_view_empty(repo):
    assert view_file(repo, "src/empty.txt") == (
        "src/empty.txt (empty file)"
    )


def test_view_clamping(repo):
    result = view_file(
        repo, "src/math.py", start=100, window=0
    )

    assert result == (
        "src/math.py (lines 5-5 of 5)\n"
        "   5 |     return a * b"
    )


def test_view_missing(repo):
    with pytest.raises(ToolError):
        view_file(repo, "src/missing.py")


# ==========================================
# SEARCH CODE
# ==========================================

def test_search_normal(repo):
    result = search_code(repo, "return")

    assert result == (
        "src/math.py:2: return a - b\n"
        "src/math.py:5: return a * b"
    )


def test_search_limit(repo):
    result = search_code(
        repo, "return", max_hits=1
    )

    assert result == (
        "src/math.py:2: return a - b\n"
        "[... 1 more matches]"
    )


def test_search_no_matches(repo):
    result = search_code(repo, "xyz123")

    assert result == "no matches for 'xyz123'"


def test_search_empty_pattern(repo):
    with pytest.raises(ToolError):
        search_code(repo, "")


# ==========================================
# EDIT FILE
# ==========================================

def test_edit_file_success(repo):
    result = edit_file(
        repo,
        "src/math.py",
        "return a - b",
        "return a + b"
    )

    assert result == "OK: edited src/math.py"

    text = (repo / "src/math.py").read_text(
        encoding="utf-8"
    )

    assert "return a + b" in text
    assert "return a - b" not in text


def test_edit_ambiguous(repo):
    p = repo / "src/math.py"
    original = p.read_bytes()

    with pytest.raises(ToolError, match="found 2 matches"):
        edit_file(
            repo, "src/math.py", "return", "print"
        )

    assert p.read_bytes() == original


def test_edit_syntax_error(repo):
    p = repo / "src/math.py"
    original = p.read_bytes()

    with pytest.raises(
        ToolError,
        match="edit reverted: syntax error.*line 2"
    ):
        edit_file(
            repo,
            "src/math.py",
            "return a - b",
            "return a +"
        )

    assert p.read_bytes() == original


def test_edit_empty_old_string(repo):
    with pytest.raises(ToolError, match="found 0 matches"):
        edit_file(
            repo, "src/math.py", "", "hello"
        )


# ==========================================
# EDIT LINES
# ==========================================

def test_edit_lines_replace(repo):
    result = edit_lines(
        repo, "src/fruits.txt", 2, 3, "grape"
    )

    assert result == (
        "OK: replaced lines 2-3 of "
        "src/fruits.txt (1 new lines)"
    )

    text = (repo / "src/fruits.txt").read_text(
        encoding="utf-8"
    )

    assert text == "apple\ngrape\nmango\n"


def test_edit_lines_insert(repo):
    edit_lines(
        repo, "src/fruits.txt", 2, 1, "grape"
    )

    text = (repo / "src/fruits.txt").read_text(
        encoding="utf-8"
    )

    assert text == (
        "apple\ngrape\nbanana\norange\nmango\n"
    )


def test_edit_lines_delete(repo):
    edit_lines(
        repo, "src/fruits.txt", 2, 3, ""
    )

    text = (repo / "src/fruits.txt").read_text(
        encoding="utf-8"
    )

    assert text == "apple\nmango\n"


def test_edit_lines_append(repo):
    edit_lines(
        repo, "src/fruits.txt", 5, 4, "grape"
    )

    text = (repo / "src/fruits.txt").read_text(
        encoding="utf-8"
    )

    assert text == (
        "apple\nbanana\norange\nmango\ngrape\n"
    )


def test_edit_lines_invalid_range(repo):
    p = repo / "src/fruits.txt"
    original = p.read_bytes()

    with pytest.raises(ToolError):
        edit_lines(
            repo, "src/fruits.txt", 0, 2, "grape"
        )

    assert p.read_bytes() == original


def test_edit_lines_syntax_error(repo):
    p = repo / "src/math.py"
    original = p.read_bytes()

    with pytest.raises(
        ToolError, match="edit reverted: syntax error"
    ):
        edit_lines(
            repo,
            "src/math.py",
            2,
            2,
            "    return a +"
        )

    assert p.read_bytes() == original


# ==========================================
# TOOL SPECS
# ==========================================

def test_tool_names():
    names = [
        spec["function"]["name"]
        for spec in TOOL_SPECS
    ]

    assert names == [
        "list_files",
        "view_file",
        "search_code",
        "edit_file",
        "edit_lines",
        "run_tests"
    ]


def test_required_parameters():
    expected = {
        "list_files": [],
        "view_file": ["path"],
        "search_code": ["pattern"],
        "edit_file": [
            "path", "old_str", "new_str"
        ],
        "edit_lines": [
            "path", "start", "end", "new_text"
        ],
        "run_tests": []
    }

    for spec in TOOL_SPECS:
        function = spec["function"]

        assert function["parameters"]["required"] == (
            expected[function["name"]]
        )