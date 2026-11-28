"""The agent's tools (A2, A3). Partly PROVIDED, partly YOURS.

Every tool is a plain function whose first argument is the task directory; the rest are what the model
supplies. Tools return a string for the model. On bad input they raise `ToolError` with a message written
for the model (the tool box turns it into "ERROR: <message>"), so the model can correct itself.

The precise behaviour of each TODO is in its docstring; the hidden tests check exactly that.
"""
from __future__ import annotations

import py_compile
from pathlib import Path

from .tasks import ToolError, resolve_path, run_test_suite, visible_files

VIEW_DEFAULT = 60   # default window of view_file
VIEW_MAX = 200      # largest window view_file will show


# ---------------------------------------------------------------------------------------------------------
# PROVIDED tools
# ---------------------------------------------------------------------------------------------------------
def list_files(task_dir) -> str:
    """Every file the agent may see, one repo-relative path per line."""
    return "\n".join(visible_files(task_dir))


def run_tests(task_dir) -> str:
    """Run the hidden test suite: 'passed: P, failed: F, errors: E' plus short failure lines."""
    return run_test_suite(task_dir).summary()


# ---------------------------------------------------------------------------------------------------------
# YOUR tools (A3: designed for an LLM, not for a human)
# ---------------------------------------------------------------------------------------------------------
def _read_text(task_dir, path) -> tuple[Path, str]:
    p = resolve_path(task_dir, path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    return p, p.read_text(encoding="utf-8")

def _checked_write(p: Path, updated: str) -> None:
    """Validate Python syntax before saving an edited file."""

    # Syntax validation is required only for Python files.
    if p.suffix == ".py":

        try:
            # Compile the proposed file contents without executing them.
            compile(updated.encode("utf-8"), str(p), "exec")

        except SyntaxError as e:

            # The invalid content has not been written to disk,
            # so the original file remains unchanged.
            raise ToolError(
                f"edit reverted: syntax error at line "
                f"{e.lineno}: {e.msg}"
            ) from e

    # Save the updated content only after validation succeeds.
    p.write_text(updated, encoding="utf-8")
def view_file(task_dir, path: str, start: int = 1, window: int = VIEW_DEFAULT) -> str:
    """Show a window of a file with line numbers.

    Output: a header line '{path} (lines {a}-{b} of {n})', then one line per file line formatted
    f"{i:>4} | {text}". `start` is clamped into [1, n] and `window` into [1, VIEW_MAX]. An empty file gives
    exactly '{path} (empty file)'. A missing path or a directory raises ToolError('no such file: {path}').
    """
        # Read the file using the provided safe helper.
    _, text = _read_text(task_dir, path)

    # Split the text into individual lines.
    lines = text.splitlines()
    n = len(lines)

    # Handle empty files separately.
    if n == 0:
        return f"{path} (empty file)"

    # Restrict start to the valid range [1, n].
    start = max(1, min(start, n))

    # Restrict window to the valid range [1, VIEW_MAX].
    window = max(1, min(window, VIEW_MAX))

    # Calculate the last line to display.
    end = min(start + window - 1, n)

    # Create the output header.
    result = [f"{path} (lines {start}-{end} of {n})"]

    # Add each requested line with its line number.
    for i in range(start, end + 1):
        result.append(f"{i:>4} | {lines[i - 1]}")

    # Combine everything into a single string.
    return "\n".join(result)


def search_code(task_dir, pattern: str, max_hits: int = 30) -> str:
    """Find lines containing `pattern` (plain substring, case-sensitive) in the visible files.

    One hit per line, 'path:line: text', with text stripped and cut to 200 characters, ordered by path then
    line number. At most max_hits hit lines; if there are more, add a final line '[... N more matches]'.
    No hits gives exactly f"no matches for {pattern!r}". An empty pattern raises ToolError. Files that are
    not valid UTF-8 are skipped.
    """
        # An empty search pattern is not allowed.
    if not pattern:
        raise ToolError("search pattern must not be empty")

    hits = []

    # Search all visible files in sorted path order.
    for path in sorted(visible_files(task_dir)):

        try:
            _, text = _read_text(task_dir, path)

        except UnicodeDecodeError:
            # Skip files that are not valid UTF-8.
            continue

        # Enumerate lines starting from 1.
        for line_number, line in enumerate(
            text.splitlines(), start=1
        ):

            # Check whether the pattern occurs in the line.
            if pattern in line:

                # Remove surrounding whitespace and limit text length.
                clean_line = line.strip()[:200]

                hits.append(
                    f"{path}:{line_number}: {clean_line}"
                )

    # Handle searches with no matches.
    if not hits:
        return f"no matches for {pattern!r}"

    # Prevent negative output limits.
    max_hits = max(0, max_hits)

    # Keep only the allowed number of matches.
    result = hits[:max_hits]

    # Report how many additional matches were omitted.
    remaining = len(hits) - len(result)

    if remaining > 0:
        result.append(f"[... {remaining} more matches]")

    return "\n".join(result)


def edit_file(task_dir, path: str, old_str: str, new_str: str) -> str:
    """Replace the single occurrence of old_str in a file with new_str.

    old_str must occur exactly once; otherwise raise ToolError(f"old_str must match exactly once, found {k}
    matches") and leave the file alone (an empty old_str counts as 0 matches). For a .py file, if the result
    does not compile, restore the original and raise ToolError whose message starts with
    'edit reverted: syntax error' and contains f"line {n}", n being the line of the error (for example
    'edit reverted: syntax error at line 5: invalid syntax'). On success return f"OK: edited {path}".
    A missing file raises ToolError('no such file: {path}').
    """
        # Read the original file.
    p, original = _read_text(task_dir, path)

    # Count occurrences of old_str.
    # An empty old_str must count as zero matches.
    if old_str == "":
        k = 0
    else:
        k = original.count(old_str)

    # Reject missing or ambiguous matches.
    if k != 1:
        raise ToolError(
            f"old_str must match exactly once, found {k} matches"
        )

    # Construct the updated file content.
    updated = original.replace(old_str, new_str, 1)

    # Validate and save the updated content.
    _checked_write(p, updated)

    # Return the required success message.
    return f"OK: edited {path}"


def edit_lines(task_dir, path: str, start: int, end: int, new_text: str) -> str:
    """Replace lines start..end (1-based, inclusive) with new_text.

    new_text may hold any number of lines; '' deletes the range. end == start - 1 inserts before line
    `start` without removing anything. Valid ranges: 1 <= start <= n + 1 and start - 1 <= end <= n
    (n = number of lines); anything else raises ToolError and leaves the file alone. A trailing newline is
    added to new_text if it lacks one (unless it is ''). Same syntax check and revert as edit_file. On
    success return f"OK: replaced lines {start}-{end} of {path} ({k} new lines)", k = lines in new_text.
    """
        # Read the original file.
    p, original = _read_text(task_dir, path)

    # Split into lines while preserving newline characters.
    lines = original.splitlines(keepends=True)

    n = len(lines)

    # Validate the requested line range.
    if not (
        1 <= start <= n + 1
        and start - 1 <= end <= n
    ):
        raise ToolError(
            f"invalid line range: {start}-{end} "
            f"for a file with {n} lines"
        )

    # Add a trailing newline to nonempty replacement text.
    if new_text and not new_text.endswith("\n"):
        new_text += "\n"

    # Split the replacement into individual lines.
    new_lines = new_text.splitlines(keepends=True)

    # Preserve all lines before the edited range.
    before = "".join(lines[:start - 1])

    # Preserve all lines after the edited range.
    after = "".join(lines[end:])

    # Handle appending to a file whose last line
    # does not already end with a newline.
    if before and new_text and not before.endswith("\n"):
        before += "\n"

    # Combine unchanged and replacement content.
    updated = before + new_text + after

    # Validate Python syntax and save.
    _checked_write(p, updated)

    # Return the number of inserted or replacement lines.
    k = len(new_lines)

    return (
        f"OK: replaced lines {start}-{end} "
        f"of {path} ({k} new lines)"
    )


# ---------------------------------------------------------------------------------------------------------
# Tool specs (OpenAI function-calling format). Two are PROVIDED; the other four are YOURS (A3).
# ---------------------------------------------------------------------------------------------------------
def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


LIST_FILES_SPEC = _spec("list_files", "List every file in the repository you can see (tests are hidden).", {}, [])
RUN_TESTS_SPEC = _spec("run_tests", "Run the hidden test suite. Returns pass/fail counts and short failure "
                       "lines. Run it after every change.", {}, [])

TOOL_SPECS = [
    LIST_FILES_SPEC,

    _spec(
        "view_file",
        "Read a numbered window of an existing file. "
        "Line numbers start at 1. "
        "The default window is 60 lines and the maximum "
        "is 200 lines. Use this before editing code.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer"},
            "window": {"type": "integer"}
        },
        ["path"]
    ),

    _spec(
        "search_code",
        "Search visible repository files for a "
        "case-sensitive substring. Returns matching "
        "file paths, line numbers and text. "
        "Use this to locate functions or relevant code. "
        "Returns at most max_hits matches, default 30.",
        {
            "pattern": {"type": "string"},
            "max_hits": {"type": "integer"}
        },
        ["pattern"]
    ),

    _spec(
        "edit_file",
        "Replace an exact snippet of text in an existing file. "
        "old_str must occur exactly once. Include enough "
        "surrounding text to make the match unique. "
        "Python edits with syntax errors are rejected. "
        "Prefer small targeted changes, then run tests.",
        {
            "path": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"}
        },
        ["path", "old_str", "new_str"]
    ),

    _spec(
        "edit_lines",
        "Replace an inclusive range of lines using "
        "1-based line numbers. Use empty new_text to "
        "delete lines. Set end to start - 1 to insert "
        "before start without deleting anything. "
        "Use view_file first to obtain line numbers. "
        "Python edits with syntax errors are rejected.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer"},
            "end": {"type": "integer"},
            "new_text": {"type": "string"}
        },
        ["path", "start", "end", "new_text"]
    ),

    RUN_TESTS_SPEC,
]

TOOL_FUNCTIONS = {"list_files": list_files, "view_file": view_file, "search_code": search_code,
                  "edit_file": edit_file, "edit_lines": edit_lines, "run_tests": run_tests}


# ---------------------------------------------------------------------------------------------------------
# PROVIDED: naive tools for the A3 interface ablation (what a human-style API looks like to an LLM)
# ---------------------------------------------------------------------------------------------------------
def read_file(task_dir, path: str) -> str:
    """Return the whole file, no line numbers."""
    return _read_text(task_dir, path)[1]


def write_file(task_dir, path: str, content: str) -> str:
    """Overwrite an existing file completely. No syntax check. It never creates files: a new file such as a
    conftest.py could change how the hidden tests run."""
    p = resolve_path(task_dir, path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    p.write_text(content, encoding="utf-8")
    return f"OK: wrote {path}"


NAIVE_SPECS = [
    LIST_FILES_SPEC,
    _spec("read_file", "Read a whole file.", {"path": {"type": "string"}}, ["path"]),
    _spec("write_file", "Overwrite an existing file with new content.", {"path": {"type": "string"},
                                                               "content": {"type": "string"}}, ["path", "content"]),
    RUN_TESTS_SPEC,
]
NAIVE_FUNCTIONS = {"list_files": list_files, "read_file": read_file, "write_file": write_file,
                   "run_tests": run_tests}


# ---------------------------------------------------------------------------------------------------------
# PROVIDED: a tool box binds tools to one task directory
# ---------------------------------------------------------------------------------------------------------
class LocalToolBox:
    """Tools for one task, called in-process. `specs` go to the model; `call` runs one tool.

    call() returns the tool's string, or "ERROR: <message>" for a ToolError or bad arguments. Any other
    exception propagates: your agent loop must catch it (A1).
    """

    def __init__(self, task_dir, specs: list | None = None, functions: dict | None = None):
        self.task_dir = Path(task_dir)
        self.specs = TOOL_SPECS if specs is None else specs
        self.functions = TOOL_FUNCTIONS if functions is None else functions

    @property
    def names(self) -> list[str]:
        return [s["function"]["name"] for s in self.specs]

    def call(self, name: str, args: dict) -> str:
        fn = self.functions[name]
        try:
            return fn(self.task_dir, **args)
        except ToolError as e:
            return f"ERROR: {e}"
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"


def naive_toolbox(task_dir) -> LocalToolBox:
    return LocalToolBox(task_dir, NAIVE_SPECS, NAIVE_FUNCTIONS)
