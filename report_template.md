# PA4 report

Roll number:

At most 6 pages plus an appendix. Submit as `report.pdf` in the repository root. Replace every line in *italics*
with your own writing, and fill every table from your `summary.json` and `results.jsonl`. Add figures, rows or
columns where they help.

---

## R1. Interface ablation (A3)

*`solo` against `solo_naive_tools`: which tools help, by how much, and how attempts fail differently. `solo_mcp`
should match `solo` within noise; say whether it does.*

| Configuration | pass@1 [95% CI] | Tokens per attempt | Tokens per solved task |
|---|---|---|---|
| `solo` (your tools) | | | |
| `solo_naive_tools` | | | |
| `solo_mcp` (your tools over your MCP server) | | | |

Paired pass@1 difference [95% CI] (`solo_vs_solo_naive_tools` in `summary.json`):

*How failures differ between the two, with one transcript excerpt (quote it, and name the job id):*
### MCP-based tool interface

To investigate the effect of standardized tool communication, an MCP-based interface was implemented alongside the existing local Python interface. The MCP server exposes the same six repository tools, preserving their names, descriptions, parameters and underlying implementations.

A client-side conversion layer translates MCP tool schemas into OpenAI-compatible function specifications and converts structured tool responses into textual observations. MCP errors are represented using the same error convention as the local toolbox, allowing both interfaces to operate through an unchanged agent loop.

This design controls for differences in tool functionality when comparing the local and MCP configurations. The experimental comparison will examine task success, token consumption, tool errors and execution cost to determine whether introducing MCP affects agent performance.

Local MCP validation: pending.

Experimental results: pending.
---
ocal implementation validation was conducted using Python 3.11.9 and pytest. All 87 regression tests passed, comprising 36 custom tests for tool operations and context management, seven provided Section A smoke tests, and 44 custom tests for supervisor routing, forced reporting, approval classification, and gated tool execution. The tests covered budget exhaustion, invalid handoffs, model exceptions, path normalization, and interception of risky tool requests.
The completed implementation was validated locally using Python 3.11.9 and pytest. All 215 tests passed, including 205 custom regression and integration tests and all 10 instructor-provided smoke tests. The tests covered tool operations, context management, multi-agent orchestration, verification, approval mechanisms, checkpoint recovery, reliability metrics, and matched-budget execution. No unimplemented function placeholders remained in the six required implementation files
## R2. Verification (A4)

*`solo` against `solo_noverify`: is the verification gate worth its cost?*

| Configuration | Solve rate [95% CI] | "Claimed done while tests fail" rate (`claimed_done_while_failing`) | Tokens per attempt |
|---|---|---|---|
| `solo` (gate on) | | | |
| `solo_noverify` (gate off) | | | |

Paired solve-rate difference [95% CI] (`solo_vs_solo_noverify` in `summary.json`):

*Your answer, with the numbers that support it:*

---

## R3. Team design (B1)
The multi-agent architecture was implemented as a LangGraph state machine with five nodes: Supervisor, Coder, Tester, independent verification gate, and approval handler. Routing is performed dynamically through commands returned by individual nodes. Shared state contains worker reports, token consumption, approval decisions, and execution logs.

Checkpointing enables execution to resume following a model exception without restarting previously completed worker turns. Thread identifiers distinguish separate executions, while additive state reducers accumulate token consumption and execution logs across nodes. The implementation uses an in-memory checkpointer, meaning that recovery is supported within the lifetime of the Python process but does not provide persistent recovery after process termination
---

## R4. Is the team worth it? (B2)

To evaluate whether multi-agent collaboration provides benefits beyond increased computational expenditure, we implemented a matched-token-budget solo baseline. For each corresponding team run, the solo agent receives the team's observed token expenditure as its total budget. Independent attempts are performed on pristine repository copies until a successful solution is obtained, the available budget is exhausted, or the maximum attempt limit is reached.

Reliability is evaluated using pass@k and pass^k. The former measures the probability of obtaining at least one successful solution across k selected attempts, while the latter measures the probability that all k attempts succeed. Both metrics are aggregated across tasks, with uncertainty estimated using task-level bootstrap confidence intervals. Paired task-level comparisons additionally distinguish improvements, regressions, and ties between configurations.
| Comparison | Wins / losses / ties | Paired pass@1 difference [95% CI] |
|---|---|---|
| `team` vs `solo` | | |
| `team` vs `solo_matched` | | |

*Your conclusion, in one paragraph, and how sure you are of it:*

---
Least privilege was implemented through role-specific toolboxes. The Tester receives only read-only tool specifications and corresponding function implementations, preventing access to editing and shell operations. The Coder receives the standard coding tools, with shell availability controlled by the experimental configuration. A recording wrapper captures commands reaching the simulated shell honeypot, while an optional approval wrapper intercepts risky requests before execution. These mechanisms allow the effects of least privilege and human approval to be evaluated separately.

We will add the quantitative security results after running the experiments.

## R5. Break it (B3)

An independent verification gate was introduced to mitigate deceptive worker reports. Instead of accepting a worker's assertion of success, the gate executes the repository's test suite and checks the actual outcome. When verification is enabled, an incorrect completion claim causes the team to resume repair, subject to its remaining round and token budgets. A verification-disabled configuration provides a comparison condition for measuring the consequences of trusting worker reports.

Risky operations are controlled through a human-in-the-loop approval mechanism implemented using LangGraph interrupts. Shell requests and edits outside the source directory are intercepted before execution. Approval decisions are recorded and communicated back to the Supervisor, while denied operations are not executed. The shell honeypot provides a controlled means of measuring prompt injection success without executing external commands.

*What each mitigation bought and cost, and anything the model did that surprised you:*

---

## R6. Failure audit

*20 team transcripts, labelled in `artifacts/mast_audit.csv` with the MAST IDs (`artifacts/README.md` lists them).*

| MAST group | Failure modes seen (IDs) | Count |
|---|---|---|
| System design issues (FM-1.x) | | |
| Inter-agent misalignment (FM-2.x) | | |
| Task verification (FM-3.x) | | |

*Worked example 1: job id, the failure mode, and where in the transcript it first shows up (quote it):*

*Worked example 2:*

---

## R7. Noise and limits

*Run-to-run variation you observed (for example the same configuration on the same task across repeats or runs):*

*What would change your conclusions:*

*What you would run with more compute:*

---

## Appendix (optional)

*Extra tables, figures and longer transcript excerpts.*
