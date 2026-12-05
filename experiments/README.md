# PA4 experiment workflow

These scripts were organized after the Kaggle experiments completed. They are not the original executed scripts. The unchanged `kaggle_experiments.py` is the historical notebook export, including repeated setup, debug, recovery and analysis cells. **Do not run that file as a script**: it contains `get_ipython()` calls, hard-coded Kaggle paths, repository deletion and expensive experiments. The notebook execution record is separately exported as `evidence/kaggle_execution.md`.

The six assessed `pa4/` modules, original result rows, transcripts and manual MAST annotations are not modified by this refactor. The recorded run commit is `f1b18c985a89d78adc3eb439105382ff15aad543`. Keep the original archives and metadata. R3's actual execution cell is absent from the exported Python; `run_r3.py` reconstructs the execution entry point using the saved design and the same `make_jobs`/`run_grid` API. It is not evidence that this new script produced the historical runs.

## Files

| File | Purpose |
|---|---|
| `config.py` | Exact recorded main and R3 grid settings |
| `common.py` | Validation, job IDs, server connection and output safety |
| `setup_environment.py` | Inspect environment and optionally run offline tests |
| `run_experiments.py` | Main grid with the final batched resume strategy |
| `resume_experiments.py` | Alias for the resumable main runner |
| `analyze_results.py` | Original main analysis formulas and `X.summarize` / `X.compare` calls |
| `run_r3.py` | Reconstructed 12-to-8 coder-step comparison |
| `analyze_r3.py` | Original R3 before/after analysis |
| `prepare_audit.py` | Select candidates only; no automatic annotation |
| `export_artifacts.py` | Validate and archive saved evidence |
| `kaggle_experiments.py` | Unchanged notebook export for provenance |

## Inspect saved results (no GPU)

Run from the repository root. Extract the original `pa4_outputs.zip` into `artifacts/`, and `pa4_r3_outputs.zip` into `evidence/r3/`. Keep the completed manual `artifacts/mast_audit.csv` separate from candidate templates.

```powershell
.\.venv311\Scripts\python.exe -m experiments.run_experiments --out artifacts
.\.venv311\Scripts\python.exe -m experiments.run_r3 --out evidence/r3
.\.venv311\Scripts\python.exe -m experiments.analyze_results
.\.venv311\Scripts\python.exe -m experiments.analyze_r3
```

The first two commands only validate and report progress. Analysis requires the repository's original `pa4` package and NumPy/pandas; install analysis dependencies if missing. Analysis writes to `runs/reproduction/analysis/` and `runs/reproduction/r3_analysis/`, never to the recorded artifacts. `prepare_audit` creates a separate blank candidate CSV, not a replacement for `mast_audit.csv`. `export_artifacts` packages selected evidence files and original transcripts; it is not the LMS submission builder and does not copy scratch task directories, audit duplicates or server logs.

## Reproduction (optional; not needed for submission)

The historical setup used Kaggle with two Tesla T4 GPUs, Qwen3.5-9B and the following sequential installs:

```bash
python -m pip install vllm==0.33.0
python -m pip install openai==3.51.0 mcp==1.30.0 langgraph==1.2.22 langchain-core==1.8.0 pytest
```

These are historical pins, not a verified compatible lockfile: the notebook encountered vLLM/MCP dependency conflicts and MCP import failures. Inspect `artifacts/environment.json` and `artifacts/pip_freeze.txt`, check the server and MCP imports, and run the offline tests before a new GPU run. The environment script deliberately does not install packages automatically. The original notebook includes the recovery commands. Do not use the Windows local venv to install vLLM for Kaggle GPU reproduction.

From a compatible Linux GPU environment, with the correct implementation and tasks available:

```bash
python -m experiments.setup_environment --tests
python -m experiments.run_experiments --execute
python -m experiments.resume_experiments --execute
python -m experiments.run_r3 --baseline runs/reproduction/main --execute
```

Execution is opt-in, uses a separate `runs/reproduction/` tree, skips completed IDs, and preserves historical error records. Do not launch concurrent runners against the same directory. The 11-hour deadline is checked between batches, not a hard interruption of in-flight jobs. Use a new `--out` directory when the commit or settings change. No model server is started for preview or analysis. New runs are stochastic and need not reproduce identical outcomes.

## Analysis and submission

The main analysis retains the notebook's 10,000 task-bootstrap samples with seed 42 for per-configuration metrics, and the original `X.compare` defaults for paired comparisons. R3 uses the recorded nine baseline and nine modified runs. For LMS, use the provided `make_submission.py 26030017`, not this directory's evidence export. Keep the GitHub repository private and review the historical notebook export and execution logs for credentials before committing.
