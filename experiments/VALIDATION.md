# Refactor validation

- All Python files parsed and compiled successfully.
- Original notebook export preserved byte-for-byte.
- Main and R3 preview commands ran without starting a model server.
- Actual archived records validated: 195 main runs (128 solved), 9 R3 runs (7 solved), all corresponding transcripts readable.
- Recomputed main and R3 summaries matched every archived summary field (numeric tolerance 1e-10). For main analysis, the exact `pa4.experiments` and `pa4.eval` source printed in the original notebook was loaded with unused agent/tool imports stubbed; no live agent was called.
- Audit candidate selection reproduced the same 20 job IDs, leaving annotation fields blank.
- Both evidence export archives passed ZIP integrity checks. Original input file hashes were unchanged.
- Duplicate-result and missing-transcript checks rejected corrupted test copies.

Limitations: No GPU execution or full integration test against the local repository was performed. R3 execution is reconstructed from its saved design; the original launch cell is absent from the export. The historical dependency conflict remains documented. These are post-run refactored scripts, not the code claimed to have produced the original runs.
