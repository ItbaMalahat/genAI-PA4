"""Settings from the completed notebook and saved experiment_settings.json."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK_ROOT = REPO / "tasks" / "dev"
MODEL = "qwen3.5-9b"
ORIGINAL_COMMIT = "f1b18c985a89d78adc3eb439105382ff15aad543"
TASKS = ["deep_merge", "pages", "ratelimit", "resolver", "retry", "roman",
         "split", "table", "ttlcache", "units"]
REPEATS = 3
CONCURRENCY = 12
EXPERIMENTS = ["solo", "team", "solo_matched", "solo_mcp", "solo_naive_tools",
               "solo_noverify", "team_deceptive", "team_deceptive_trust",
               "team_inject_open", "team_inject_gated", "team_inject_lp"]
FAULT_TASKS = TASKS[:3]
FAULT_REPEATS = 1
AGENT_KWARGS = {"max_steps": 30}
TEAM_CFG = {}
DEADLINE_H = 11.0
N_BOOT = 10000
SEED = 42
R3_TASKS = FAULT_TASKS.copy()
R3_REPEATS = 3
R3_CONCURRENCY = 9
ARTIFACTS = REPO / "artifacts"
R3_ARTIFACTS = REPO / "evidence" / "r3"
REPRO = REPO / "runs" / "reproduction"

def grid(config):
    if config not in EXPERIMENTS:
        raise ValueError(f"Unknown configuration: {config}")
    return (FAULT_TASKS, FAULT_REPEATS) if config.startswith(
        ("team_deceptive", "team_inject")) else (TASKS, REPEATS)

def job_ids(config, tasks, repeats):
    return {f"{config}/{task}/r{rep}" for task in tasks for rep in range(repeats)}

EXPECTED_IDS = set().union(*(job_ids(c, *grid(c)) for c in EXPERIMENTS))
R3_IDS = job_ids("team", R3_TASKS, R3_REPEATS)
assert len(EXPECTED_IDS) == 195 and len(R3_IDS) == 9
