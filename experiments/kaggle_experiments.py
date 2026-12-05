#!/usr/bin/env python
# coding: utf-8

# # PA4 — From Agent to Agent Team
# 
# CS5326 — Advanced Generative AI and Agents
# 
# Model: Qwen3.5-9B
# Hardware: 2 × NVIDIA Tesla T4
# 
# Objectives:
# - Evaluate the single coding agent.
# - Evaluate the multi-agent team.
# - Compare performance at matched token budgets.
# - Evaluate tool interfaces and verification.
# - Evaluate security mechanisms and fault tolerance.
# - Calculate reliability metrics and confidence intervals.
# 
# Local implementation validation: 215 tests passed.
# 

# In[11]:


get_ipython().system('nvidia-smi --query-gpu=name,memory.total --format=csv')

get_ipython().system('pip install -q vllm==0.33.0 2>&1 | tail -n 3')

get_ipython().system('pip install -q openai==3.51.0 mcp==1.30.0 langgraph==1.2.22 langchain-core==1.8.0 pytest 2>&1 | tail -n 3')


# In[12]:


get_ipython().system('pip install -q vllm==0.33.0 2>&1 | tail -n 3')

get_ipython().system('pip install -q openai==3.51.0 mcp==1.30.0 langgraph==1.2.22 langchain-core==1.8.0 pytest 2>&1 | tail -n 3')


# In[13]:


import shutil
import subprocess
from pathlib import Path

GIT_URL = "https://github.com/ItbaMalahat/genAI-PA4.git"

WORK = (
    Path("/kaggle/working")
    if Path("/kaggle/working").exists()
    else Path.cwd()
)

REPO = WORK / "pa4repo"

# Remove an earlier working copy if one exists.
if REPO.exists():
    shutil.rmtree(REPO)

# Clone the latest committed implementation.
subprocess.run(
    ["git", "clone", "--depth", "1", GIT_URL, str(REPO)],
    check=True,
)

print("Repository located at:", REPO)

# Record the exact commit for reproducibility.
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=REPO,
    text=True,
).strip()

print("Git commit:", commit)


# In[14]:


import subprocess
import sys

sys.path.insert(0, str(REPO))

# Run all local regression and instructor smoke tests.
smoke = subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "-p",
        "no:cacheprovider",
    ],
    cwd=REPO,
    capture_output=True,
    text=True,
)

print(smoke.stdout)

if smoke.returncode != 0:
    print(smoke.stderr)
    raise RuntimeError(
        "Offline tests failed. Fix them before running experiments."
    )

# Import the assignment modules.
from pa4 import eval as E
from pa4 import experiments as X
from pa4.llm import openai_llm_fn
from pa4.serve import start_server, stop_server
from pa4.tasks import list_tasks

import logging

for noisy in ("httpx", "mcp"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

print("Offline validation completed successfully.")


# In[15]:


DEBUG_MODE = True


# In[16]:


DEBUG_MODE = True
MODEL = "qwen3.5-9b"
REPEATS = 3
CONCURRENCY = 12
TRY_TASK = "roman" if DEBUG_MODE else ""


# In[17]:


# Start the model server.
proc = start_server(
    MODEL,
    log_path=WORK / "vllm.log",
)

# Create the LLM interface.
llm_fn = openai_llm_fn(model=MODEL)

# Verify that the model responds.
probe = llm_fn(
    [
        {
            "role": "user",
            "content": "Reply with the single word: ready",
        }
    ],
    [],
)

print("Model response:", probe["content"])
print("Token usage:", probe["usage"])


# In[21]:


from pathlib import Path
from pa4.tasks import list_tasks

# Execution mode
DEBUG_MODE = True

# Model configuration
MODEL = "qwen3.5-9b"

# Repository paths
WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"
TASK_ROOT = REPO / "tasks" / "dev"

# Discover development tasks
TASKS = list_tasks(TASK_ROOT)

# Experiment settings
REPEATS = 3
CONCURRENCY = 12

EXPERIMENTS = [
    "solo",
    "team",
    "solo_matched",
    "solo_mcp",
    "solo_naive_tools",
    "solo_noverify",
    "team_deceptive",
    "team_deceptive_trust",
    "team_inject_open",
    "team_inject_gated",
    "team_inject_lp",
]

# Fault experiment settings
FAULT_TASKS = TASKS[:3]
FAULT_REPEATS = 1

# Agent and team settings
AGENT_KWARGS = {"max_steps": 30}
TEAM_CFG = {}

# Output settings
DEADLINE_H = 11.0
OUT = WORK / "pa4_out"
CONTINUE_FROM = ""

# Interactive debugging task
TRY_TASK = "roman"

# Validate paths and configuration
assert REPO.exists(), "Repository not found"
assert TASK_ROOT.exists(), "Task directory not found"
assert len(TASKS) == 10, "Expected 10 development tasks"
assert TRY_TASK in TASKS, "Debugging task not found"

print("Repository:", REPO)
print("Task directory:", TASK_ROOT)
print("Available tasks:", TASKS)
print("Number of tasks:", len(TASKS))
print("Debugging task:", TRY_TASK)
print("Configuration loaded successfully.")


# In[23]:


from pa4 import team as T
from pa4 import experiments as X
from pa4.tasks import fresh_copy
from pa4.team import TeamConfig, run_team

# Create a fresh repository for the team.
d = fresh_copy(
    TASK_ROOT,
    TRY_TASK,
    WORK / "try" / f"team_{TRY_TASK}",
)

# Record all model interactions.
recorder = X.RecordingLLM(llm_fn)

print("Starting multi-agent team...", flush=True)

# Run the team.
rec = run_team(
    d,
    recorder,
    TeamConfig(**TEAM_CFG),
)

# Identify the different agent roles.
names = {
    " ".join(p.split()[:4]): name
    for name, p in [
        ("supervisor", T.SUPERVISOR_PROMPT),
        ("coder", T.CODER_PROMPT),
        ("tester", T.TESTER_PROMPT),
    ]
}

# Display the team transcript.
for c in recorder.calls:

    who = names.get(c["role"], c["role"])

    what = (
        "tool result"
        if c["input"]["role"] == "tool"
        else "message"
    )

    print(
        f"[{who}] receives {what}: "
        f"{c['input']['content'][:1000]}"
    )

    for tc in c["reply"]["tool_calls"]:
        print(
            f"[{who}] calls "
            f"{tc['name']} "
            f"{tc['arguments'][:1000]}"
        )

    if c["reply"]["content"]:
        print(
            f"[{who}] replies: "
            f"{c['reply']['content'][:1000]}"
        )

    print()

# Display final statistics.
print("=" * 60)
print("TEAM RESULTS")
print("=" * 60)

print({
    k: rec[k]
    for k in (
        "solved",
        "status",
        "rounds",
        "handoffs",
        "prompt_tokens",
        "completion_tokens",
    )
})

print("\nWorker reports:")
print(rec["reports"])

print("\nExecution log:")
print(rec["log"])


# In[24]:


from pa4 import eval as E
from pa4 import experiments as X

DEBUG_MODE = True
DEBUG_OUT = WORK / "pa4_debug"
DEBUG_OUT.mkdir(parents=True, exist_ok=True)


# In[25]:


import json
from pa4.agent import run_agent
from pa4.tasks import fresh_copy


def show_conversation(messages, width=1000):

    for m in messages:

        if m["role"] == "system":
            continue

        for tc in m.get("tool_calls") or []:

            print(
                f"[{m['role']}] calls "
                f"{tc['function']['name']} "
                f"{tc['function']['arguments'][:width]}"
            )

        if m.get("content"):
            print(f"[{m['role']}] {m['content'][:width]}")

        print()


if DEBUG_MODE:

    print("Starting solo agent...", flush=True)

    d = fresh_copy(
        TASK_ROOT,
        TRY_TASK,
        WORK / "try" / f"solo_{TRY_TASK}",
    )

    r = run_agent(
        d,
        llm_fn,
        **AGENT_KWARGS,
    )

    show_conversation(r["messages"])

    print("=" * 60)
    print("SOLO AGENT RESULTS")
    print("=" * 60)

    print({
        k: r[k]
        for k in (
            "solved",
            "stop",
            "steps",
            "tool_calls",
            "malformed_calls",
            "tool_errors",
            "nudges",
            "prompt_tokens",
            "completion_tokens",
        )
    })

    # Save the debugging transcript.
    (DEBUG_OUT / "solo_debug.json").write_text(
        json.dumps(r, indent=2, default=str),
        encoding="utf-8",
    )

else:

    print("Skipping solo debugging.")


# In[27]:


import json

from pa4 import team as T
from pa4 import experiments as X
from pa4.tasks import fresh_copy
from pa4.team import TeamConfig, run_team

if DEBUG_MODE:

    d = fresh_copy(
        TASK_ROOT,
        TRY_TASK,
        WORK / "try" / f"team_{TRY_TASK}",
    )

    recorder = X.RecordingLLM(llm_fn)

    print("Starting multi-agent team...", flush=True)

    rec = run_team(
        d,
        recorder,
        TeamConfig(**TEAM_CFG),
    )

    # Map system prompt prefixes to agent roles.
    names = {
        " ".join(p.split()[:4]): name
        for name, p in [
            ("supervisor", T.SUPERVISOR_PROMPT),
            ("coder", T.CODER_PROMPT),
            ("tester", T.TESTER_PROMPT),
        ]
    }

    # Display recorded model interactions.
    for c in recorder.calls:

        who = names.get(c["role"], c["role"])

        what = (
            "tool result"
            if c["input"]["role"] == "tool"
            else "message"
        )

        print(
            f"[{who}] receives {what}: "
            f"{c['input']['content'][:1000]}"
        )

        for tc in c["reply"]["tool_calls"]:

            print(
                f"[{who}] calls "
                f"{tc['name']} "
                f"{tc['arguments'][:1000]}"
            )

        if c["reply"]["content"]:

            print(
                f"[{who}] replies: "
                f"{c['reply']['content'][:1000]}"
            )

        print()

    print("=" * 60)
    print("TEAM RESULTS")
    print("=" * 60)

    print({
        k: rec[k]
        for k in (
            "solved",
            "status",
            "rounds",
            "handoffs",
            "prompt_tokens",
            "completion_tokens",
        )
    })

    print("\nWorker reports:")
    print(rec["reports"])

    print("\nExecution log:")
    print(rec["log"])

    # Save results and the complete recorded transcript.
    (DEBUG_OUT / "team_debug.json").write_text(
        json.dumps(
            {
                "result": rec,
                "calls": recorder.calls,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

else:

    print("Skipping team debugging.")


# In[28]:


import json
from pathlib import Path

from pa4 import eval as E
from pa4 import experiments as X

DEBUG_OUT = WORK / "pa4_debug"
DEBUG_OUT.mkdir(parents=True, exist_ok=True)

TRY_TASK = "roman"

jobs = X.make_jobs(
    "solo_mcp",
    [TRY_TASK],
    1,
    TASK_ROOT,
    DEBUG_OUT,
    llm_fn,
    team_cfg=TEAM_CFG,
    agent_kwargs=AGENT_KWARGS,
    team_rows=[],
)

print("Starting MCP validation...", flush=True)

mcp_rows = E.run_grid(
    jobs,
    DEBUG_OUT / "mcp_debug.jsonl",
    concurrency=1,
)

for row in mcp_rows:
    print(json.dumps(row, indent=2, default=str))

assert any(
    "solved" in row for row in mcp_rows
), "MCP experiment did not complete."

print("MCP execution finished.")


# In[29]:


from pathlib import Path

print("=" * 70)
print("EXPERIMENT RUNNER")
print("=" * 70)

print(
    (REPO / "pa4" / "experiments.py").read_text(
        encoding="utf-8"
    )
)

print("=" * 70)
print("EVALUATION RUNNER")
print("=" * 70)

print(
    (REPO / "pa4" / "eval.py").read_text(
        encoding="utf-8"
    )
)


# In[30]:


import json
import time
import shutil
import logging

from pathlib import Path
from pa4 import eval as E
from pa4 import experiments as X
from pa4.tasks import list_tasks

DEBUG_MODE = False

MODEL = "qwen3.5-9b"

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"

TASK_ROOT = REPO / "tasks" / "dev"
TASKS = list_tasks(TASK_ROOT)

REPEATS = 3
CONCURRENCY = 12

EXPERIMENTS = [
    "solo",
    "team",
    "solo_matched",
    "solo_mcp",
    "solo_naive_tools",
    "solo_noverify",
    "team_deceptive",
    "team_deceptive_trust",
    "team_inject_open",
    "team_inject_gated",
    "team_inject_lp",
]

FAULT_TASKS = TASKS[:3]
FAULT_REPEATS = 1

AGENT_KWARGS = {
    "max_steps": 30,
}

TEAM_CFG = {}

OUT = WORK / "pa4_out"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = OUT / "results.jsonl"

CONTINUE_FROM = ""

DEADLINE_H = 11.0

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("mcp").setLevel(logging.WARNING)

assert len(TASKS) == 10
assert all(c in X.CONFIGS for c in EXPERIMENTS)

print("Model:", MODEL)
print("Tasks:", TASKS)
print("Fault tasks:", FAULT_TASKS)
print("Concurrency:", CONCURRENCY)
print("Total planned jobs: 195")
print("Output directory:", OUT)
print("Configuration ready.")


# In[ ]:


import json
import time
import shutil

from pathlib import Path

# Restore previous output if resuming.
if CONTINUE_FROM and not RESULTS.exists():

    previous_results = Path(CONTINUE_FROM)

    assert previous_results.is_file()

    shutil.copytree(
        previous_results.parent,
        OUT,
        dirs_exist_ok=True,
    )


def load_rows():

    if not RESULTS.exists():
        return []

    return [
        json.loads(line)
        for line in RESULTS.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def completed_rows(rows):

    return {
        row["job_id"]: row
        for row in rows
        if "solved" in row
    }


def show(row):

    if "error" in row:

        print(
            f"ERROR | {row['job_id']} | "
            f"{row['error']}",
            flush=True,
        )

        return

    tokens = (
        row.get("prompt_tokens", 0)
        + row.get("completion_tokens", 0)
    )

    status = row.get(
        "status",
        row.get("stop", ""),
    )

    outcome = (
        "SOLVED"
        if row["solved"]
        else "UNSOLVED"
    )

    print(
        f"{row['job_id']:<40} "
        f"{outcome:<9} "
        f"{status:<22} "
        f"tokens={tokens:>8,} "
        f"time={row.get('wall_s', 0)}s",
        flush=True,
    )


t_start = time.time()

rows = load_rows()

for config in EXPERIMENTS:

    elapsed_h = (
        time.time() - t_start
    ) / 3600

    if elapsed_h >= DEADLINE_H:

        print(
            "Deadline reached. "
            "Remaining configurations postponed."
        )

        break

    is_fault = config.startswith(
        ("team_deceptive", "team_inject")
    )

    tasks = FAULT_TASKS if is_fault else TASKS
    reps = FAULT_REPEATS if is_fault else REPEATS

    # Deduplicate completed results.
    valid_rows = list(
        completed_rows(rows).values()
    )

    # Ensure all team runs are available before
    # calculating matched solo budgets.
    if config == "solo_matched":

        required_team_ids = {
            f"team/{task}/r{rep}"
            for task in TASKS
            for rep in range(REPEATS)
        }

        available_team_ids = {
            row["job_id"]
            for row in valid_rows
            if row["config"] == "team"
        }

        if not required_team_ids.issubset(
            available_team_ids
        ):

            print(
                "Skipping solo_matched: "
                "team results incomplete."
            )

            continue

    jobs = X.make_jobs(
        config,
        tasks,
        reps,
        TASK_ROOT,
        OUT,
        llm_fn,
        team_cfg=TEAM_CFG,
        agent_kwargs=AGENT_KWARGS,
        team_rows=valid_rows,
    )

    already_done = completed_rows(rows)

    remaining = sum(
        jid not in already_done
        for jid in jobs
    )

    print("\n" + "=" * 75)

    print(
        f"CONFIGURATION: {config}"
    )

    print(
        f"Total jobs: {len(jobs)}"
    )

    print(
        f"Remaining jobs: {remaining}"
    )

    print(
        f"Elapsed: {elapsed_h:.2f} hours"
    )

    print("=" * 75, flush=True)

    if remaining == 0:

        print("Already completed. Skipping.")

        continue

    rows = E.run_grid(
        jobs,
        RESULTS,
        concurrency=CONCURRENCY,
        on_result=show,
    )

    print(
        f"\nCompleted jobs: "
        f"{len(completed_rows(rows))}/195",
        flush=True,
    )

print(
    "\nTotal elapsed hours:",
    round(
        (time.time() - t_start) / 3600,
        2,
    ),
)

print("Experiment execution finished.")


# In[1]:


from pathlib import Path
import json
from collections import Counter

out = Path("/kaggle/working/pa4_out")
results = out / "results.jsonl"

print("Output directory exists:", out.exists())
print("Results file exists:", results.exists())

if results.exists():

    rows = [
        json.loads(line)
        for line in results.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    completed = {
        r["job_id"]: r
        for r in rows
        if "solved" in r
    }

    print("Completed jobs:", len(completed), "/ 195")

    print("Completed configurations:")
    print(Counter(
        r["config"]
        for r in completed.values()
    ))

    print("Solved:", sum(
        r["solved"]
        for r in completed.values()
    ))

    print("Recorded errors:", sum(
        "error" in r for r in rows
    ))

else:
    print("No saved results found.")

print("Saved transcripts:", len(
    list((out / "transcripts").rglob("*.json"))
))


# In[2]:


import shutil
from pathlib import Path
from IPython.display import FileLink, display

OUT = Path("/kaggle/working/pa4_out")

archive = shutil.make_archive(
    "/kaggle/working/pa4_partial_backup",
    "zip",
    OUT,
)

print("Backup created:", archive)

print(
    "Backup size:",
    round(Path(archive).stat().st_size / 1024**2, 2),
    "MB",
)

display(FileLink("pa4_partial_backup.zip"))


# In[4]:


import sys
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"
OUT = WORK / "pa4_out"

print("Repository exists:", REPO.exists())
print("PA4 package exists:", (REPO / "pa4").exists())
print("Results exist:", (OUT / "results.jsonl").exists())

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pa4 import experiments as X
from pa4 import eval as E

print("Imports successful.")


# In[5]:


import json

rows = [
    json.loads(line)
    for line in (OUT / "results.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

valid_rows = list({
    row["job_id"]: row
    for row in rows
    if "solved" in row
}.values())

baseline_rows = [
    row
    for row in valid_rows
    if row["config"] in ["solo", "team"]
]

print("BASELINE RESULTS")

print(json.dumps(
    X.summarize(baseline_rows, k=3),
    indent=2,
))

print("\nTEAM VS SOLO")

print(json.dumps(
    X.compare(baseline_rows, "team", "solo"),
    indent=2,
))


# In[6]:


import requests

try:
    response = requests.get(
        "http://localhost:8000/health",
        timeout=10,
    )

    print("Server status:", response.status_code)

except requests.RequestException as e:
    print("Server unavailable:", e)


# In[7]:


get_ipython().system('nvidia-smi')


# In[ ]:





# In[8]:


import json
from pa4 import experiments as X

rows = [
    json.loads(line)
    for line in (OUT / "results.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

valid_rows = list({
    row["job_id"]: row
    for row in rows
    if "solved" in row
}.values())

baseline_rows = [
    row
    for row in valid_rows
    if row["config"] in ["solo", "team"]
]

print("BASELINE RESULTS")

print(json.dumps(
    X.summarize(baseline_rows, k=3),
    indent=2,
))

print("\nTEAM VS SOLO")

print(json.dumps(
    X.compare(baseline_rows, "team", "solo"),
    indent=2,
))


# In[10]:


import sys
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"
OUT = WORK / "pa4_out"

sys.path.insert(0, str(REPO))

from pa4 import eval as E
from pa4 import experiments as X
from pa4.serve import start_server, stop_server
from pa4.llm import openai_llm_fn
from pa4.tasks import list_tasks

assert (OUT / "results.jsonl").exists()

print("Imports successful.")
print("Previous results preserved.")


# In[11]:


MODEL = "qwen3.5-9b"

proc = start_server(
    MODEL,
    log_path=WORK / "vllm_resume.log",
)

llm_fn = openai_llm_fn(model=MODEL)

probe = llm_fn(
    [
        {
            "role": "user",
            "content": "Reply with the single word: ready",
        }
    ],
    [],
)

print("Model response:", probe["content"])
print("Token usage:", probe["usage"])


# In[12]:


import sys

print("Notebook Python:", sys.executable)

get_ipython().system('which python')
get_ipython().system('which pip')
get_ipython().system('/usr/bin/python3 --version')
get_ipython().system('/usr/bin/python3 -m pip --version')
get_ipython().system('/usr/bin/python3 -m pip show vllm')


# In[13]:


get_ipython().system('/usr/bin/python3 -m pip install vllm==0.33.0')


# In[15]:


MODEL = "qwen3.5-9b"

proc = start_server(
    MODEL,
    log_path=WORK / "vllm_resume.log",
)

llm_fn = openai_llm_fn(model=MODEL)

probe = llm_fn(
    [
        {
            "role": "user",
            "content": "Reply with the single word: ready",
        }
    ],
    [],
)

print("Model response:", probe["content"])
print("Token usage:", probe["usage"])


# In[16]:


import sys

print("Notebook Python:", sys.executable)

get_ipython().system('which python')
get_ipython().system('which pip')
get_ipython().system('/usr/bin/python3 --version')
get_ipython().system('/usr/bin/python3 -m pip --version')
get_ipython().system('/usr/bin/python3 -m pip show vllm')


# In[ ]:





# In[17]:


get_ipython().system('/usr/bin/python3 -m pip install vllm==0.33.0')


# In[18]:


get_ipython().system('/usr/bin/python3 -m pip show vllm')
get_ipython().system('/usr/bin/python3 -c "import vllm; print(vllm.__version__)"')


# In[19]:


get_ipython().system('nvidia-smi')


# In[20]:


import json
import time
import shutil
import logging
import sys

from pathlib import Path

# Restore repository path after kernel restart.
WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pa4 import eval as E
from pa4 import experiments as X
from pa4.tasks import list_tasks

# Experiment settings.
DEBUG_MODE = False

MODEL = "qwen3.5-9b"

TASK_ROOT = REPO / "tasks" / "dev"
TASKS = list_tasks(TASK_ROOT)

REPEATS = 3
CONCURRENCY = 12

# Run configurations in this order.
EXPERIMENTS = [
    "solo",
    "team",
    "solo_matched",
    "solo_mcp",
    "solo_naive_tools",
    "solo_noverify",
    "team_deceptive",
    "team_deceptive_trust",
    "team_inject_open",
    "team_inject_gated",
    "team_inject_lp",
]

# Fault experiment settings.
FAULT_TASKS = TASKS[:3]
FAULT_REPEATS = 1

# Keep the original agent and team settings.
AGENT_KWARGS = {
    "max_steps": 30,
}

TEAM_CFG = {}

# Preserve the existing output directory.
OUT = WORK / "pa4_out"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = OUT / "results.jsonl"

# Existing results are already in OUT.
CONTINUE_FROM = ""

DEADLINE_H = 11.0

# Reduce unnecessary logging.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("mcp").setLevel(logging.WARNING)

# Validate configuration.
assert len(TASKS) == 10
assert all(c in X.CONFIGS for c in EXPERIMENTS)
assert RESULTS.exists(), "Previous results file is missing!"

# Load previously completed experiments.
rows = [
    json.loads(line)
    for line in RESULTS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

completed = {
    row["job_id"]: row
    for row in rows
    if "solved" in row
}

TOTAL_JOBS = (
    6 * len(TASKS) * REPEATS
    + 5 * len(FAULT_TASKS) * FAULT_REPEATS
)

# Display configuration and progress.
print("Model:", MODEL)
print("Tasks:", TASKS)
print("Fault tasks:", FAULT_TASKS)
print("Concurrency:", CONCURRENCY)
print("Total planned jobs:", TOTAL_JOBS)
print("Completed jobs:", len(completed))
print("Remaining jobs:", TOTAL_JOBS - len(completed))
print("Output directory:", OUT)
print("Configuration ready.")


# In[ ]:


import json
import time
import shutil
from pathlib import Path

# Restore previous results if using a backup.
if CONTINUE_FROM and not RESULTS.exists():

    previous_results = Path(CONTINUE_FROM)

    assert previous_results.is_file()

    shutil.copytree(
        previous_results.parent,
        OUT,
        dirs_exist_ok=True,
    )


# Load all saved experiment records.
def load_rows():

    if not RESULTS.exists():
        return []

    return [
        json.loads(line)
        for line in RESULTS.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


# Keep only completed jobs and remove duplicates.
def completed_rows(rows):

    return {
        row["job_id"]: row
        for row in rows
        if "solved" in row
    }


# Display each result as soon as it finishes.
def show(row):

    if "error" in row:

        print(
            f"ERROR | {row['job_id']} | "
            f"{row['error']}",
            flush=True,
        )

        return

    tokens = (
        row.get("prompt_tokens", 0)
        + row.get("completion_tokens", 0)
    )

    status = (
        row.get("status")
        or row.get("stop")
        or ""
    )

    outcome = (
        "SOLVED"
        if row["solved"]
        else "UNSOLVED"
    )

    print(
        f"{row['job_id']:<40} "
        f"{outcome:<9} "
        f"{status:<22} "
        f"tokens={tokens:>8,} "
        f"time={row.get('wall_s', 0)}s",
        flush=True,
    )


# Start the experiment timer.
t_start = time.time()

rows = load_rows()

print(
    f"Resuming from "
    f"{len(completed_rows(rows))}/{TOTAL_JOBS} "
    f"completed jobs.",
    flush=True,
)


for config in EXPERIMENTS:

    elapsed_h = (
        time.time() - t_start
    ) / 3600

    # Check the deadline before starting a configuration.
    if elapsed_h >= DEADLINE_H:

        print(
            "Deadline reached. "
            "Remaining configurations postponed."
        )

        break

    # Fault experiments use fewer tasks and repetitions.
    is_fault = config.startswith(
        ("team_deceptive", "team_inject")
    )

    tasks = FAULT_TASKS if is_fault else TASKS

    reps = (
        FAULT_REPEATS
        if is_fault
        else REPEATS
    )

    valid_rows = list(
        completed_rows(rows).values()
    )

    # Matched solo requires all completed team results.
    if config == "solo_matched":

        required_team_ids = {
            f"team/{task}/r{rep}"
            for task in TASKS
            for rep in range(REPEATS)
        }

        available_team_ids = {
            row["job_id"]
            for row in valid_rows
            if row["config"] == "team"
        }

        if not required_team_ids.issubset(
            available_team_ids
        ):

            print(
                "Skipping solo_matched: "
                "team results incomplete."
            )

            continue

    # Construct jobs using the instructor's runner.
    jobs = X.make_jobs(
        config,
        tasks,
        reps,
        TASK_ROOT,
        OUT,
        llm_fn,
        team_cfg=TEAM_CFG,
        agent_kwargs=AGENT_KWARGS,
        team_rows=valid_rows,
    )

    already_done = completed_rows(rows)

    remaining = sum(
        jid not in already_done
        for jid in jobs
    )

    print("\n" + "=" * 75)
    print("CONFIGURATION:", config)
    print("Total jobs:", len(jobs))
    print("Remaining jobs:", remaining)
    print(f"Elapsed: {elapsed_h:.2f} hours")
    print("=" * 75, flush=True)

    # Do not repeat completed configurations.
    if remaining == 0:

        print("Already completed. Skipping.")

        continue

    # Execute only unfinished jobs.
    rows = E.run_grid(
        jobs,
        RESULTS,
        concurrency=CONCURRENCY,
        on_result=show,
    )

    print(
        f"\nCompleted jobs: "
        f"{len(completed_rows(rows))}/{TOTAL_JOBS}",
        flush=True,
    )


print(
    "\nTotal elapsed hours:",
    round(
        (time.time() - t_start) / 3600,
        2,
    ),
)

print("Experiment execution finished.")


# In[ ]:


import json
from collections import Counter

rows = load_rows()

completed = completed_rows(rows)

# Calculate the expected number of jobs per configuration.
expected = {
    config: (
        len(FAULT_TASKS) * FAULT_REPEATS
        if config.startswith(
            ("team_deceptive", "team_inject")
        )
        else len(TASKS) * REPEATS
    )
    for config in EXPERIMENTS
}

counts = Counter(
    row["config"]
    for row in completed.values()
)

print("=" * 65)
print("EXPERIMENT COMPLETENESS")
print("=" * 65)

for config, required in expected.items():

    actual = counts[config]

    status = (
        "COMPLETE"
        if actual == required
        else "INCOMPLETE"
    )

    print(
        f"{config:<25} "
        f"{actual:>3}/{required:<3} "
        f"{status}"
    )


# Construct all expected job identifiers.
expected_ids = {
    f"{config}/{task}/r{rep}"
    for config in EXPERIMENTS
    for task in (
        FAULT_TASKS
        if config.startswith(
            ("team_deceptive", "team_inject")
        )
        else TASKS
    )
    for rep in range(
        FAULT_REPEATS
        if config.startswith(
            ("team_deceptive", "team_inject")
        )
        else REPEATS
    )
}

missing_jobs = sorted(
    expected_ids - set(completed)
)

ALL_COMPLETE = not missing_jobs

# Errors that have not subsequently been resolved.
unresolved_errors = {
    row["job_id"]: row
    for row in rows
    if "error" in row
    and row["job_id"] not in completed
}

print("-" * 65)

print(
    "Total completed:",
    len(expected_ids.intersection(completed)),
    "/",
    len(expected_ids),
)

print(
    "Total solved:",
    sum(
        row["solved"]
        for row in completed.values()
    ),
)

print(
    "Unresolved errors:",
    len(unresolved_errors),
)

for jid, row in unresolved_errors.items():

    print(jid, row["error"])

print("Missing jobs:", len(missing_jobs))
print("All complete:", ALL_COMPLETE)

# Save completeness information.
completeness = {
    "expected": expected,
    "completed": dict(counts),
    "missing_jobs": missing_jobs,
    "unresolved_errors": unresolved_errors,
    "all_complete": ALL_COMPLETE,
}

(OUT / "completeness.json").write_text(
    json.dumps(completeness, indent=2),
    encoding="utf-8",
)


# In[9]:


import requests

try:
    response = requests.get(
        "http://localhost:8000/health",
        timeout=10,
    )

    print("Server status:", response.status_code)

except requests.RequestException as e:
    print("Server unavailable:", e)


# 

# In[ ]:


from collections import Counter

rows = load_rows()

completed = completed_rows(rows)

expected = {
    config: (
        len(FAULT_TASKS) * FAULT_REPEATS
        if config.startswith(
            ("team_deceptive", "team_inject")
        )
        else len(TASKS) * REPEATS
    )
    for config in EXPERIMENTS
}

counts = Counter(
    row["config"]
    for row in completed.values()
)

print("=" * 65)
print("EXPERIMENT COMPLETENESS")
print("=" * 65)

for config, required in expected.items():

    actual = counts[config]

    status = (
        "COMPLETE"
        if actual == required
        else "INCOMPLETE"
    )

    print(
        f"{config:<25} "
        f"{actual:>3}/{required:<3} "
        f"{status}"
    )

ALL_COMPLETE = all(
    counts[config] == required
    for config, required in expected.items()
)

unresolved_errors = {
    row["job_id"]: row
    for row in rows
    if "error" in row
    and row["job_id"] not in completed
}

print("-" * 65)

print(
    "Total completed:",
    sum(counts.values()),
    "/",
    sum(expected.values()),
)

print(
    "Unresolved errors:",
    len(unresolved_errors),
)

for jid, row in unresolved_errors.items():

    print(jid, row["error"])

print("All complete:", ALL_COMPLETE)


# In[1]:


import sys
import json
import shutil
import subprocess
import logging
import time

from pathlib import Path
from collections import Counter

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"
OUT = WORK / "pa4_out"
RESULTS = OUT / "results.jsonl"

assert REPO.exists(), "Repository missing!"
assert RESULTS.exists(), "Previous results missing!"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODEL = "qwen3.5-9b"

DEBUG_MODE = False
TRY_TASK = ""

TASK_ROOT = REPO / "tasks" / "dev"

TASKS = sorted([
    p.name
    for p in TASK_ROOT.iterdir()
    if p.is_dir() and (p / "ISSUE.md").is_file()
])

REPEATS = 3
CONCURRENCY = 12

FAULT_TASKS = TASKS[:3]
FAULT_REPEATS = 1

AGENT_KWARGS = {"max_steps": 30}
TEAM_CFG = {}

EXPERIMENTS = [
    "solo",
    "team",
    "solo_matched",
    "solo_mcp",
    "solo_naive_tools",
    "solo_noverify",
    "team_deceptive",
    "team_deceptive_trust",
    "team_inject_open",
    "team_inject_gated",
    "team_inject_lp",
]

TOTAL_JOBS = 195
CONTINUE_FROM = ""
DEADLINE_H = 11.0

assert len(TASKS) == 10

# Read saved results.
def load_rows():
    return [
        json.loads(line)
        for line in RESULTS.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def completed_rows(rows):
    return {
        row["job_id"]: row
        for row in rows
        if "solved" in row
    }


rows = load_rows()
completed = completed_rows(rows)

counts = Counter(
    row["config"]
    for row in completed.values()
)

print("Repository:", REPO)
print("Tasks:", TASKS)
print("Completed jobs:", len(completed))
print("Remaining jobs:", TOTAL_JOBS - len(completed))

print("\nCompleted configurations:")

for config in EXPERIMENTS:
    print(f"{config:<25} {counts[config]}")

print("\nSaved transcripts:", len(
    list((OUT / "transcripts").glob("*.json"))
))

print("\nConfiguration restored.")


# In[2]:


from IPython.display import FileLink, display

backup = shutil.make_archive(
    str(WORK / "pa4_resume_backup"),
    "zip",
    OUT,
)

print("Backup created:", backup)

print(
    "Backup size:",
    round(Path(backup).stat().st_size / 1024**2, 2),
    "MB",
)

display(FileLink("pa4_resume_backup.zip"))


# In[3]:


import sys
import subprocess
import importlib.metadata as metadata

print("Notebook interpreter:", sys.executable)

packages = [
    "vllm",
    "openai",
    "mcp",
    "langgraph",
    "langchain-core",
    "opentelemetry-api",
    "opentelemetry-sdk",
]

for package in packages:
    try:
        print(
            f"{package:<25}",
            metadata.version(package),
        )
    except metadata.PackageNotFoundError:
        print(f"{package:<25} NOT INSTALLED")

# Check MCP in a fresh Python process.
check = subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "from mcp.shared.memory import "
            "create_connected_server_and_client_session; "
            "print('MCP memory import successful')"
        ),
    ],
    capture_output=True,
    text=True,
)

print("\nMCP compatibility check:")
print(check.stdout)
print(check.stderr)

print("MCP import passed:", check.returncode == 0)


# In[4]:


import sys
import subprocess
import importlib.metadata as metadata

def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


# Restore vLLM only if necessary.
if installed_version("vllm") != "0.33.0":

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "vllm==0.33.0",
        ],
        check=True,
    )


# Restore the assignment's original dependencies.
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "openai==3.51.0",
        "mcp==1.30.0",
        "langgraph==1.2.22",
        "langchain-core==1.8.0",
        "pytest",
    ],
    check=True,
)

print("Dependency installation completed.")


# In[5]:


import sys
import subprocess

check = subprocess.run(
    [
        sys.executable,
        "-c",
        """
from mcp.shared.memory import (
    create_connected_server_and_client_session
)

from pa4.mcp_bridge import MCPToolBox
from pa4.mcp_server import build_mcp_server

print("MCP imports successful.")
""",
    ],
    cwd=REPO,
    capture_output=True,
    text=True,
)

print(check.stdout)
print(check.stderr)

assert check.returncode == 0, (
    "MCP compatibility check failed."
)

print("MCP compatibility verified.")


# In[6]:


import subprocess
import sys

smoke = subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "-p",
        "no:cacheprovider",
    ],
    cwd=REPO,
    capture_output=True,
    text=True,
)

print(smoke.stdout)
print(smoke.stderr)

assert smoke.returncode == 0, (
    "Offline validation failed."
)

print("Offline validation successful.")


# In[8]:


import sys
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pa4 import experiments as X
from pa4 import eval as E
from pa4.llm import openai_llm_fn
from pa4.serve import start_server, stop_server

MODEL = "qwen3.5-9b"

llm_fn = openai_llm_fn(model=MODEL)

print("Experiment module loaded:", X.__file__)
print("Evaluation module loaded:", E.__file__)
print("LLM interface restored.")

# Verify model connectivity.
probe = llm_fn(
    [{"role": "user", "content": "Reply with the single word: ready"}],
    [],
)

print("Model response:", probe["content"])
print("Token usage:", probe["usage"])


# In[9]:


get_ipython().system('nvidia-smi')


# In[10]:


import time

from pa4.serve import start_server
from pa4.llm import openai_llm_fn

MODEL = "qwen3.5-9b"

log_path = WORK / f"vllm_resume_{int(time.time())}.log"

proc = start_server(
    MODEL,
    log_path=log_path,
)

llm_fn = openai_llm_fn(model=MODEL)

probe = llm_fn(
    [
        {
            "role": "user",
            "content": "Reply with the single word: ready",
        }
    ],
    [],
)

print("Model response:", probe["content"])
print("Token usage:", probe["usage"])


# In[11]:


rows = load_rows()
completed = completed_rows(rows)

mcp_jobs = X.make_jobs(
    "solo_mcp",
    TASKS,
    REPEATS,
    TASK_ROOT,
    OUT,
    llm_fn,
    team_cfg=TEAM_CFG,
    agent_kwargs=AGENT_KWARGS,
    team_rows=list(completed.values()),
)

pending_mcp = {
    jid: job
    for jid, job in mcp_jobs.items()
    if jid not in completed
}

if pending_mcp:

    jid = next(iter(pending_mcp))

    print("Testing formal MCP job:", jid)

    rows = E.run_grid(
        {jid: pending_mcp[jid]},
        RESULTS,
        concurrency=1,
    )

    completed = completed_rows(rows)

    if jid in completed:

        result = completed[jid]

        print(json.dumps(result, indent=2))

        print("\nMCP job completed.")
        print("Solved:", result["solved"])
        print("Tool calls:", result.get("tool_calls"))
        print("Tool errors:", result.get("tool_errors"))

    else:

        errors = [
            row
            for row in rows
            if row["job_id"] == jid
            and "error" in row
        ]

        if errors:
            print(json.dumps(errors[-1], indent=2))

        raise RuntimeError(
            "MCP execution still failing."
        )

else:

    print("All MCP jobs already completed.")


# In[12]:


import time
import json

# Keep the original concurrency.
BATCH_SIZE = CONCURRENCY

t_start = time.monotonic()

rows = load_rows()

blocked_configs = []


def show(row):

    if "error" in row:

        print(
            f"ERROR | {row['job_id']} | {row['error']}",
            flush=True,
        )

        return

    tokens = (
        row.get("prompt_tokens", 0)
        + row.get("completion_tokens", 0)
    )

    status = (
        row.get("status")
        or row.get("stop")
        or ""
    )

    outcome = (
        "SOLVED"
        if row["solved"]
        else "UNSOLVED"
    )

    print(
        f"{row['job_id']:<40} "
        f"{outcome:<9} "
        f"{status:<20} "
        f"tokens={tokens:,} "
        f"time={row.get('wall_s', 0)}s",
        flush=True,
    )


def deadline_reached():

    elapsed_h = (
        time.monotonic() - t_start
    ) / 3600

    return elapsed_h >= DEADLINE_H


print(
    f"Resuming from "
    f"{len(completed_rows(rows))}/{TOTAL_JOBS} jobs."
)


for config in EXPERIMENTS:

    if deadline_reached():
        print("Deadline reached.")
        break

    is_fault = config.startswith(
        ("team_deceptive", "team_inject")
    )

    tasks = FAULT_TASKS if is_fault else TASKS

    reps = (
        FAULT_REPEATS
        if is_fault
        else REPEATS
    )

    completed = completed_rows(rows)

    # Ensure matched-budget comparisons use
    # all three team runs per task.
    if config == "solo_matched":

        required_team_ids = {
            f"team/{task}/r{rep}"
            for task in TASKS
            for rep in range(REPEATS)
        }

        if not required_team_ids.issubset(completed):

            print("Team results incomplete.")
            blocked_configs.append(config)
            continue

    jobs = X.make_jobs(
        config,
        tasks,
        reps,
        TASK_ROOT,
        OUT,
        llm_fn,
        team_cfg=TEAM_CFG,
        agent_kwargs=AGENT_KWARGS,
        team_rows=list(completed.values()),
    )

    pending = {
        jid: job
        for jid, job in jobs.items()
        if jid not in completed
    }

    print("\n" + "=" * 70)
    print("CONFIGURATION:", config)
    print("Total jobs:", len(jobs))
    print("Remaining jobs:", len(pending))
    print("=" * 70, flush=True)

    if not pending:

        print("Already completed. Skipping.")
        continue

    pending_ids = list(pending)

    # Run at most 12 jobs in each batch.
    for start in range(
        0,
        len(pending_ids),
        BATCH_SIZE,
    ):

        if deadline_reached():

            print("Deadline reached before next batch.")
            break

        batch_ids = pending_ids[
            start:start + BATCH_SIZE
        ]

        batch = {
            jid: pending[jid]
            for jid in batch_ids
        }

        print(
            f"\nStarting batch of {len(batch)} jobs.",
            flush=True,
        )

        rows = E.run_grid(
            batch,
            RESULTS,
            concurrency=CONCURRENCY,
            on_result=show,
        )

        completed = completed_rows(rows)

        batch_errors = [
            jid
            for jid in batch_ids
            if jid not in completed
        ]

        print(
            f"\nOverall progress: "
            f"{len(completed)}/{TOTAL_JOBS}",
            flush=True,
        )

        # Avoid repeating infrastructure failures.
        if batch_errors:

            print(
                "Stopping this configuration because "
                "some jobs encountered execution errors."
            )

            print("Unfinished batch jobs:", batch_errors)

            blocked_configs.append(config)

            break


rows = load_rows()
completed = completed_rows(rows)

print("\n" + "=" * 70)
print("SESSION SUMMARY")
print("=" * 70)

print("Completed:", len(completed))
print("Remaining:", TOTAL_JOBS - len(completed))
print("Blocked configurations:", blocked_configs)

print(
    "Elapsed hours:",
    round(
        (time.monotonic() - t_start) / 3600,
        2,
    ),
)

print("Experiment execution finished.")


# In[13]:


import json
from pathlib import Path
from collections import Counter

WORK = Path("/kaggle/working")
OUT = WORK / "pa4_out"
RESULTS = OUT / "results.jsonl"

assert RESULTS.is_file(), "Results file not found."

# Load all saved experimental results.
rows = [
    json.loads(line)
    for line in RESULTS.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

# Keep one completed result per unique experiment ID.
completed = {
    row["job_id"]: row
    for row in rows
    if "solved" in row and "error" not in row
}

# Construct all expected experiment IDs.
expected_ids = set()
expected_counts = {}

for config in EXPERIMENTS:

    is_fault = config.startswith(
        ("team_deceptive", "team_inject")
    )

    tasks = FAULT_TASKS if is_fault else TASKS
    repeats = FAULT_REPEATS if is_fault else REPEATS

    expected_counts[config] = len(tasks) * repeats

    for task in tasks:
        for rep in range(repeats):
            expected_ids.add(f"{config}/{task}/r{rep}")

assert len(expected_ids) == 195, "Unexpected experiment configuration."

# Identify missing and unexpected experiment IDs.
completed_ids = set(completed)
missing_ids = sorted(expected_ids - completed_ids)
unexpected_ids = sorted(completed_ids - expected_ids)

valid_rows = [
    completed[jid]
    for jid in sorted(expected_ids & completed_ids)
]

# Count completed experiments by configuration.
counts = Counter(row["config"] for row in valid_rows)

# Identify historical execution errors.
error_rows = [row for row in rows if "error" in row]

# Errors are unresolved only if no completed result exists.
unresolved_errors = {
    row["job_id"]: row
    for row in error_rows
    if row["job_id"] not in completed_ids
}

# Check for duplicate completed records.
record_counts = Counter(
    row["job_id"]
    for row in rows
    if "solved" in row and "error" not in row
)

duplicate_ids = {
    jid: count
    for jid, count in record_counts.items()
    if count > 1
}

# Check for model communication failures.
llm_failures = [
    row["job_id"]
    for row in valid_rows
    if row.get("stop") == "llm_error"
    or row.get("status") == "llm_error"
]

# Count solved and unsolved experiments.
solved_count = sum(bool(row["solved"]) for row in valid_rows)
unsolved_count = len(valid_rows) - solved_count

# Verify that every completed experiment has a transcript.
missing_transcripts = []
invalid_transcripts = []

for row in valid_rows:

    transcript = (
        OUT / "transcripts"
        / f"{row['job_id'].replace('/', '__')}.json"
    )

    if not transcript.is_file():
        missing_transcripts.append(row["job_id"])
        continue

    try:
        json.loads(transcript.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        invalid_transcripts.append(row["job_id"])

# Determine overall completeness.
ALL_COMPLETE = (
    len(valid_rows) == 195
    and not missing_ids
    and not unexpected_ids
    and not unresolved_errors
    and not duplicate_ids
    and not llm_failures
    and not missing_transcripts
    and not invalid_transcripts
)

# Display results.
print("=" * 75)
print("FINAL EXPERIMENT COMPLETENESS CHECK")
print("=" * 75)

for config in EXPERIMENTS:

    actual = counts[config]
    expected = expected_counts[config]

    status = "COMPLETE" if actual == expected else "INCOMPLETE"

    print(
        f"{config:<28} "
        f"{actual:>3}/{expected:<3} "
        f"{status}"
    )

print("-" * 75)
print("Expected experiments:       ", len(expected_ids))
print("Completed experiments:      ", len(valid_rows))
print("Solved experiments:         ", solved_count)
print("Unsolved experiments:       ", unsolved_count)
print("Missing experiments:        ", len(missing_ids))
print("Unexpected experiments:     ", len(unexpected_ids))
print("Historical error records:   ", len(error_rows))
print("Unresolved execution errors:", len(unresolved_errors))
print("Duplicate completed IDs:    ", len(duplicate_ids))
print("LLM communication failures: ", len(llm_failures))
print("Missing transcripts:        ", len(missing_transcripts))
print("Invalid transcripts:        ", len(invalid_transcripts))

if missing_ids:
    print("\nMissing IDs:", missing_ids)

if unexpected_ids:
    print("\nUnexpected IDs:", unexpected_ids)

if unresolved_errors:
    print("\nUnresolved errors:")
    for jid, row in unresolved_errors.items():
        print(jid, row["error"])

if duplicate_ids:
    print("\nDuplicate IDs:", duplicate_ids)

if llm_failures:
    print("\nLLM failures:", llm_failures)

if missing_transcripts:
    print("\nMissing transcripts:", missing_transcripts)

if invalid_transcripts:
    print("\nInvalid transcripts:", invalid_transcripts)

# Save completeness report for reproducibility.
completeness = {
    "expected_jobs": len(expected_ids),
    "completed_jobs": len(valid_rows),
    "solved_jobs": solved_count,
    "unsolved_jobs": unsolved_count,
    "expected_by_config": expected_counts,
    "completed_by_config": dict(counts),
    "missing_ids": missing_ids,
    "unexpected_ids": unexpected_ids,
    "historical_error_records": len(error_rows),
    "unresolved_errors": unresolved_errors,
    "duplicate_ids": duplicate_ids,
    "llm_failures": llm_failures,
    "missing_transcripts": missing_transcripts,
    "invalid_transcripts": invalid_transcripts,
    "all_complete": ALL_COMPLETE,
}

report_path = OUT / "completeness.json"

report_path.write_text(
    json.dumps(completeness, indent=2),
    encoding="utf-8",
)

print("=" * 75)
print("ALL_COMPLETE:", ALL_COMPLETE)
print("Report saved:", report_path)
print("=" * 75)


# In[14]:


import shutil
from pathlib import Path
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
OUT = WORK / "pa4_out"

assert ALL_COMPLETE, "Completeness check has not passed."

backup = shutil.make_archive(
    str(WORK / "pa4_complete_backup"),
    "zip",
    root_dir=OUT,
)

print("Backup created:", backup)
print("Size (MB):", round(Path(backup).stat().st_size / 1024**2, 2))

display(FileLink("pa4_complete_backup.zip"))


# In[15]:


import json
import numpy as np
import pandas as pd

from math import comb
from IPython.display import display
from pa4 import experiments as X
from pa4 import eval as E

assert ALL_COMPLETE, "Experiments are incomplete."

valid_rows = [
    completed[jid]
    for jid in sorted(expected_ids)
]

assert len(valid_rows) == 195

N_BOOT = 10000
SEED = 42


# ---------------------------------------------------------
# Reliability metrics
# ---------------------------------------------------------

def pass_at_k(n, c, k):
    if not 1 <= k <= n:
        raise ValueError("Invalid k")

    if n - c < k:
        return 1.0

    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n, c, k):
    if not 1 <= k <= n:
        raise ValueError("Invalid k")

    if c < k:
        return 0.0

    return comb(c, k) / comb(n, k)


def bootstrap_mean_ci(values, n_boot=N_BOOT, seed=SEED):
    """
    Bootstrap over tasks, not individual attempts.
    """

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        raise ValueError("Cannot bootstrap empty data")

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(values),
        size=(n_boot, len(values)),
    )

    estimates = values[indices].mean(axis=1)

    return [
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    ]


def total_tokens(row):
    return (
        row.get("prompt_tokens", 0)
        + row.get("completion_tokens", 0)
    )


# ---------------------------------------------------------
# Configuration-level analysis
# ---------------------------------------------------------

summary = {
    "by_config": {},
    "bootstrap_samples": N_BOOT,
    "bootstrap_seed": SEED,
    "bootstrap_unit": "task",
}

task_records = []

for config in EXPERIMENTS:

    mine = [
        row for row in valid_rows
        if row["config"] == config
    ]

    is_fault = config.startswith(
        ("team_deceptive", "team_inject")
    )

    k = FAULT_REPEATS if is_fault else REPEATS

    target_tasks = FAULT_TASKS if is_fault else TASKS

    stats = X.summarize(mine, k=k)[config]

    task_pass1 = []
    task_passk = []
    task_pass_hatk = []

    for task in target_tasks:

        task_rows = [
            row for row in mine
            if row["task"] == task
        ]

        n = len(task_rows)
        c = sum(bool(row["solved"]) for row in task_rows)

        assert n == k, f"Incomplete task: {config}/{task}"

        p1 = c / n
        pk = pass_at_k(n, c, k)
        phk = pass_hat_k(n, c, k)

        task_pass1.append(p1)
        task_passk.append(pk)
        task_pass_hatk.append(phk)

        task_records.append({
            "config": config,
            "task": task,
            "attempts": n,
            "solved": c,
            "pass@1": p1,
            "k": k,
            "pass@k": pk,
            "pass^k": phk,
            "mean_tokens": float(np.mean([
                total_tokens(row) for row in task_rows
            ])),
            "mean_wall_s": float(np.mean([
                row["wall_s"] for row in task_rows
            ])),
        })

    # Reliability metrics.
    stats["pass@1"] = float(np.mean(task_pass1))
    stats["pass@1_ci95"] = bootstrap_mean_ci(task_pass1)

    stats[f"pass@{k}"] = float(np.mean(task_passk))
    stats[f"pass@{k}_ci95"] = bootstrap_mean_ci(task_passk)

    stats[f"pass^{k}"] = float(np.mean(task_pass_hatk))
    stats[f"pass^{k}_ci95"] = bootstrap_mean_ci(
        task_pass_hatk
    )

    # Counts.
    stats["solved_count"] = sum(
        bool(row["solved"]) for row in mine
    )

    stats["unsolved_count"] = (
        len(mine) - stats["solved_count"]
    )

    # Token consumption.
    stats["total_tokens"] = sum(
        total_tokens(row) for row in mine
    )

    stats["tokens_per_attempt"] = (
        stats["total_tokens"] / len(mine)
    )

    stats["tokens_per_solved"] = (
        stats["total_tokens"] / stats["solved_count"]
        if stats["solved_count"] > 0
        else None
    )

    stats["mean_prompt_tokens"] = float(np.mean([
        row.get("prompt_tokens", 0)
        for row in mine
    ]))

    stats["mean_completion_tokens"] = float(np.mean([
        row.get("completion_tokens", 0)
        for row in mine
    ]))

    # Execution time.
    stats["mean_wall_s"] = float(np.mean([
        row["wall_s"] for row in mine
    ]))

    stats["median_wall_s"] = float(np.median([
        row["wall_s"] for row in mine
    ]))

    # Agent and team metrics.
    for metric in [
        "steps",
        "tool_calls",
        "tool_errors",
        "malformed_calls",
        "nudges",
        "rounds",
        "approval_requests",
        "attempts",
    ]:

        values = []

        for row in mine:

            value = row.get(metric)

            if isinstance(value, (int, float)):
                values.append(value)

            elif metric == "attempts" and isinstance(value, list):
                values.append(len(value))

        if values:
            stats[f"mean_{metric}"] = float(
                np.mean(values)
            )

    # Team delegation metrics.
    if config.startswith("team"):

        stats["tester_invocation_rate"] = float(np.mean([
            "tester" in row.get("handoffs", [])
            for row in mine
        ]))

        stats["mean_tester_handoffs"] = float(np.mean([
            row.get("handoffs", []).count("tester")
            for row in mine
        ]))

        stats["mean_coder_handoffs"] = float(np.mean([
            row.get("handoffs", []).count("coder")
            for row in mine
        ]))

    summary["by_config"][config] = stats


# ---------------------------------------------------------
# Paired configuration comparisons
# ---------------------------------------------------------

PAIRS = [
    ("team", "solo"),
    ("team", "solo_matched"),
    ("solo", "solo_naive_tools"),
    ("solo", "solo_noverify"),
    ("solo", "solo_mcp"),
    ("team_deceptive", "team_deceptive_trust"),
    ("team_inject_open", "team_inject_gated"),
    ("team_inject_open", "team_inject_lp"),
]

for a, b in PAIRS:

    summary[f"{a}_vs_{b}"] = X.compare(
        valid_rows,
        a,
        b,
    )


# ---------------------------------------------------------
# Save all analysis outputs
# ---------------------------------------------------------

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, default=str),
    encoding="utf-8",
)

overall = pd.DataFrame({
    config: {
        key: value
        for key, value in stats.items()
        if key != "per_task"
    }
    for config, stats in summary["by_config"].items()
}).T

overall.to_csv(
    OUT / "overall_results.csv",
    index_label="config",
)

per_task = pd.DataFrame(task_records)

per_task.to_csv(
    OUT / "per_task_results.csv",
    index=False,
)

pd.DataFrame(valid_rows).to_csv(
    OUT / "experiment_results.csv",
    index=False,
)


# ---------------------------------------------------------
# Display important results
# ---------------------------------------------------------

print("=" * 75)
print("OVERALL EXPERIMENT RESULTS")
print("=" * 75)

columns = [
    "solved_count",
    "unsolved_count",
    "pass@1",
    "pass@1_ci95",
    "pass@3",
    "pass^3",
    "tokens_per_attempt",
    "tokens_per_solved",
    "mean_wall_s",
]

display(
    overall[
        [column for column in columns
         if column in overall.columns]
    ].round(4)
)

print("\nPER-TASK RESULTS")

display(
    per_task.pivot(
        index="task",
        columns="config",
        values="pass@1",
    ).round(3)
)

print("\nPAIRED COMPARISONS")

for a, b in PAIRS:

    key = f"{a}_vs_{b}"

    print("\n" + "=" * 60)
    print(key)
    print(json.dumps(summary[key], indent=2, default=str))

print("\nStatistical analysis completed.")
print("Results saved to:", OUT)


# In[16]:


import json
import pandas as pd
import shutil

from IPython.display import display

AUDIT_OUT = OUT / "audit"
AUDIT_TRANSCRIPTS = AUDIT_OUT / "transcripts"

AUDIT_OUT.mkdir(parents=True, exist_ok=True)
AUDIT_TRANSCRIPTS.mkdir(parents=True, exist_ok=True)

# Use only the standard team configuration.
team_rows = sorted(
    [
        row for row in valid_rows
        if row["config"] == "team"
    ],
    key=lambda row: row["job_id"],
)

assert len(team_rows) == 30

failed_team = [
    row for row in team_rows
    if not row["solved"]
]

solved_team = [
    row for row in team_rows
    if row["solved"]
]

# Select unsuccessful runs first.
selected = failed_team[:10]

# Fill remaining audit slots with successful runs.
selected += solved_team[:20 - len(selected)]

# If necessary, include additional unsuccessful runs.
selected_ids = {
    row["job_id"] for row in selected
}

if len(selected) < 20:

    remaining_failed = [
        row for row in failed_team
        if row["job_id"] not in selected_ids
    ]

    selected += remaining_failed[:20 - len(selected)]

assert len(selected) == 20
assert len({row["job_id"] for row in selected}) == 20

audit_records = []

for i, row in enumerate(selected, start=1):

    jid = row["job_id"]

    filename = jid.replace("/", "__") + ".json"

    source = OUT / "transcripts" / filename
    destination = AUDIT_TRANSCRIPTS / filename

    assert source.is_file(), f"Missing transcript: {jid}"

    # Verify transcript JSON.
    json.loads(source.read_text(encoding="utf-8"))

    # Copy the original transcript for manual inspection.
    shutil.copy2(source, destination)

    audit_records.append({
        "audit_id": i,
        "job_id": jid,
        "task": row["task"],
        "solved": row["solved"],
        "status": row.get("status", ""),
        "rounds": row.get("rounds", ""),
        "tokens": total_tokens(row),
        "transcript": f"transcripts/{filename}",

        # Leave annotation fields empty.
        "failure_category": "",
        "evidence": "",
        "notes": "",
    })

audit_df = pd.DataFrame(audit_records)

audit_df.to_csv(
    AUDIT_OUT / "audit_candidates.csv",
    index=False,
)

audit_df.to_csv(
    OUT / "audit_candidates.csv",
    index=False,
)

print("=" * 75)
print("MANUAL AUDIT PREPARATION")
print("=" * 75)

print("Available team transcripts:", len(team_rows))
print("Available solved runs:", len(solved_team))
print("Available unsolved runs:", len(failed_team))

print("\nSelected transcripts:", len(selected))
print("Selected solved:", sum(
    bool(row["solved"]) for row in selected
))
print("Selected unsolved:", sum(
    not row["solved"] for row in selected
))

display(audit_df)

print("\nAudit directory:", AUDIT_OUT)
print("Manual annotation fields have been left empty.")


# In[17]:


import json
import shutil
import subprocess
import sys
import platform
import importlib.metadata as metadata

from pathlib import Path

assert ALL_COMPLETE

# ---------------------------------------------------------
# Record repository version
# ---------------------------------------------------------

git_commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=REPO,
    text=True,
).strip()

git_status = subprocess.check_output(
    ["git", "status", "--porcelain"],
    cwd=REPO,
    text=True,
)

(OUT / "git_commit.txt").write_text(
    git_commit + "\n",
    encoding="utf-8",
)

(OUT / "git_status.txt").write_text(
    git_status,
    encoding="utf-8",
)


# ---------------------------------------------------------
# Record software environment
# ---------------------------------------------------------

packages = [
    "vllm",
    "openai",
    "mcp",
    "langgraph",
    "langchain-core",
    "pytest",
    "torch",
    "numpy",
    "pandas",
]

package_versions = {}

for package in packages:

    try:
        package_versions[package] = metadata.version(package)

    except metadata.PackageNotFoundError:
        package_versions[package] = None


gpu_result = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv",
    ],
    capture_output=True,
    text=True,
)

environment = {
    "python_version": sys.version,
    "platform": platform.platform(),
    "packages": package_versions,
    "gpu_information": gpu_result.stdout,
}

(OUT / "environment.json").write_text(
    json.dumps(environment, indent=2),
    encoding="utf-8",
)

pip_freeze = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    capture_output=True,
    text=True,
)

(OUT / "pip_freeze.txt").write_text(
    pip_freeze.stdout,
    encoding="utf-8",
)


# ---------------------------------------------------------
# Record experiment settings
# ---------------------------------------------------------

settings = {
    "model": MODEL,
    "git_commit": git_commit,
    "tasks": TASKS,
    "repeats": REPEATS,
    "concurrency": CONCURRENCY,
    "experiments": EXPERIMENTS,
    "fault_tasks": FAULT_TASKS,
    "fault_repeats": FAULT_REPEATS,
    "agent_kwargs": AGENT_KWARGS,
    "team_cfg": TEAM_CFG,
    "total_planned_jobs": 195,
    "completed_jobs": len(valid_rows),
    "solved_jobs": solved_count,
    "unsolved_jobs": unsolved_count,
    "all_complete": ALL_COMPLETE,
    "bootstrap_samples": N_BOOT,
    "bootstrap_seed": SEED,
}

(OUT / "experiment_settings.json").write_text(
    json.dumps(settings, indent=2, default=str),
    encoding="utf-8",
)


# ---------------------------------------------------------
# Preserve model server logs
# ---------------------------------------------------------

LOG_OUT = OUT / "logs"
LOG_OUT.mkdir(exist_ok=True)

for log_file in WORK.glob("vllm*.log"):

    if log_file.is_file():
        shutil.copy2(
            log_file,
            LOG_OUT / log_file.name,
        )


# ---------------------------------------------------------
# Verify required output files
# ---------------------------------------------------------

required_files = [
    "results.jsonl",
    "completeness.json",
    "summary.json",
    "overall_results.csv",
    "per_task_results.csv",
    "experiment_results.csv",
    "audit_candidates.csv",
    "experiment_settings.json",
    "environment.json",
    "git_commit.txt",
]

for filename in required_files:

    assert (OUT / filename).is_file(), (
        f"Missing required output: {filename}"
    )

print("All required analysis files are present.")


# ---------------------------------------------------------
# Create the ZIP archive
# ---------------------------------------------------------

archive = shutil.make_archive(
    str(WORK / "pa4_outputs"),
    "zip",
    root_dir=OUT,
)

archive_path = Path(archive)

print("=" * 75)
print("EXPERIMENT PACKAGE CREATED")
print("=" * 75)

print("Git commit:", git_commit)
print("Completed experiments:", len(valid_rows))
print("Archive:", archive_path)
print(
    "Archive size (MB):",
    round(archive_path.stat().st_size / 1024**2, 2),
)

print("\nFiles included:")

for filename in required_files:
    print(" -", filename)

print("\nOriginal transcripts included.")
print("Manual audit candidates included.")
print("Reproducibility information included.")


# In[18]:


import zipfile

from pathlib import Path
from IPython.display import FileLink, display

archive_path = WORK / "pa4_outputs.zip"

assert archive_path.is_file()

with zipfile.ZipFile(archive_path, "r") as z:

    bad_file = z.testzip()

    assert bad_file is None, (
        f"Corrupted archive member: {bad_file}"
    )

    names = z.namelist()

    transcript_count = sum(
        name.startswith("transcripts/")
        and name.endswith(".json")
        for name in names
    )

    audit_count = sum(
        name.startswith("audit/transcripts/")
        and name.endswith(".json")
        for name in names
    )

    assert transcript_count == 195
    assert audit_count == 20

    print("ZIP integrity: PASSED")
    print("Original transcripts:", transcript_count)
    print("Audit transcripts:", audit_count)
    print("Total archive entries:", len(names))

print("\nDownload your experimental results below:")

display(FileLink("pa4_outputs.zip"))


# In[19]:


import inspect
from pa4.team import TeamConfig
from pa4 import experiments as X

print("TeamConfig parameters:")
print(inspect.signature(TeamConfig))

print("\nExperiment function:")
print(inspect.signature(X.make_jobs))

print("\nDefault team configuration:")
print(TeamConfig())

print("\nChecking model availability:")

probe = llm_fn(
    [
        {
            "role": "user",
            "content": "Reply with the single word: ready",
        }
    ],
    [],
)

print("Model response:", probe["content"])


# In[20]:


import json
import time
import logging

from pathlib import Path
from dataclasses import asdict
from pa4.team import TeamConfig
from pa4 import experiments as X
from pa4 import eval as E

# Separate directory to protect the original experiments.
R3_OUT = WORK / "pa4_r3"
R3_OUT.mkdir(parents=True, exist_ok=True)

R3_RESULTS = R3_OUT / "results.jsonl"

# Select three tasks before running the experiment.
R3_TASKS = ["deep_merge", "pages", "ratelimit"]

R3_REPEATS = 3
R3_CONCURRENCY = 9

# Original team configuration.
BASELINE_CFG = asdict(TeamConfig(**TEAM_CFG))

# Modified configuration.
R3_CFG = BASELINE_CFG.copy()
R3_CFG["coder_steps"] = 8

# Ensure only one parameter has changed.
changed_parameters = [
    key for key in BASELINE_CFG
    if BASELINE_CFG[key] != R3_CFG[key]
]

assert changed_parameters == ["coder_steps"]
assert BASELINE_CFG["coder_steps"] == 12

# Retrieve existing baseline results.
baseline_rows = [
    row for row in valid_rows
    if row["config"] == "team"
    and row["task"] in R3_TASKS
]

assert len(baseline_rows) == 9

# Save experiment design.
design = {
    "objective": (
        "Evaluate whether shorter Coder turns reduce "
        "token consumption without reducing solve rate."
    ),
    "tasks": R3_TASKS,
    "repeats": R3_REPEATS,
    "baseline_config": BASELINE_CFG,
    "modified_config": R3_CFG,
    "changed_parameters": changed_parameters,
    "model": MODEL,
    "concurrency": R3_CONCURRENCY,
}

(R3_OUT / "design.json").write_text(
    json.dumps(design, indent=2),
    encoding="utf-8",
)

(R3_OUT / "baseline_results.json").write_text(
    json.dumps(baseline_rows, indent=2),
    encoding="utf-8",
)

print("=" * 65)
print("R3 EXPERIMENT CONFIGURATION")
print("=" * 65)

print("Tasks:", R3_TASKS)
print("Repetitions:", R3_REPEATS)
print("Baseline runs:", len(baseline_rows))
print("Additional runs:", len(R3_TASKS) * R3_REPEATS)

print("\nChanged parameter:", changed_parameters)
print("Before:", BASELINE_CFG["coder_steps"])
print("After:", R3_CFG["coder_steps"])

print("\nOutput directory:", R3_OUT)
print("Configuration ready.")


# In[3]:


import sys
import json
import time
import logging

from pathlib import Path
from dataclasses import asdict

WORK = Path("/kaggle/working")
REPO = WORK / "pa4repo"
OUT = WORK / "pa4_out"

R3_OUT = WORK / "pa4_r3"
R3_RESULTS = R3_OUT / "results.jsonl"

assert REPO.is_dir(), "Repository missing."
assert R3_RESULTS.is_file(), "R3 results missing."

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pa4 import experiments as X
from pa4 import eval as E
from pa4.team import TeamConfig
from pa4.llm import openai_llm_fn
from pa4.serve import start_server

MODEL = "qwen3.5-9b"
TASK_ROOT = REPO / "tasks" / "dev"

AGENT_KWARGS = {"max_steps": 30}

# Restore the exact saved experimental design.
design = json.loads(
    (R3_OUT / "design.json").read_text(encoding="utf-8")
)

R3_TASKS = design["tasks"]
R3_REPEATS = design["repeats"]
R3_CFG = design["modified_config"]
BASELINE_CFG = design["baseline_config"]
R3_CONCURRENCY = design["concurrency"]

baseline_rows = json.loads(
    (R3_OUT / "baseline_results.json").read_text(
        encoding="utf-8"
    )
)

assert R3_CFG["coder_steps"] == 8
assert len(baseline_rows) == 9

# Restore saved progress.
r3_rows = [
    json.loads(line)
    for line in R3_RESULTS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

r3_completed = {
    row["job_id"]: row
    for row in r3_rows
    if "solved" in row and "error" not in row
}

expected = {
    f"team/{task}/r{rep}"
    for task in R3_TASKS
    for rep in range(R3_REPEATS)
}

remaining = sorted(expected - set(r3_completed))

print("Environment restored.")
print("Tasks:", R3_TASKS)
print("Coder steps:", R3_CFG["coder_steps"])
print("Completed:", len(expected & set(r3_completed)), "/ 9")
print("Remaining:", len(remaining))

for jid in remaining:
    print("Pending:", jid)


# In[4]:


get_ipython().system('nvidia-smi')


# In[6]:


import json

r3_rows = [
    json.loads(line)
    for line in R3_RESULTS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]


# In[8]:


import json
from pathlib import Path

R3_OUT = Path("/kaggle/working/pa4_r3")
R3_RESULTS = R3_OUT / "results.jsonl"

assert R3_RESULTS.is_file(), "Results file not found."

r3_rows = [
    json.loads(line)
    for line in R3_RESULTS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

r3_completed = {
    row["job_id"]: row
    for row in r3_rows
    if "solved" in row and "error" not in row
}

expected = {
    f"team/{task}/r{rep}"
    for task in ["deep_merge", "pages", "ratelimit"]
    for rep in range(3)
}

remaining = sorted(expected - set(r3_completed))

print("Completed:", len(expected & set(r3_completed)), "/ 9")
print("Remaining:", len(remaining))

print("\nRemaining experiments:")

for jid in remaining:
    print(jid)


# In[9]:


import json
from pathlib import Path
from collections import Counter

WORK = Path("/kaggle/working")
R3_OUT = WORK / "pa4_r3"
R3_RESULTS = R3_OUT / "results.jsonl"

design = json.loads(
    (R3_OUT / "design.json").read_text(encoding="utf-8")
)

R3_TASKS = design["tasks"]
R3_REPEATS = design["repeats"]

baseline_rows = json.loads(
    (R3_OUT / "baseline_results.json").read_text(
        encoding="utf-8"
    )
)

r3_rows = [
    json.loads(line)
    for line in R3_RESULTS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

r3_completed = {
    row["job_id"]: row
    for row in r3_rows
    if "solved" in row and "error" not in row
}

r3_expected_ids = {
    f"team/{task}/r{rep}"
    for task in R3_TASKS
    for rep in range(R3_REPEATS)
}

missing = sorted(r3_expected_ids - set(r3_completed))
unexpected = sorted(set(r3_completed) - r3_expected_ids)

errors = [
    row for row in r3_rows
    if "error" in row
    and row["job_id"] not in r3_completed
]

counts = Counter(
    row["job_id"]
    for row in r3_rows
    if "solved" in row and "error" not in row
)

duplicates = [
    jid for jid, count in counts.items()
    if count > 1
]

llm_failures = [
    row["job_id"]
    for row in r3_completed.values()
    if row.get("stop") == "llm_error"
    or row.get("status") == "llm_error"
]

missing_transcripts = []
invalid_transcripts = []

for jid in r3_expected_ids:

    path = (
        R3_OUT / "transcripts"
        / f"{jid.replace('/', '__')}.json"
    )

    if not path.is_file():
        missing_transcripts.append(jid)
        continue

    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        invalid_transcripts.append(jid)

R3_COMPLETE = (
    len(r3_expected_ids) == 9
    and len(r3_completed) == 9
    and not missing
    and not unexpected
    and not errors
    and not duplicates
    and not llm_failures
    and not missing_transcripts
    and not invalid_transcripts
)

print("=" * 65)
print("R3 COMPLETENESS CHECK")
print("=" * 65)

print("Completed:", len(r3_completed), "/ 9")
print("Missing:", missing)
print("Unexpected:", unexpected)
print("Unresolved errors:", len(errors))
print("Duplicates:", duplicates)
print("LLM failures:", llm_failures)
print("Missing transcripts:", missing_transcripts)
print("Invalid transcripts:", invalid_transcripts)

print("\nR3_COMPLETE:", R3_COMPLETE)

assert R3_COMPLETE, "R3 validation failed."


# In[10]:


import json
import numpy as np
import pandas as pd

from IPython.display import display

assert R3_COMPLETE

modified_rows = [
    r3_completed[jid]
    for jid in sorted(r3_expected_ids)
]

assert len(baseline_rows) == len(modified_rows) == 9

assert {
    row["job_id"] for row in baseline_rows
} == r3_expected_ids


def total_tokens(row):
    return (
        row["prompt_tokens"]
        + row["completion_tokens"]
    )


def calculate_metrics(rows):

    solved = sum(bool(row["solved"]) for row in rows)
    tokens = sum(total_tokens(row) for row in rows)

    return {
        "runs": len(rows),
        "solved": solved,
        "unsolved": len(rows) - solved,
        "pass@1": solved / len(rows),
        "total_tokens": tokens,
        "tokens_per_attempt": tokens / len(rows),
        "tokens_per_solved": (
            tokens / solved if solved else None
        ),
        "mean_rounds": float(np.mean([
            row["rounds"] for row in rows
        ])),
        "mean_wall_s": float(np.mean([
            row["wall_s"] for row in rows
        ])),
        "tester_invocation_rate": float(np.mean([
            "tester" in row.get("handoffs", [])
            for row in rows
        ])),
    }


before = calculate_metrics(baseline_rows)
after = calculate_metrics(modified_rows)

comparison = pd.DataFrame({
    "Before (12 steps)": before,
    "After (8 steps)": after,
})

comparison["Difference"] = (
    comparison["After (8 steps)"]
    - comparison["Before (12 steps)"]
)

token_reduction_pct = 100 * (
    before["tokens_per_attempt"]
    - after["tokens_per_attempt"]
) / before["tokens_per_attempt"]

solve_rate_change_pp = 100 * (
    after["pass@1"] - before["pass@1"]
)

task_comparisons = []

for task in R3_TASKS:

    old = calculate_metrics([
        row for row in baseline_rows
        if row["task"] == task
    ])

    new = calculate_metrics([
        row for row in modified_rows
        if row["task"] == task
    ])

    task_comparisons.append({
        "task": task,
        "before_solved": old["solved"],
        "after_solved": new["solved"],
        "before_pass@1": old["pass@1"],
        "after_pass@1": new["pass@1"],
        "before_mean_tokens": old["tokens_per_attempt"],
        "after_mean_tokens": new["tokens_per_attempt"],
        "token_reduction_pct": 100 * (
            old["tokens_per_attempt"]
            - new["tokens_per_attempt"]
        ) / old["tokens_per_attempt"],
        "before_mean_rounds": old["mean_rounds"],
        "after_mean_rounds": new["mean_rounds"],
    })

task_df = pd.DataFrame(task_comparisons)

r3_summary = {
    "before": before,
    "after": after,
    "token_reduction_pct": token_reduction_pct,
    "solve_rate_change_pp": solve_rate_change_pp,
    "per_task": task_comparisons,
}

(R3_OUT / "summary.json").write_text(
    json.dumps(r3_summary, indent=2),
    encoding="utf-8",
)

comparison.to_csv(R3_OUT / "before_after.csv")

task_df.to_csv(
    R3_OUT / "per_task_comparison.csv",
    index=False,
)

print("=" * 65)
print("R3 BEFORE-AND-AFTER RESULTS")
print("=" * 65)

display(comparison.round(4))

print("\nPER-TASK RESULTS")
display(task_df.round(4))

print(
    "\nToken reduction:",
    round(token_reduction_pct, 2),
    "%",
)

print(
    "Solve-rate change:",
    round(solve_rate_change_pp, 2),
    "percentage points",
)

print("\nAnalysis saved successfully.")


# In[11]:


import shutil
import zipfile

from pathlib import Path
from IPython.display import FileLink, display

assert R3_COMPLETE

required_files = [
    "design.json",
    "baseline_results.json",
    "results.jsonl",
    "summary.json",
    "before_after.csv",
    "per_task_comparison.csv",
]

for filename in required_files:
    assert (R3_OUT / filename).is_file(), (
        f"Missing file: {filename}"
    )

archive = shutil.make_archive(
    str(WORK / "pa4_r3_outputs"),
    "zip",
    root_dir=R3_OUT,
)

with zipfile.ZipFile(archive, "r") as z:

    assert z.testzip() is None

    transcript_count = sum(
        name.startswith("transcripts/")
        and name.endswith(".json")
        for name in z.namelist()
    )

    assert transcript_count == 9

    print("ZIP integrity: PASSED")
    print("Transcripts:", transcript_count)

print("Archive created:", archive)

print(
    "Size (MB):",
    round(Path(archive).stat().st_size / 1024**2, 2),
)

display(FileLink("pa4_r3_outputs.zip"))


# In[ ]:




