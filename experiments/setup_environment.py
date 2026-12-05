"""Inspect the environment; optionally run the original offline tests."""
import argparse
import importlib.metadata as metadata
import subprocess
import sys
import shutil
from .config import REPO

# Historical installation commands, not a conflict-free lockfile.
ORIGINAL_PINS = ["vllm==0.33.0", "openai==3.51.0", "mcp==1.30.0",
                 "langgraph==1.2.22", "langchain-core==1.8.0", "pytest"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", action="store_true")
    args = parser.parse_args()
    print("Python:", sys.executable, sys.version)
    for name in ("vllm", "openai", "mcp", "langgraph", "langchain-core", "pytest", "numpy", "pandas", "torch"):
        try:
            print(name, metadata.version(name))
        except metadata.PackageNotFoundError:
            print(name, "NOT INSTALLED")
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    print("Historical pins:", " ".join(ORIGINAL_PINS))
    print("See README for the recorded MCP/vLLM dependency conflict. No packages installed.")
    if args.tests:
        return subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], cwd=REPO).returncode
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
