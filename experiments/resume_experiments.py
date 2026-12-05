"""The main runner already resumes by skipping completed job IDs."""
from .run_experiments import main

if __name__ == "__main__":
    raise SystemExit(main())
