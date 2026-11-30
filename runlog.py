"""
One row per script run in results/run_log.csv (TESTING.md section 14.7), so every table in the
report can be traced back to the exact command and commit that produced it.

    from runlog import RunLog
    run = RunLog(split="val", seeds="42-46", epochs=50)
    ...
    run.done(outputs=[path, ...], notes="...")
"""
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RUN_LOG = ROOT / "results" / "run_log.csv"
COLUMNS = ["time", "commit", "command", "split", "seeds", "epochs", "minutes", "outputs", "notes"]


def commit():
    """Short hash of HEAD, plus ' dirty' if there are uncommitted changes to tracked files."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return head + (" dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class RunLog:
    def __init__(self, split="", seeds="", epochs=""):
        self.start = time.time()
        self.row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit(),
                    "command": "python " + " ".join(Path(a).name if i == 0 else a
                                                    for i, a in enumerate(sys.argv)),
                    "split": split, "seeds": seeds, "epochs": epochs}

    def done(self, outputs=(), notes=""):
        row = {**self.row, "minutes": round((time.time() - self.start) / 60, 2),
               "outputs": ";".join(str(Path(o).resolve().relative_to(ROOT)).replace("\\", "/")
                                   for o in outputs),
               "notes": notes}
        RUN_LOG.parent.mkdir(exist_ok=True)
        pd.DataFrame([row], columns=COLUMNS).to_csv(RUN_LOG, mode="a", header=not RUN_LOG.exists(),
                                                     index=False)
