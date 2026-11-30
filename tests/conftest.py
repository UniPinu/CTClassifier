"""Shared fixtures. Data tests skip themselves when the CSVs or cubes are not on this machine."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def need(*paths):
    """Skip the test unless every path (relative to the repo root) exists."""
    missing = [p for p in paths if not (ROOT / p).exists()]
    if missing:
        pytest.skip(f"not on this machine: {', '.join(missing)}")


@pytest.fixture
def toy_tracks():
    """One cancer track over T0-T2, one benign track over T1-T2 (anchor T2 for both)."""
    rows = [(tid, pid, lab, 2, yr, "val") for tid, pid, lab, yrs in
            [("a", 1, 1, (0, 1, 2)), ("b", 2, 0, (1, 2))] for yr in yrs]
    return pd.DataFrame(rows, columns=["track_id", "pid", "label", "anchor_yr", "study_yr", "split"])
