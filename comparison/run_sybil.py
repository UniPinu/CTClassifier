"""
Comparison, step 1 - Score our cohort's scans with the published Sybil ensemble.

Only patients in SYBIL'S OWN TEST SPLIT are scored (sybil_test_pids.csv), because Sybil was
trained on the rest of NLST. Scans are streamed: downloaded, scored, deleted.
Sybil needs its own Python (3.8-3.10): set SYBIL_PYTHON to that interpreter.

Reads : cohort/, patches/index.csv, comparison/sybil_test_pids.csv
Writes: comparison/sybil_scores.csv      one row per scan: 6 yearly risks (risk1 = within 1 year)
Run   : python comparison/run_sybil.py   (resumable; our val + test scans come first)
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from config import COHORT_DIR, PATCH_DIR, TMP_DIR   # noqa: E402
from step2_patches import download                  # noqa: E402

BOX, OUT = TMP_DIR / "sybil", HERE / "sybil_scores.csv"
MAX_WAITING = 10                                    # scans on disk at most


def scans_to_score():
    """Scans of Sybil-test patients that have at least one cancer or benign lesion patch."""
    pids = set(pd.read_csv(HERE / "sybil_test_pids.csv")["pid"])
    index = pd.read_csv(PATCH_DIR / "index.csv")
    index = index[index["pid"].isin(pids) & index["kind"].isin(["cancer", "benign"])]
    scans = index[["pid", "study_yr", "series_uid", "split"]].drop_duplicates()
    scans = scans.merge(pd.read_csv(COHORT_DIR / "scans.csv")[["SeriesInstanceUID", "instanceCount"]],
                        left_on="series_uid", right_on="SeriesInstanceUID")
    return scans.sort_values("split", key=lambda s: s.map({"test": 0, "val": 1, "train": 2}))


def start_worker():
    global client
    import logging
    from idc_index import IDCClient
    logging.disable(logging.INFO)
    client = IDCClient()


def fetch(job):
    """Runs in a worker process: download one scan and mark it READY for Sybil."""
    uid, n_files = job
    while len(list(BOX.glob("*/"))) >= MAX_WAITING:
        time.sleep(1)
    folder = BOX / uid
    for _ in range(2):                              # idc-index only logs a failed file: count them
        shutil.rmtree(folder, ignore_errors=True)
        try:
            folder.mkdir()
            download(client, uid, folder)
        except Exception:
            continue
        if len(list(folder.rglob("*.dcm"))) == n_files:
            (folder / "READY").touch()
            return None
    shutil.rmtree(folder, ignore_errors=True)
    return f"download failed: {uid}"


def main():
    shutil.rmtree(BOX, ignore_errors=True)          # leftovers of an interrupted run
    BOX.mkdir(parents=True)
    if not OUT.exists():
        OUT.write_text("series_uid,risk1,risk2,risk3,risk4,risk5,risk6,problem\n")
    done = set(pd.read_csv(OUT)["series_uid"])
    scans = scans_to_score()
    todo = scans[~scans["series_uid"].isin(done)]
    print(f"{len(scans)} scans, {len(todo)} still to score", flush=True)

    sybil = subprocess.Popen([os.environ["SYBIL_PYTHON"], "-B", str(HERE / "sybil_worker.py"), str(BOX), str(OUT)])
    jobs = list(zip(todo["series_uid"], todo["instanceCount"]))
    with ProcessPoolExecutor(6, initializer=start_worker) as pool:
        for i, problem in enumerate(pool.map(fetch, jobs), start=1):
            if problem:
                print(problem, flush=True)
            if i % 25 == 0:
                print(f"downloaded {i}/{len(jobs)}", flush=True)
    (BOX / "STOP").touch()
    sybil.wait()
    shutil.rmtree(BOX)


if __name__ == "__main__":
    main()
