"""
Step 5 - Size-matched controls (TESTING.md 6.6), as an EVALUATION-ONLY set.

The cohort's controls have mostly 4-8 mm nodules, so benign sizes barely overlap the cancers'.
Here NEW NLST controls (not in the cohort, same eligibility as step 1: never diagnosed, cancer-free
>= 1 year after the last screening) with a recorded nodule >= 8 mm are sampled stratified by
their largest nodule (8-12, 12-20, >= 20 mm). For each, the screening with that nodule is cut
exactly like step 2 (thinnest usable series, the same blob finder, the same crop). Stage 1 is not
retrained: these patches only test whether it still separates cancers from benign nodules of
overlapping size. They never enter training, validation or test.

Reads : app_data/tables/{prsn,ctab,series}.parquet, cohort/patients.csv
Writes: patches/extra/*.npy, patches/extra/index.csv, failures.csv, done.txt, sample.csv
Run   : python step5_extra_controls.py            (~150 downloads)
"""
import argparse
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import step2_patches
from config import COHORT_DIR, PATCH_DIR, ROOT, SEED, TMP_DIR
from runlog import RunLog

OUT = PATCH_DIR / "extra"
TABLES = ROOT / "app_data" / "tables"
BINS = [(8, 12), (12, 20), (20, 100)]
client = None


def start():
    global client
    import logging
    from idc_index import IDCClient
    logging.disable(logging.INFO)
    step2_patches.PATCH_DIR = OUT                        # crop into patches/extra/, same code
    step2_patches.TMP_DIR = TMP_DIR / "extra"
    client = IDCClient()


def work(job):
    scan, nodules = job
    try:
        rows, problems = step2_patches.process_scan(scan, None, nodules, client,
                                                    np.random.default_rng(SEED + int(scan.pid)))
    except Exception as e:
        rows, problems = [], [f"scan failed: {e}"]
    return scan, rows, problems


def sample(per_bin):
    prsn = pd.read_parquet(TABLES / "prsn.parquet").astype({"pid": int})
    ctab = pd.read_parquet(TABLES / "ctab.parquet")[["pid", "study_yr", "sct_ab_desc", "sct_slice_num",
                                                      "sct_epi_loc", "sct_long_dia"]].apply(pd.to_numeric, errors="coerce")
    series = pd.read_parquet(TABLES / "series.parquet")
    last = prsn[["scr_days0", "scr_days1", "scr_days2"]].max(axis=1)
    ok = (prsn.can_scr == 0) & prsn.candx_days.isna() & (prsn.canc_free_days >= last + 365)
    cohort = set(pd.read_csv(COHORT_DIR / "patients.csv").pid)
    pool = set(prsn.loc[ok, "pid"]) - cohort
    nod = ctab[(ctab.sct_ab_desc == 51) & ctab.sct_slice_num.between(1, 998) & ctab.sct_long_dia.notna()
               & ctab.pid.isin(pool)].astype({"pid": int, "study_yr": int})
    usable = series[series.usable].sort_values(["SliceThickness", "instanceCount"], ascending=[True, False])
    thinnest = usable.groupby(["pid", "study_yr"]).head(1)
    biggest = nod.sort_values("sct_long_dia", ascending=False).groupby("pid").head(1)
    biggest = biggest.merge(thinnest[["pid", "study_yr", "SeriesInstanceUID", "series_size_MB"]],
                            on=["pid", "study_yr"])
    picks = []
    for lo, hi in BINS:
        g = biggest[(biggest.sct_long_dia >= lo) & (biggest.sct_long_dia < hi)]
        picks.append(g.sample(min(per_bin, len(g)), random_state=SEED).assign(bin=f"{lo}-{hi}"))
    picks = pd.concat(picks)
    print("eligible new controls with a nodule >= 8 mm per bin: " +
          ", ".join(f"{lo}-{hi}: {((biggest.sct_long_dia >= lo) & (biggest.sct_long_dia < hi)).sum()}" for lo, hi in BINS))
    return picks, nod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bin", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run = RunLog(split="extra")
    OUT.mkdir(parents=True, exist_ok=True)
    picks, nod = sample(args.per_bin)
    picks.to_csv(OUT / "sample.csv", index=False)
    done = set((OUT / "done.txt").read_text().split()) if (OUT / "done.txt").exists() else set()
    jobs = []
    for r in picks.to_dict("records"):
        r = SimpleNamespace(**r)                         # picklable for the worker processes
        if r.SeriesInstanceUID in done:
            continue
        n = nod[(nod.pid == r.pid) & (nod.study_yr == r.study_yr)].assign(SeriesInstanceUID=r.SeriesInstanceUID)
        jobs.append((r, n))
    print(f"{len(picks)} sampled, {len(jobs)} scans to cut", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=start) as pool:
        for i, (scan, rows, problems) in enumerate(pool.map(work, jobs), start=1):
            for row in rows:
                row.update(split="extra", bin=scan.bin)
            step2_patches.append_csv(OUT / "index.csv", rows)
            step2_patches.append_csv(OUT / "failures.csv", [{"pid": scan.pid, "problem": p} for p in problems])
            with open(OUT / "done.txt", "a") as f:
                f.write(scan.SeriesInstanceUID + "\n")
            print(f"[{i}/{len(jobs)}] pid {scan.pid} ({scan.bin} mm): {len(rows)} patches, "
                  f"{len(problems)} problems", flush=True)
    run.done([OUT / "index.csv", OUT / "sample.csv"], notes="size-matched extra controls, evaluation only")


if __name__ == "__main__":
    main()
