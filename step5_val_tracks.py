"""
Step 5 - Aligned-only and realistic one-year-early tracks, VALIDATION participants only (TESTING.md 5.3).

One pass over every val participant with tracks (their scans up to the newest known lesion):

1. The tracks of step 4a are walked back again with the same code and the same rules, and every
   position is compared with tracks/tracks.csv (a reproducibility check: `same_as_step4`).
2. Each track also carries two alternative position chains, walked from their OWN previous
   position:  snap 0  = registration only, never snapped to a known lesion ("aligned-only": both
                        classes are localised the same way, as they would be in practice)
              snap 10 = snapped only to known lesions within 10 mm
   With step 4a's snap 15 this is the snap 0 / 10 / 15 sensitivity test of TESTING.md 10.
   The anchor cube is the same in every chain (it is the known lesion).
3. Realistic one-year-early: at T1 of every participant with a T2-anchored track, the step 2 blob
   finder runs on that year's NLST nodule records (nlst_ctab code 51), for cases and controls
   alike. Each blob is walked back to T0 by registration only. Labels afterwards: a control's blob
   is benign; a case's blob within SNAP_MM of the cancer track's T1 position is the cancer; other
   blobs of cases are left out (not known to be benign or cancer).

Reads : cohort/, patches/index.csv, tracks/tracks.csv, app_data/tables/ctab.parquet (nlst_ctab)
Writes: tracks/val_extra/*.npy, tracks/val_extra/alt.csv, tracks/val_extra/realistic.csv,
        tracks/val_extra/failures.csv, tracks/val_extra/done.txt (resumable)
Run   : python step5_val_tracks.py               (~660 downloads, 6 at a time)
        python step5_val_tracks.py --limit 3     (quick trial)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage

from config import ROOT, SNAP_MM, STORE, TRACK_DIR
from runlog import RunLog
from step2_patches import LOBE_SIDE, append_csv, find_nodule
from step4_sequences import cut, load_scan, make_jobs, match, start_worker

OUT = TRACK_DIR / "val_extra"
ALT = (0, 10)


def nearest(pos, known):
    d = [np.linalg.norm(pos - np.array(k)) for k, _ in known]
    return (min(d), int(np.argmin(d))) if d else (np.nan, None)


def run_patient(job):
    pid, tracks, problems, blobs = job["pid"], [], [], []
    newer = None
    for yr, uid in reversed(job["screens"]):
        try:
            vol, lungs, info = load_scan(uid)
            centre = np.array(ndimage.center_of_mass(lungs))
        except Exception as e:
            problems.append(f"T{yr} {uid}: {e}")
            continue
        known = job["known"].get(yr, [])
        claimed = set()
        if newer is not None:
            n_yr, n_vol, n_centre = newer
            shift = centre - n_centre
            for t in tracks:
                if n_yr not in t["points"]:
                    continue
                start = t["points"][n_yr]["pos"]
                pos, score, edge = match(n_vol, vol, start, shift)        # exactly as step 4a
                raw = pos
                dist, i = nearest(pos, known)
                source = "aligned"
                if i is not None and dist <= SNAP_MM:
                    pos, source = np.array(known[i][0]), "known"
                    claimed.add(i)
                t["points"][yr] = {"pos": pos, "source": source, "nearest_mm": dist}
                for s in ALT:                                             # alternative chains
                    prev = t["alt"][s].get(n_yr)
                    if prev is None:
                        continue
                    if np.array_equal(prev["pos"], start):
                        p2, sc2 = raw, score                               # same start: same match
                    else:
                        p2, sc2, _ = match(n_vol, vol, prev["pos"], shift)
                    d2, i2 = nearest(p2, known)
                    src2 = "aligned"
                    if s and i2 is not None and d2 <= s:
                        p2, src2 = np.array(known[i2][0]), "known"
                    t["alt"][s][yr] = {"pos": p2, "source": src2, "nearest_mm": d2, "match": sc2}
            for b in blobs:                                               # realistic: T1 -> T0
                if n_yr in b["points"] and yr not in b["points"]:
                    p, sc, _ = match(n_vol, vol, b["points"][n_yr], shift)
                    b["points"][yr] = p
        for i, (k, label) in enumerate(known):
            if i not in claimed:
                p0 = {"pos": np.array(k), "source": "known", "nearest_mm": 0.0}
                tracks.append({"anchor": yr, "label": label, "points": {yr: p0},
                               "alt": {s: {yr: {**p0, "match": np.nan}} for s in ALT}})

        if yr == 1 and job["real"]:                                       # realistic one-year-early
            midline = int(ndimage.center_of_mass(lungs)[2])
            for k, r in enumerate(job["records"]):
                z = info["number_to_z"].get(int(r["sct_slice_num"]))
                c = None if z is None else find_nodule(vol, lungs, midline, round(z * info["spacing"][0]),
                                                       LOBE_SIDE.get(r["sct_epi_loc"], "any"), r["sct_long_dia"])
                blobs.append({"record": k, "long_dia": r["sct_long_dia"], "found": c is not None,
                              "points": {1: np.array(c)} if c is not None else {}})

        for no, t in enumerate(tracks):
            for s in ALT:
                if yr in t["alt"][s] and yr != t["anchor"]:
                    np.save(OUT / f"{pid}_{no}_T{yr}_s{s}.npy", cut(vol, t["alt"][s][yr]["pos"], STORE))
        for b in blobs:
            if yr in b["points"]:
                np.save(OUT / f"{pid}_real{b['record']}_T{yr}.npy", cut(vol, b["points"][yr], STORE))
        newer = (yr, vol, centre)

    alt_rows = []
    for no, t in enumerate(tracks):
        for s in ALT + (15,):
            chain = t["points"] if s == 15 else t["alt"][s]
            for yr, p in sorted(chain.items()):
                z, y, x = (int(v) for v in p["pos"])
                alt_rows.append({"track_id": f"{pid}_{no}", "pid": pid, "label": t["label"],
                                 "anchor_yr": t["anchor"], "study_yr": yr, "snap": s, "source": p["source"],
                                 "nearest_mm": p["nearest_mm"], "z": z, "y": y, "x": x,
                                 "file": (f"{pid}_{no}_T{yr}.npy" if s == 15 or yr == t["anchor"]
                                          else f"val_extra/{pid}_{no}_T{yr}_s{s}.npy")})
    # which blob is the cancer: within SNAP_MM of a T2-anchored cancer track's T1 position
    cancer_t1 = [t["points"][1]["pos"] for t in tracks if t["label"] == 1 and t["anchor"] == 2 and 1 in t["points"]]
    real_rows = []
    for b in blobs:
        row = {"pid": pid, "case": job["label"], "record": b["record"], "long_dia": b["long_dia"],
               "found": b["found"]}
        if b["found"]:
            d = min([np.linalg.norm(b["points"][1] - c) for c in cancer_t1], default=np.nan)
            row.update(dist_to_cancer_mm=d, has_t0=0 in b["points"],
                       file_t1=f"val_extra/{pid}_real{b['record']}_T1.npy",
                       file_t0=f"val_extra/{pid}_real{b['record']}_T0.npy" if 0 in b["points"] else "")
        real_rows.append(row)
    return job["pid"], alt_rows, real_rows, problems


def safe(job):
    try:
        return run_patient(job)
    except Exception as e:
        return job["pid"], [], [], [f"patient failed: {e}"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run = RunLog(split="val")
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    val_pids = set(tracks.loc[tracks["split"] == "val", "pid"])
    t2 = set(tracks.loc[(tracks["split"] == "val") & (tracks["anchor_yr"] == 2), "pid"])
    ctab = pd.read_parquet(ROOT / "app_data" / "tables" / "ctab.parquet")
    ctab = ctab[["pid", "study_yr", "sct_ab_desc", "sct_slice_num", "sct_epi_loc", "sct_long_dia"]] \
        .apply(pd.to_numeric, errors="coerce")
    rec = ctab[(ctab.sct_ab_desc == 51) & ctab.sct_slice_num.between(1, 998) & ctab.sct_long_dia.notna()
               & (ctab.study_yr == 1)]
    jobs = [j for j in make_jobs() if j["pid"] in val_pids]
    for j in jobs:
        j["real"] = j["pid"] in t2
        j["records"] = rec[rec.pid == j["pid"]].to_dict("records") if j["real"] else []
    OUT.mkdir(parents=True, exist_ok=True)
    done_file = OUT / "done.txt"
    done = set(map(int, done_file.read_text().split())) if done_file.exists() else set()
    todo = [j for j in jobs if j["pid"] not in done][:args.limit]
    print(f"{len(jobs)} val participants with tracks, {len(todo)} to go, "
          f"{sum(len(j['screens']) for j in todo)} downloads", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        for n, (pid, alt_rows, real_rows, problems) in enumerate(pool.map(safe, todo), start=1):
            append_csv(OUT / "alt.csv", alt_rows)
            append_csv(OUT / "realistic.csv", real_rows)
            append_csv(OUT / "failures.csv", [{"pid": pid, "problem": p} for p in problems])
            with open(done_file, "a") as f:
                f.write(f"{pid}\n")
            print(f"[{n}/{len(todo)}] pid {pid}: {len(alt_rows)} positions, {len(real_rows)} T1 records, "
                  f"{len(problems)} problems", flush=True)
    run.done([OUT / "alt.csv", OUT / "realistic.csv"], notes=f"{len(todo)} val participants")


if __name__ == "__main__":
    main()
