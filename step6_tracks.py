"""
Step 6b - Locate each future-cohort lesion and follow it back in time (FUTURE.md).

Per participant, newest screening first, cases and controls with the SAME code:
  anchor      the blob finder (step 2's find_nodule) on the lesion's NLST record (slice, lobe,
              size). Not found -> the participant is left out (logged; the rate is reported by class).
  earlier     step 4a's registration (match: lung-centre shift + 48 mm template, +-20 mm search),
              then snapped to a blob the finder located from THAT year's records if one is within
              SNAP_MM ("known"), else the registered position ("aligned").
No box, no diagnosis date and no label is used to place any cube.

Writes: future/cubes/<pid>_T<yr>.npy   72^3 int16, cropped like step 2
        future/tracks.csv              one row per cube, the columns of tracks/tracks.csv + fold
        future/located.csv             per participant and year: records, how many were located
        future/failures.csv, future/done.txt (resumable)
Run   : python step6_tracks.py --limit 2     (quick trial)
        python step6_tracks.py               (all, 6 participants at a time)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage

import step4_sequences
from config import SNAP_MM, STORE, TMP_DIR
from runlog import RunLog
from step2_patches import LOBE_SIDE, append_csv, find_nodule
from step4_sequences import cut, load_scan, match
from step6_cohort import OUT

CUBES = OUT / "cubes"


def start():
    step4_sequences.TMP = TMP_DIR / "future"       # own scratch folder
    step4_sequences.start_worker()


def locate(vol, lungs, info, records):
    """Blob-finder position of every record of one screening (None where not found)."""
    midline = int(ndimage.center_of_mass(lungs)[2])
    out = []
    for r in records:
        z = info["number_to_z"].get(int(r["sct_slice_num"]))
        c = None if z is None else find_nodule(vol, lungs, midline, round(z * info["spacing"][0]),
                                               LOBE_SIDE.get(r["sct_epi_loc"], "any"), r["sct_long_dia"])
        out.append(None if c is None else np.array(c))
    return out


def run_patient(job):
    pid, rows, located, problems = job["pid"], [], [], []
    point, newer = {}, None
    for yr, uid in reversed(job["screens"]):
        try:
            vol, lungs, info = load_scan(uid)
            centre = np.array(ndimage.center_of_mass(lungs))
        except Exception as e:
            problems.append(f"T{yr} {uid}: {e}")
            if yr == job["anchor_yr"]:
                return rows, located, problems + ["anchor scan unreadable"]
            continue
        recs = job["records"].get(yr, [])
        pos = locate(vol, lungs, info, recs)
        found = [p for p in pos if p is not None]
        located.append({"pid": pid, "label": job["label"], "study_yr": yr, "n_records": len(recs),
                        "n_located": len(found)})
        if yr == job["anchor_yr"]:
            p = pos[job["lesion"]] if job["lesion"] is not None else None
            if p is None:
                return rows, located, problems + ["lesion not located at the anchor"]
            point[yr] = {"pos": p, "source": "known", "match": np.nan, "edge": False, "nearest_mm": 0.0}
        elif newer is not None and newer[0] in point:
            n_yr, n_vol, n_centre = newer
            p, score, edge = match(n_vol, vol, point[n_yr]["pos"], centre - n_centre)
            dist = [np.linalg.norm(p - f) for f in found]
            near = min(dist) if dist else np.nan
            source = "aligned"
            if dist and near <= SNAP_MM:
                p, source = found[int(np.argmin(dist))], "known"
            point[yr] = {"pos": p, "source": source, "match": score, "edge": edge, "nearest_mm": near}
        if yr in point:
            np.save(CUBES / f"{pid}_T{yr}.npy", cut(vol, point[yr]["pos"], STORE))
            newer = (yr, vol, centre)
    for yr, p in sorted(point.items()):
        z, y, x = (int(v) for v in p["pos"])
        rows.append({"track_id": f"{pid}_0", "pid": pid, "label": job["label"], "anchor_yr": job["anchor_yr"],
                     "study_yr": yr, "source": p["source"], "match": p["match"], "edge": p["edge"],
                     "nearest_mm": p["nearest_mm"], "z": z, "y": y, "x": x, "file": f"{pid}_T{yr}.npy",
                     "split": "future", "fold": job["fold"]})
    return rows, located, problems


def safe(job):
    try:
        return job["pid"], *run_patient(job)
    except Exception as e:
        return job["pid"], [], [], [f"participant failed: {e}"]


def jobs():
    cohort = pd.read_csv(OUT / "cohort.csv")
    screens = pd.read_csv(OUT / "screens.csv")
    records = pd.read_csv(OUT / "records.csv")
    out = []
    for r in cohort.itertuples():
        rec = records[records.pid == r.pid]
        by_yr = {int(y): g.to_dict("records") for y, g in rec.groupby("study_yr")}
        at = by_yr.get(r.anchor_yr, [])
        lesion = next((i for i, x in enumerate(at) if int(x["sct_slice_num"]) == r.slice
                       and float(x["sct_long_dia"]) == r.long_dia), None)
        s = screens[screens.pid == r.pid].sort_values("study_yr")
        out.append({"pid": int(r.pid), "label": int(r.label), "anchor_yr": int(r.anchor_yr), "fold": int(r.fold),
                    "screens": list(zip(s.study_yr.astype(int), s.SeriesInstanceUID)),
                    "records": by_yr, "lesion": lesion})
    return sorted(out, key=lambda j: -j["label"])                     # cases first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run = RunLog(split="future")
    CUBES.mkdir(parents=True, exist_ok=True)
    done_file = OUT / "done.txt"
    done = set(map(int, done_file.read_text().split())) if done_file.exists() else set()
    todo = [j for j in jobs() if j["pid"] not in done][:args.limit]
    print(f"{len(todo)} participants to go, {sum(len(j['screens']) for j in todo)} downloads", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=start) as pool:
        for n, (pid, rows, located, problems) in enumerate(pool.map(safe, todo), start=1):
            append_csv(OUT / "tracks.csv", rows)
            append_csv(OUT / "located.csv", located)
            append_csv(OUT / "failures.csv", [{"pid": pid, "problem": p} for p in problems])
            with open(done_file, "a") as f:
                f.write(f"{pid}\n")
            print(f"[{n}/{len(todo)}] pid {pid}: {len(rows)} cubes, {len(problems)} problems"
                  + (f" ({problems[-1]})" if problems else ""), flush=True)
    run.done([OUT / "tracks.csv", OUT / "located.csv"], notes=f"{len(todo)} participants")


if __name__ == "__main__":
    main()
