"""
Step 6a - The future-cancer cohort (FUTURE.md): pre-diagnosis nodules of NEW participants.

Question: does a nodule's history predict a LATER lung cancer better than its newest scan?

Only NLST participants who are in no earlier set (cohort/, patches/extra/) are used, so every
number of step 6 is on data no model has seen. Cases and controls are chosen and located in
exactly the same way: from NLST's own nodule records (nlst_ctab, code 51), never from boxes.

  cases     lung cancer diagnosed (candx_days); >= 2 usable CT screenings before the diagnosis;
            a code-51 record in the cancer's lobe (nlst_prsn loc* = 1) at a pre-diagnosis screening.
            Anchor = the newest such screening that has an earlier usable screening.
            Lesion = the largest same-lobe record at the anchor.
  controls  never diagnosed (can_scr 0, no candx_days), cancer-free >= CONTROL_MARGIN after the
            anchor; >= 2 usable screenings up to the anchor; a code-51 record at the anchor.
            Anchor = the newest screening with a record that has an earlier usable screening.
            Lesion = the largest record at the anchor.
            Frequency-matched to the cases, CONTROLS_PER_CASE : 1, on (anchor year, size bin), so
            lesion size and year carry no label: the controls are HARD negatives by construction.
  folds     5, by participant, stratified by label (FOLDS).

Writes: future/cohort.csv    one row per participant: pid, label, anchor_yr, lesion record, lobe,
                             days_to_dx, can_scr, fold
        future/screens.csv   usable thinnest series per screening, up to the anchor
        future/records.csv   every code-51 record of these participants up to the anchor (for snapping)
Run   : python step6_cohort.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import COHORT_DIR, PATCH_DIR, ROOT, SEED

OUT = ROOT / "future"
TABLES = ROOT / "app_data" / "tables"
CONTROLS_PER_CASE = 3
CONTROL_MARGIN = 3 * 365            # days cancer-free after the anchor screening
FOLDS = 5
SIZE_BINS = [4, 6, 8, 12, 20, 1000]  # mm, for matching (code 51 is >= 4 mm)
LOBE = {1: "locrup", 2: "locrmid", 3: "locrlow", 4: "loclup", 5: "loclin", 6: "locllow"}


def load():
    prsn = pd.read_parquet(TABLES / "prsn.parquet").apply(pd.to_numeric, errors="coerce")
    ctab = pd.read_parquet(TABLES / "ctab.parquet")[["pid", "study_yr", "sct_ab_desc", "sct_slice_num",
                                                      "sct_epi_loc", "sct_long_dia"]].apply(pd.to_numeric, errors="coerce")
    series = pd.read_parquet(TABLES / "series.parquet")
    usable = series[series.usable].sort_values(["SliceThickness", "instanceCount"], ascending=[True, False])
    thinnest = usable.groupby(["pid", "study_yr"]).head(1)[["pid", "study_yr", "SeriesInstanceUID", "series_size_MB"]]
    rec = ctab[(ctab.sct_ab_desc == 51) & ctab.sct_slice_num.between(1, 998) & ctab.sct_long_dia.notna()
               & ctab.study_yr.isin([0, 1, 2])].astype({"pid": int, "study_yr": int})
    return prsn.astype({"pid": int}), rec, thinnest.astype({"pid": int, "study_yr": int})


def already_used():
    used = set(pd.read_csv(COHORT_DIR / "patients.csv").pid)
    extra = PATCH_DIR / "extra" / "sample.csv"
    if extra.exists():
        used |= set(pd.read_csv(extra).pid)
    return used


def anchors(prsn, rec, thinnest, label):
    """One candidate per participant: newest screening with a qualifying record and an earlier usable scan."""
    have = thinnest.groupby("pid").study_yr.apply(set).to_dict()
    p = prsn.set_index("pid")
    rows = []
    for pid, g in rec[rec.pid.isin(p.index)].groupby("pid"):
        r = p.loc[pid]
        scans = have.get(pid, set())
        for yr in sorted(g.study_yr.unique(), reverse=True):
            day = r[f"scr_days{yr}"]
            if yr not in scans or np.isnan(day) or not any(y < yr for y in scans):
                continue
            cand = g[g.study_yr == yr]
            if label == 1:
                if not day < r.candx_days:                               # before the diagnosis only
                    continue
                cand = cand[[r.get(LOBE.get(int(l), ""), 0) == 1 if l == l else False for l in cand.sct_epi_loc]]
            elif not r.canc_free_days >= day + CONTROL_MARGIN:
                continue
            if cand.empty:
                continue
            les = cand.sort_values("sct_long_dia", ascending=False).iloc[0]
            rows.append({"pid": pid, "label": label, "anchor_yr": int(yr), "slice": int(les.sct_slice_num),
                         "lobe": int(les.sct_epi_loc) if les.sct_epi_loc == les.sct_epi_loc else -1,
                         "long_dia": float(les.sct_long_dia), "n_scans": sum(y <= yr for y in scans),
                         "days_to_dx": float(r.candx_days - day) if label else np.nan,
                         "can_scr": r.can_scr})
            break
    return pd.DataFrame(rows)


def main():
    prsn, rec, thinnest = load()
    used = already_used()
    fresh = prsn[~prsn.pid.isin(used)]
    case_pool = fresh[fresh.candx_days.notna()]
    ctrl_pool = fresh[(fresh.can_scr == 0) & fresh.candx_days.isna()]
    cases = anchors(case_pool, rec, thinnest, 1)
    ctrls = anchors(ctrl_pool, rec, thinnest, 0)
    for d in (cases, ctrls):
        d["size_bin"] = pd.cut(d.long_dia.astype(float), SIZE_BINS, right=False,
                               labels=[f"{lo}-{hi}" for lo, hi in zip(SIZE_BINS, SIZE_BINS[1:])]).astype(str)
    print(f"eligible: {len(cases)} cases, {len(ctrls)} controls (fresh participants only)")

    rng = np.random.default_rng(SEED)
    picked = []
    for (yr, b), g in cases.groupby(["anchor_yr", "size_bin"]):
        pool = ctrls[(ctrls.anchor_yr == yr) & (ctrls.size_bin == b)]
        n = min(len(pool), CONTROLS_PER_CASE * len(g))
        picked.append(pool.iloc[rng.choice(len(pool), n, replace=False)])
        if n < CONTROLS_PER_CASE * len(g):
            print(f"  only {n} controls for {len(g)} cases at T{yr}, {b} mm")
    cohort = pd.concat([cases, *picked]).reset_index(drop=True)
    cohort["fold"] = -1
    for f, (_, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(cohort, cohort.label)):
        cohort.loc[te, "fold"] = f

    OUT.mkdir(exist_ok=True)
    cohort.to_csv(OUT / "cohort.csv", index=False)
    anchor = cohort.set_index("pid").anchor_yr
    scr = thinnest[thinnest.pid.isin(anchor.index)]
    scr = scr[scr.study_yr <= scr.pid.map(anchor)].sort_values(["pid", "study_yr"])
    scr.to_csv(OUT / "screens.csv", index=False)
    r = rec[rec.pid.isin(anchor.index)]
    r[r.study_yr <= r.pid.map(anchor)].to_csv(OUT / "records.csv", index=False)

    print(f"\nfuture/cohort.csv: {len(cohort)} participants ({int(cohort.label.sum())} cases)")
    print(pd.crosstab(cohort.label, cohort.anchor_yr, margins=True))
    print(pd.crosstab(cohort.label, cohort.size_bin))
    c = cohort[cohort.label == 1]
    print("cases, years from anchor to diagnosis:",
          pd.cut(c.days_to_dx / 365.25, [0, 1, 2, 4, 20]).value_counts().sort_index().to_dict())
    print(f"screens to download: {len(scr)} ({scr.series_size_MB.sum() / 1000:.0f} GB streamed, cubes only kept)")


if __name__ == "__main__":
    main()
