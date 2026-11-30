"""The patient registry: one row per NLST CT patient (26,254), stored as app_data/registry.parquet.

build() also caches what the patient page and the run engine need, so they never touch the IDC
index again:  app_data/tables/{prsn,ctab,ctabc,canc,series,sybil}.parquet
"""
import json
import logging
import threading
import time

import numpy as np
import pandas as pd

from . import paths

USABLE_COLS = ["pid", "study_yr", "SeriesInstanceUID", "SliceThickness", "instanceCount", "series_size_MB",
               "ConvolutionKernel", "Manufacturer", "ManufacturerModelName", "PixelSpacing_row_mm", "Rows", "Columns"]
PRED_ORDER = ["k3", "k2", "k1", "k2_early", "k3_plain"]   # which tracker predictions give the table's score

_lock = threading.Lock()
_cache: dict = {}


def years(values) -> str:
    return " ".join(f"T{int(y)}" for y in sorted(set(int(v) for v in values)))


def _num(df):
    """NLST codes like '.N' / '' -> NaN; keep strings where a column is truly text."""
    out = df.copy()
    for c in out.columns:
        conv = pd.to_numeric(out[c], errors="coerce")
        if conv.notna().sum() >= 0.5 * out[c].astype(str).str.strip().ne("").sum():
            out[c] = conv
    return out


# ---------- 1. Source tables -------------------------------------------------------------------

def build_tables(log=print):
    """IDC index + clinical tables -> app_data/tables/*.parquet (about 10 s, all local)."""
    logging.disable(logging.INFO)
    from idc_index import IDCClient
    client = IDCClient()
    client.fetch_index("ct_index")
    client.fetch_index("clinical_index")
    log("IDC index loaded")

    idx = client.index[(client.index["collection_id"] == "nlst")]
    ct = idx[idx["Modality"] == "CT"].merge(client.ct_index, on="SeriesInstanceUID", how="left")
    ct = ct.assign(pid=ct["PatientID"].astype(int),
                   study_yr=pd.to_datetime(ct["StudyDate"]).dt.year - 1999)
    usable = (~ct["ImageType"].astype(str).str.contains("LOCALIZER")          # same filters as step 1
              & (ct["instanceCount"] >= 50)
              & ~ct["transfer_syntax_name"].astype(str).str.contains("JPEG"))
    ct = ct.assign(usable=usable)
    series = ct[USABLE_COLS + ["usable"]].copy()
    for c in ("ConvolutionKernel", "Manufacturer", "ManufacturerModelName"):
        series[c] = series[c].map(lambda v: ", ".join(map(str, v)) if isinstance(v, (list, tuple, np.ndarray))
                                  else ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)))
    series.to_parquet(paths.TABLES / "series.parquet", index=False)
    log(f"{len(series):,} CT series, {series['usable'].sum():,} usable, {series['pid'].nunique():,} patients")

    sr = idx[idx["analysis_result_id"] == "nlst_sybil"]
    sybil = pd.DataFrame({"pid": sr["PatientID"].astype(int),
                          "study_yr": pd.to_datetime(sr["StudyDate"]).dt.year - 1999}).drop_duplicates()
    # slices / lesions per annotated series, from annotations.json when present
    ann_rows = []
    if paths.ANNOTATIONS.exists():
        ann = json.loads(paths.ANNOTATIONS.read_text())
        uid_map = ct.set_index("SeriesInstanceUID")[["pid", "study_yr"]]
        uid_map = uid_map[~uid_map.index.duplicated()]
        for uid, slices in ann.items():
            n_slices = sum(1 for b in slices.values() if b)
            if not n_slices or uid not in uid_map.index:
                continue
            p, y = uid_map.loc[uid]
            ann_rows.append({"pid": int(p), "study_yr": int(y), "SeriesInstanceUID": uid, "n_slices": n_slices,
                             "n_boxes": sum(len(b) for b in slices.values())})
    ann_df = pd.DataFrame(ann_rows, columns=["pid", "study_yr", "SeriesInstanceUID", "n_slices", "n_boxes"])
    sybil = pd.concat([sybil, ann_df[["pid", "study_yr"]]]).drop_duplicates()
    sybil = sybil.merge(ann_df, on=["pid", "study_yr"], how="left")
    sybil.to_parquet(paths.TABLES / "sybil.parquet", index=False)
    log(f"Sybil boxes: {sybil['pid'].nunique()} patients, {len(sybil)} screenings")

    for name in ("nlst_prsn", "nlst_ctab", "nlst_ctabc", "nlst_canc"):
        t = client.get_clinical_table(name).drop(columns=["dicom_patient_id", "source_batch", "dataset_version"],
                                                 errors="ignore")
        t = _num(t)
        t["pid"] = pd.to_numeric(t["pid"], errors="coerce").astype("Int64")
        for c in t.columns:
            if t[c].dtype == object:
                t[c] = t[c].astype(str)
        t.to_parquet(paths.TABLES / f"{name.split('_')[1]}.parquet", index=False)
    log("clinical tables cached")


def table(name) -> pd.DataFrame:
    f = paths.TABLES / f"{name}.parquet"
    key = ("table", name)
    stamp = f.stat().st_mtime if f.exists() else None
    if key not in _cache or _cache[key][0] != stamp:
        if stamp is None:
            build_tables()
            stamp = f.stat().st_mtime
        _cache[key] = (stamp, pd.read_parquet(f))
    return _cache[key][1]


def read_csv(path, **kw):
    return pd.read_csv(path, on_bad_lines="skip", **kw) if path.exists() else None


def records(ctab=None) -> pd.DataFrame:
    """nlst_ctab rows a cube could be cut from: non-calcified nodule >= 4 mm, valid slice and diameter."""
    ctab = table("ctab") if ctab is None else ctab
    return ctab[(ctab["sct_ab_desc"] == 51) & ctab["sct_slice_num"].between(1, 998) & ctab["sct_long_dia"].notna()]


def chosen_series() -> pd.DataFrame:
    """One series per screening: cohort/scans.csv where the patient is in the cohort, else the
    thinnest usable series (ties: more slices), exactly like step1_cohort.pick_one_series."""
    series = table("series")
    u = series[series["usable"]]
    picked = u.sort_values(["SliceThickness", "instanceCount"], ascending=[True, False]) \
              .groupby(["pid", "study_yr"]).head(1)
    scans = read_csv(paths.COHORT_DIR / "scans.csv")
    if scans is not None:
        cohort = u[u["SeriesInstanceUID"].isin(scans["SeriesInstanceUID"])]
        picked = pd.concat([cohort, picked[~picked["pid"].isin(scans["pid"])]])
    return picked.drop(columns="usable").reset_index(drop=True)


def latest_scores() -> pd.DataFrame:
    """Per pid: Stage 1 score (newest cube) and tracker score, from the newest prediction files."""
    out = pd.DataFrame(columns=["pid", "score_tracker", "score_setting"])
    for setting in PRED_ORDER:
        for split in ("test", "val"):
            f = paths.MODEL_DIR / f"stage2_pred_{setting}_{split}.csv"
            if f.exists():
                d = pd.read_csv(f)
                d = d.assign(score_tracker=1 / (1 + np.exp(-d["tracker"])))
                g = d.groupby("pid")["score_tracker"].max().reset_index().assign(score_setting=setting)
                out = pd.concat([out, g[~g["pid"].isin(out["pid"])]])
    return out


# ---------- 2. The registry ----------------------------------------------------------------------

def build(log=print) -> pd.DataFrame:
    t0 = time.time()
    if not (paths.TABLES / "series.parquet").exists() or not (paths.TABLES / "ctabc.parquet").exists():
        build_tables(log)
    series, prsn, sybil = table("series"), table("prsn"), table("sybil")
    usable = series[series["usable"]]
    pids = pd.Index(sorted(series["pid"].unique()), name="pid")
    reg = pd.DataFrame(index=pids)

    scr = usable.groupby("pid")["study_yr"].apply(lambda s: sorted(set(int(v) for v in s)))
    reg["screen_list"] = scr.reindex(pids).apply(lambda v: v if isinstance(v, list) else [])
    reg["n_screens"] = reg["screen_list"].str.len()
    reg["years"] = reg["screen_list"].apply(lambda v: " ".join(f"T{y}" for y in v))

    p = prsn.drop_duplicates("pid").set_index("pid")
    p.index = p.index.astype(int)
    p = p.reindex(pids)
    reg["cancer"] = p["can_scr"].fillna(0).gt(0)
    reg["dx_year"] = p["cancyr"].astype("Float64").astype("Int64")
    reg["dx_days"] = p["candx_days"].astype("Float64").astype("Int64")

    sy = sybil.groupby("pid")["study_yr"].apply(lambda s: sorted(set(int(v) for v in s)))
    reg["box_list"] = sy.reindex(pids).apply(lambda v: v if isinstance(v, list) else [])
    reg["sybil_years"] = reg["box_list"].apply(lambda v: " ".join(f"T{y}" for y in v))

    rec = records()
    rec = rec.assign(pid=rec["pid"].astype(int))
    reg["n_records"] = rec.groupby("pid").size().reindex(pids).fillna(0).astype(int)
    rl = rec.groupby("pid")["study_yr"].apply(lambda s: sorted(set(int(v) for v in s)))
    reg["record_list"] = rl.reindex(pids).apply(lambda v: v if isinstance(v, list) else [])
    reg["record_years"] = reg["record_list"].apply(lambda v: " ".join(f"T{y}" for y in v))

    patients = read_csv(paths.COHORT_DIR / "patients.csv")
    reg["cohort_role"], reg["split"] = "—", "—"
    if patients is not None:
        pt = patients.set_index("pid").reindex(pids)
        reg.loc[pt["label"].notna(), "cohort_role"] = np.where(pt.loc[pt["label"].notna(), "label"] == 1,
                                                               "case", "control")
        reg.loc[pt["split"].notna(), "split"] = pt.loc[pt["split"].notna(), "split"]

    index = read_csv(paths.PATCH_DIR / "index.csv")
    tracks = read_csv(paths.TRACK_DIR / "tracks.csv")
    reg["n_patches"] = index.groupby("pid").size().reindex(pids).fillna(0).astype(int) if index is not None else 0
    reg["n_tracks"] = tracks.groupby("pid")["track_id"].nunique().reindex(pids).fillna(0).astype(int) \
        if tracks is not None else 0

    def anchor(r):   # newest usable screening with a box or a valid record
        loc = set(r["box_list"]) | set(r["record_list"])
        cand = [y for y in r["screen_list"] if y in loc]
        return max(cand) if cand else None

    reg["anchor_year"] = reg.apply(anchor, axis=1).astype("Int64")
    reg["stage1_valid"] = (reg["n_screens"] >= 1) & reg["anchor_year"].notna()
    reg["n_screens_to_anchor"] = [sum(1 for y in s if a is not pd.NA and y <= a) if a is not pd.NA else 0
                                  for s, a in zip(reg["screen_list"], reg["anchor_year"])]
    reg["stage2_valid"] = reg["stage1_valid"] & (reg["n_screens_to_anchor"] >= 2)
    reg["seen_in_training"] = reg["split"] == "train"

    sc = latest_scores()
    if len(sc):
        sc = sc.set_index(sc["pid"].astype(int))
        reg["score"] = sc["score_tracker"].astype(float).reindex(pids)
        reg["score_setting"] = sc["score_setting"].reindex(pids)
    else:
        reg["score"], reg["score_setting"] = np.nan, None

    reg = reg.reset_index()
    reg.to_parquet(paths.REGISTRY, index=False)
    n_case2 = int((reg["stage2_valid"] & (reg["box_list"].str.len() > 0)).sum())
    log(f"Registry: {len(reg):,} patients, {int(reg['stage1_valid'].sum()):,} stage1_valid, "
        f"{int(reg['stage2_valid'].sum()):,} stage2_valid ({n_case2} with boxes) in {time.time() - t0:.0f} s")
    _cache.pop("registry", None)
    return reg


def load() -> pd.DataFrame:
    with _lock:
        stamp = paths.REGISTRY.stat().st_mtime if paths.REGISTRY.exists() else None
        if stamp is None:
            build()
            stamp = paths.REGISTRY.stat().st_mtime
        if "registry" not in _cache or _cache["registry"][0] != stamp:
            _cache["registry"] = (stamp, pd.read_parquet(paths.REGISTRY))
        return _cache["registry"][1]


COMPACT = ["pid", "n_screens", "years", "cancer", "dx_year", "dx_days", "sybil_years", "n_records", "record_years",
           "cohort_role", "split", "n_patches", "n_tracks", "anchor_year", "stage1_valid", "stage2_valid",
           "seen_in_training", "score"]


def row(pid: int) -> dict | None:
    reg = load()
    r = reg[reg["pid"] == pid]
    if r.empty:
        return None
    return clean(r[COMPACT].iloc[0].to_dict())


def clean(d):
    """numpy / pandas scalars -> JSON-safe Python values (NaN / NA -> None)."""
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    if isinstance(d, np.ndarray):
        return [clean(v) for v in d.tolist()]
    if d is pd.NA or d is None:
        return None
    if isinstance(d, (np.bool_, bool)):
        return bool(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (float, np.floating)):
        return None if np.isnan(d) else float(d)
    return d


if __name__ == "__main__":
    build()
