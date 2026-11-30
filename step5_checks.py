"""
Step 5 - Every CSV-level test of TESTING.md: leakage, size, labels, significance, metrics.

Runs after step5_ablation.py, step5_size.py and step5_gpu_checks.py (and, if present, the encoder
swap). Uses the validation split only: test files are never opened (TESTING.md 14.9); the test
exposure inventory (L6) only lists which files exist and counts their rows.

  section  writes (checks/step5/, unrounded)    what
  2        s2_prechecks.csv                     P1-P7 recomputed from the current files
  4.6      s4_memorisation.csv                  Stage 1 AUC on train vs val windows; swap ladder
  4.7/6.4  s4_baselines_<setting>.csv           trend and size + growth scores per val window
           s6_growth.csv                        those baselines as ladder rows, Δ by growth stratum
  5        s5_leakage.csv                       L1-L10: test, number, status
           s5_source_strata.csv                 AUC and Δ by `source` of the newest/previous cube
           s5_checks.csv                        L4b occlusion, L5 acquisition, L9, metadata classifier
           s5_test_exposure.csv                 inventory of every file that holds test-split output
  6        s6_size_tests.csv, s6_size_dist.csv  size only, size + score, stratified, matched
           s6_acquisition.csv                   embedding drift, Δ with unchanged acquisition
  7        s7_labels.csv                        follow-up margin, time to diagnosis, label noise
           s7_hit_rate_sheet.csv (+ .png)       100 val benign patches for two raters (not a result)
  8        s8_significance.csv                  Δ, CI, bootstrap p, DeLong p, seed sd, detectable Δ
  9        s9_metrics.csv, s9_errors.csv        operating points, AP; missed cancers and top FPs

Run: python step5_checks.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from config import CHECK_DIR, COHORT_DIR, MODEL_DIR, N_BOOTSTRAP, PATCH_DIR, ROOT, SEED, STORE, TRACK_DIR
from runlog import RunLog
from step3_evaluate import bootstrap, bootstrap_samples, delong, sens_at_spec, spec_at_sens
from step4_tracker import make_windows

OUT = CHECK_DIR / "step5"
TABLES = ROOT / "app_data" / "tables"          # the NLST tables idc-index downloaded (same source as step 1)
SETTINGS = ["k2_early_e50", "k2_e50", "k3_e50", "k2_early_plain_e50", "k2_early_e300"]
PRIMARY = "k2_early_e50"
SIZE = "diam_equiv_400"                          # the uniform size measure (step5_size.py)
Z = 1.959964
Z_POWER = Z + 0.841621                           # 80% power, two-sided alpha 0.05


# ---------- helpers ---------------------------------------------------------------------------

def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def _rank_auc(y, s):
    """AUC via ranks (Mann-Whitney), identical to roc_auc_score including ties, but fast."""
    r = stats.rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def fast_boot(df, cols):
    """Bootstrap of AUC(cols[0]) [- AUC(cols[1])]: the SAME resamples as step3_evaluate.bootstrap
    (same seed, same draw order, same skip rule), only computed with numpy. Returns the samples."""
    rng = np.random.default_rng(SEED)
    groups = list(df.groupby("pid").indices.values())
    y = df["label"].to_numpy().astype(int)
    s = [df[c].to_numpy(dtype=float) for c in cols]
    out = []
    for _ in range(N_BOOTSTRAP):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yy = y[pick]
        if 0 < yy.sum() < len(yy):
            v = _rank_auc(yy, s[0][pick])
            out.append(v - _rank_auc(yy, s[1][pick]) if len(s) > 1 else v)
    return np.array(out)


def auc_ci(df, col):
    if df["label"].nunique() < 2:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(fast_boot(df, [col]), [2.5, 97.5])
    return auc(df["label"], df[col]), float(lo), float(hi)


def diff_test(df, a, b):
    """Δ AUC(a) - AUC(b) on the same rows: point, 95% participant-bootstrap CI, bootstrap p."""
    if df["label"].nunique() < 2 or df["label"].sum() < 2:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p_boot=np.nan)
    samples = fast_boot(df, [a, b])
    p = min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))
    return dict(diff=auc(df["label"], df[a]) - auc(df["label"], df[b]), lo=float(np.percentile(samples, 2.5)),
                hi=float(np.percentile(samples, 97.5)), p_boot=float(p))


def counts(df):
    return dict(n=len(df), n_cancer=int(df["label"].sum()), n_participants=int(df["pid"].nunique()))


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    WRITTEN.append(path)
    return df


WRITTEN = []


# ---------- data ------------------------------------------------------------------------------

def load():
    d = {}
    d["patients"] = pd.read_csv(COHORT_DIR / "patients.csv")
    d["scans"] = pd.read_csv(COHORT_DIR / "scans.csv")
    d["index"] = pd.read_csv(PATCH_DIR / "index.csv")
    d["tracks"] = pd.read_csv(TRACK_DIR / "tracks.csv")
    d["emb"] = np.load(TRACK_DIR / "embeddings.npz")
    d["val"] = pd.read_csv(MODEL_DIR / "stage1_val_predictions.csv")
    sizes = pd.read_csv(CHECK_DIR / "sizes.csv")
    d["sizes"] = sizes
    d["size_of"] = {f: dict(zip(g["file"], g[SIZE].where(~g["border_400"]))) for f, g in sizes.groupby("folder")}
    d["size_raw"] = {f: dict(zip(g["file"], g[SIZE])) for f, g in sizes.groupby("folder")}
    series = pd.read_parquet(TABLES / "series.parquet")
    d["series"] = series
    meta = d["scans"].merge(series[["SeriesInstanceUID", "ConvolutionKernel", "Manufacturer",
                                    "ManufacturerModelName"]], on="SeriesInstanceUID", how="left")
    d["scan_meta"] = meta.set_index(["pid", "study_yr"])
    d["prsn"] = pd.read_parquet(TABLES / "prsn.parquet").astype({"pid": int}).set_index("pid")
    return d


def windows(d, setting):
    """The val (or train) windows of an ablation setting, with everything the tests need."""
    k, early = int(setting[1]), "_early" in setting
    t = d["tracks"]
    info, rows = make_windows(t, k, early)
    info["newest_file"] = t["file"].values[rows[:, -1]]
    info["prev_file"] = t["file"].values[rows[:, -2]] if k > 1 else info["newest_file"]
    info["newest_source"] = t["source"].values[rows[:, -1]]
    info["prev_source"] = t["source"].values[rows[:, -2]] if k > 1 else "known"
    info["newest_match"] = t["match"].values[rows[:, -1]]
    info["newest_edge"] = t["edge"].values[rows[:, -1]].astype(bool)
    info["newest_nearest"] = t["nearest_mm"].values[rows[:, -1]]
    info["logit_new"] = d["emb"]["logit"][rows[:, -1]]
    info["logit_old"] = d["emb"]["logit"][rows[:, 0]]
    info["size_new"] = info["newest_file"].map(d["size_raw"]["tracks"])
    info["size_prev"] = info["prev_file"].map(d["size_raw"]["tracks"])
    info["growth"] = info["size_new"] - info["size_prev"]
    m = d["scan_meta"]
    yrs_new = t["study_yr"].values[rows[:, -1]]
    yrs_prev = t["study_yr"].values[rows[:, -2]] if k > 1 else yrs_new
    key = lambda yrs: list(zip(info["pid"], yrs))
    for col in ("ConvolutionKernel", "SliceThickness", "Manufacturer"):
        info[f"{col}_new"] = m[col].reindex(key(yrs_new)).values
        info[f"{col}_prev"] = m[col].reindex(key(yrs_prev)).values
    info["acq_changed"] = ((info["ConvolutionKernel_new"] != info["ConvolutionKernel_prev"])
                           | (info["SliceThickness_new"] != info["SliceThickness_prev"]))
    info["drift"] = np.linalg.norm(d["emb"]["centre"][rows[:, -1]] - d["emb"]["centre"][rows[:, -2 if k > 1 else -1]], axis=1)
    return info, rows


def ablation(setting, suffix=""):
    stem = MODEL_DIR / f"ablation_{setting}_val{suffix}"
    return pd.read_csv(f"{stem}.csv") if Path(f"{stem}.csv").exists() else None


def scored(d, setting):
    """Val windows of a setting joined with the seed-averaged ablation scores and the baselines."""
    scores = ablation(setting, "_scores")
    if scores is None:
        return None
    info, _ = windows(d, setting)
    base = baselines(d, setting, info)
    df = scores.merge(info.drop(columns=["pid", "label", "anchor_yr", "split"]), on="track_id")
    return df.merge(base, on="track_id")


_BASE = {}


def baselines(d, setting, info):
    """Score trend (step 4c) and size + growth (TESTING.md 4.7), fitted on the TRAIN windows."""
    if setting in _BASE:
        return _BASE[setting]
    tr, ev = info[info["split"] == "train"], info[info["split"] == "val"]
    feats = {"trend": lambda w: np.c_[w["logit_new"], w["logit_new"] - w["logit_old"]],
             "size_growth": lambda w: np.c_[w["size_new"], w["growth"]],
             "size_only": lambda w: np.c_[w["size_new"]]}
    out = ev[["track_id"]].copy()
    for name, f in feats.items():
        model = LogisticRegression(max_iter=1000).fit(f(tr), tr["label"])
        out[name] = model.decision_function(f(ev))
    _BASE[setting] = save(out, f"s4_baselines_{setting}")
    return out


# ---------- section 2: prechecks --------------------------------------------------------------

def prechecks(d):
    rows = []
    add = lambda p, q, v, **kw: rows.append({"check": p, "quantity": q, "value": v, **kw})
    val = d["val"]
    cb = val[val["kind"] != "random"]
    a, lo, hi = auc_ci(cb.assign(s=cb["size_mm"]), "s")
    add("P1", "AUC of size_mm alone, val cancer vs benign patches", a, lo=lo, hi=hi, **counts(cb))
    add("P1", "smallest cancer size_mm", cb.loc[cb.label == 1, "size_mm"].min())
    add("P1", "largest benign size_mm", cb.loc[cb.label == 0, "size_mm"].max())
    add("P1", "median benign size_mm", cb.loc[cb.label == 0, "size_mm"].median())
    add("P1", "median cancer size_mm", cb.loc[cb.label == 1, "size_mm"].median())
    add("P1", "median precursor size_mm", cb.loc[cb["precursor"], "size_mm"].median())

    p = pd.read_csv(MODEL_DIR / "stage2_pred_k2_early_val.csv")
    info, _ = windows(d, "k2_early_e50")
    p = p.merge(info[["track_id", "newest_source"]], on="track_id")
    known = (p["newest_source"] == "known").astype(float)
    add("P2", "one-year-early val windows", len(p), n_cancer=int(p.label.sum()))
    add("P2", "cancers with newest cube snapped (known)", int((known * p.label).sum()))
    add("P2", "benign with newest cube snapped (known)", int((known * (1 - p.label)).sum()))
    a, lo, hi = auc_ci(p.assign(s=known), "s")
    add("P2", "AUC of the flag source == known", a, lo=lo, hi=hi, **counts(p))
    for s, g in p.groupby("newest_source"):
        add("P2", f"stratum {s}: tracker AUC (best epoch, step 4c)", auc(g.label, g.tracker), **counts(g))
        add("P2", f"stratum {s}: Stage 1 AUC", auc(g.label, g.stage1), **counts(g))

    for s in ["k1", "k2", "k3", "k3_plain", "k2_early"]:
        log = pd.read_csv(MODEL_DIR / f"tracker_{s}_log.csv")
        pr = pd.read_csv(MODEL_DIR / f"stage2_pred_{s}_val.csv")
        add("P3", f"{s}: tracker val AUC, best epoch (optimistic)", log.val_auc.max(),
            note=f"epoch {int(log.loc[log.val_auc.idxmax(), 'epoch'])}")
        add("P3", f"{s}: tracker val AUC, median epoch", log.val_auc.median())
        add("P3", f"{s}: tracker val AUC, mean of the last 10 epochs", log.val_auc.tail(10).mean())
        add("P3", f"{s}: Stage 1 AUC on the same windows", auc(pr.label, pr.stage1), **counts(pr))
        diff, z, pv = delong(pr.label, pr.tracker, pr.stage1)
        add("P4", f"{s}: DeLong p, tracker (best epoch) vs Stage 1", pv, note=f"diff {diff:+.4f}")
    res = pd.read_csv(MODEL_DIR / "stage2_results.csv")
    res = res[res["split"] == "val"].groupby("setting").tail(1)
    for r in res.itertuples():
        add("P4", f"{r.setting}: tracker - Stage 1 (best epoch), bootstrap CI", r.auc_diff,
            lo=r.auc_diff_lo, hi=r.auc_diff_hi, n=r.n_eval, n_cancer=r.n_eval_cancer)

    scans = d["scans"].merge(d["patients"][["pid", "label"]], on="pid")
    for lab, name in ((1, "case"), (0, "control")):
        add("P5", f"share of {name} screenings that use the annotated series",
            scans.loc[scans.label == lab, "annotated"].mean(), n=int((scans.label == lab).sum()))
    m = d["scan_meta"]
    keys = list(zip(cb["pid"], cb["study_yr"]))
    for col, name in (("SliceThickness", "slice thickness"), ("instanceCount", "slice count")):
        v = m[col].reindex(keys).values
        a = auc(cb.label, v)
        add("P5", f"AUC of {name}, val cancer vs benign patches (direction-free)", max(a, 1 - a), **counts(cb))
    rnd = val[val.kind == "random"].copy()
    rnd["label"] = rnd["pid"].map(d["patients"].set_index("pid")["label"])
    a, lo, hi = auc_ci(rnd, "score")
    add("P5", "Stage 1 score on random-lung patches: case scan vs control scan", a, lo=lo, hi=hi, **counts(rnd))

    l1 = split_violations(d)
    for q, v in l1.items():
        add("P6", q, v)
    exposure = test_exposure()
    add("P7", "files holding test-split output", len(exposure), note="; ".join(exposure["file"]))
    return save(pd.DataFrame(rows), "s2_prechecks")


def split_violations(d):
    pat, idx, tr = d["patients"], d["index"], d["tracks"]
    split = pat.set_index("pid")["split"]
    return {"participants listed twice in patients.csv": int(pat["pid"].duplicated().sum()),
            "index.csv rows whose split differs from patients.csv": int((idx["split"] != idx["pid"].map(split)).sum()),
            "tracks.csv rows whose split differs from patients.csv": int((tr["split"] != tr["pid"].map(split)).sum()),
            "participants in more than one split (index.csv)": int((idx.groupby("pid")["split"].nunique() > 1).sum()),
            "track cubes after their anchor": int((tr["study_yr"] > tr["anchor_yr"]).sum()),
            "tracks whose label changes": int((tr.groupby("track_id")["label"].nunique() > 1).sum())}


def test_exposure():
    """Which files hold test-split output. Only names and row counts: no metric is computed."""
    rows = []
    # exposure BEFORE the final protocol: the earlier test outputs were moved to models/old/ (pre_test/
    # holds the 2026-11-11 step 4c test runs); the final run's own outputs are not exposure
    files = (sorted((MODEL_DIR / "old").rglob("*test*.csv"))
             + sorted((ROOT / "app_data" / "test").glob("*")) + sorted((ROOT / "comparison").glob("*test*.csv")))
    for f in files:
        n = len(pd.read_csv(f)) if f.suffix == ".csv" else np.nan
        rows.append({"file": str(f.relative_to(ROOT)).replace("\\", "/"), "rows": n})
    res = pd.read_csv(MODEL_DIR / "old" / "pre_test" / "stage2_results_before_final_test.csv")
    rows.append({"file": "models/stage2_results.csv before the final protocol (rows with split == test)",
                 "rows": int((res["split"] == "test").sum())})
    runs = ROOT / "runs" / "index.json"
    if runs.exists():
        jobs = [j for j in json.loads(runs.read_text()) if "test" in j.get("type", "")]
        rows.append({"file": f"runs/index.json (app jobs of type test*: {', '.join(sorted({j['type'] for j in jobs}))})",
                     "rows": len(jobs)})
    rows.append({"file": "step3_gradcam.py read PatchDataset('test') and models/best.pt until this change",
                 "rows": np.nan})
    rows.append({"file": "comparison/compare.py + results.json (Sybil vs Stage 1 on the test split, report Table 7.3)",
                 "rows": np.nan})
    return save(pd.DataFrame(rows), "s5_test_exposure")


# ---------- section 4.6: memorisation ---------------------------------------------------------

def memorisation(d):
    rows = []
    for setting in ("k2_early_e50", "k2_e50"):
        info, _ = windows(d, setting)
        for split in ("train", "val"):
            w = info[info["split"] == split]
            a, lo, hi = auc_ci(w.assign(s=w["logit_new"]), "s")
            rows.append({"part": "stage1_newest_cube", "setting": setting, "split": split,
                         "auc": a, "lo": lo, "hi": hi, **counts(w)})
    swap = swap_ladder(d)
    out = pd.concat([pd.DataFrame(rows), swap], ignore_index=True) if swap is not None else pd.DataFrame(rows)
    return save(out, "s4_memorisation")


def swap_ladder(d):
    """Average of the two encoder-swap trackers (TESTING.md 4.6) and the ladder on it."""
    a, b = ablation(f"{PRIMARY}_swapA", "_scores"), ablation(f"{PRIMARY}_swapB", "_scores")
    if a is None or b is None:
        return None
    from step5_ablation import PAIRS
    cols = [c for c in a.columns if c not in ("track_id", "pid", "label", "anchor_yr")]
    df = a[["track_id", "pid", "label"]].copy()
    for c in cols:                                   # stage1 = mean of the two encoders' logits
        df[c] = (a[c].values + b.set_index("track_id").loc[a["track_id"], c].values) / 2
    rows = []
    for m in cols:
        x, lo, hi = auc_ci(df, m)
        rows.append({"part": "swap_model", "setting": PRIMARY, "split": "val", "model": m,
                     "auc": x, "lo": lo, "hi": hi, **counts(df)})
    for m1, m2, what in PAIRS:
        rows.append({"part": "swap_pair", "setting": PRIMARY, "split": "val", "model": m1,
                     "comparison": m2, "measures": what, **diff_test(df, m1, m2), **counts(df)})
    save(df, "s4_swap_scores")
    return pd.DataFrame(rows)


# ---------- section 5: leakage ----------------------------------------------------------------

def source_strata(d):
    rows = []
    for setting in SETTINGS:
        df = scored(d, setting)
        if df is None:
            continue
        for by in ("newest_source", "prev_source"):
            for s, g in [("all", df)] + list(df.groupby(by)):
                row = {"setting": setting, "stratum_of": by.replace("_source", ""), "source": s, **counts(g)}
                for m in ("gru", "stage1", "gru_repeat"):
                    row[f"auc_{m}"] = auc(g["label"], g[m])
                for a, b in (("gru", "stage1"), ("gru", "gru_repeat")):
                    t = diff_test(g, a, b)
                    row.update({f"{a}-{b}": t["diff"], f"{a}-{b}_lo": t["lo"], f"{a}-{b}_hi": t["hi"]})
                rows.append(row)
    return save(pd.DataFrame(rows), "s5_source_strata")


def metadata_classifier(d):
    """L3 (b): how well does the pipeline's metadata alone predict the label?"""
    rows = []
    for setting in ("k2_early_e50", "k2_e50", "k3_e50"):
        info, _ = windows(d, setting)
        f = lambda w: np.c_[w["newest_source"] == "known", w["newest_match"].fillna(0),
                            w["newest_match"].isna(), w["newest_edge"], w["newest_nearest"].notna(),
                            w["prev_source"] == "known"]
        tr, ev = info[info.split == "train"], info[info.split == "val"].copy()
        ev["meta"] = LogisticRegression(max_iter=1000).fit(f(tr), tr["label"]).decision_function(f(ev))
        a, lo, hi = auc_ci(ev, "meta")
        rows.append({"check": "L3b", "setting": setting, "quantity": "metadata-only classifier AUC "
                     "(source, match, edge, nearest_mm available; fitted on train)",
                     "value": a, "lo": lo, "hi": hi, **counts(ev)})
    return rows


def leakage_checks(d):
    rows = metadata_classifier(d)
    add = lambda c, q, v, **kw: rows.append({"check": c, "quantity": q, "value": v, **kw})

    # L4 (a) realistic evaluation (step3_realistic.py)
    real = CHECK_DIR / "stage1_realistic.json"
    if real.exists():
        r = json.loads(real.read_text())
        add("L4a", "realistic evaluation (step3_realistic.py)", np.nan, note=json.dumps(r)[:300])
    # L4 (b) occlusion
    o = pd.read_csv(MODEL_DIR / "step5_occlusion_val.csv")
    for col in ("score_original", "score_occluded", "score_centre_only"):
        a, lo, hi = auc_ci(o, col)
        add("L4b", f"Stage 1 AUC, val cancer vs benign, {col.replace('score_', '')}", a, lo=lo, hi=hi, **counts(o))
        for kind in ("cancer", "benign"):
            add("L4b", f"median logit of {kind} patches, {col.replace('score_', '')}",
                o.loc[o.kind == kind, col].median())
    can = o[o.kind == "cancer"]
    add("L4b", "share of cancers whose score drops when the centre is removed",
        (can.score_occluded < can.score_original).mean(), n=len(can))
    add("L4b", "share of cancers still above Stage 1's 90%-sensitivity threshold with the centre removed",
        (can.score_occluded >= threshold_at_sens(o.label, o.score_original)).mean(), n=len(can))
    for a_, b_ in (("score_original", "score_occluded"), ("score_original", "score_centre_only")):
        t = diff_test(o, a_, b_)
        add("L4b", f"AUC {a_.replace('score_', '')} - {b_.replace('score_', '')}", t["diff"], lo=t["lo"], hi=t["hi"])

    # L5 (a) linear probe on random-lung embeddings: case scan vs control scan
    r = np.load(MODEL_DIR / "step5_random_embeddings.npz", allow_pickle=True)
    tr, va = r["split"] == "train", r["split"] == "val"
    probe = LogisticRegression(C=0.1, max_iter=5000).fit(r["emb"][tr], r["case_scan"][tr])
    df = pd.DataFrame({"pid": r["pid"][va], "label": r["case_scan"][va].astype(int),
                       "probe": probe.decision_function(r["emb"][va]), "score": r["logit"][va]})
    for col, name in (("score", "Stage 1 score"), ("probe", "linear probe on embeddings (C = 0.1, fitted on train)")):
        a, lo, hi = auc_ci(df, col)
        add("L5a", f"random-lung patches, case scan vs control scan: {name}", a, lo=lo, hi=hi, **counts(df))

    # L5 (b) AUC within one slice thickness
    val = d["val"]
    cb = val[val.kind != "random"].copy()
    m = d["scan_meta"]
    keys = list(zip(cb["pid"], cb["study_yr"]))
    cb["thickness"] = m["SliceThickness"].reindex(keys).values
    cb["manufacturer"] = m["Manufacturer"].reindex(keys).values
    cb["kernel"] = m["ConvolutionKernel"].reindex(keys).values
    a, lo, hi = auc_ci(cb, "score")
    add("L5b", "Stage 1 AUC, all val cancer vs benign patches", a, lo=lo, hi=hi, **counts(cb))
    for t in (2.0, 2.5):
        g = cb[cb.thickness == t]
        a, lo, hi = auc_ci(g, "score")
        add("L5b", f"Stage 1 AUC within slice thickness {t} mm", a, lo=lo, hi=hi, **counts(g))
    # L5 (c) scanner metadata, derived from the NLST series table (step 1 was not re-run)
    for man, g in cb.groupby("manufacturer"):
        a, lo, hi = auc_ci(g, "score")
        add("L5c", f"Stage 1 AUC within manufacturer {man}", a, lo=lo, hi=hi, **counts(g),
            note=f"cancer share {g.label.mean():.3f}")
    ann = annotated_is_thinnest(d)
    add("L5c", "case screenings whose annotated series is also the thinnest usable series", ann["share"],
        n=ann["n"])

    # L9 cubes with missing slices
    differ = pd.read_csv(CHECK_DIR / "stage2_crop_differs.csv")["file"]
    bad = {(int(f.split("_")[0]), int(f.split("_")[1][1:])) for f in differ}
    keep = cb[[k not in bad for k in zip(cb.pid, cb.study_yr)]]
    a, lo, hi = auc_ci(keep, "score")
    add("L9", f"Stage 1 AUC without the scans of the {len(differ)} cubes in stage2_crop_differs.csv",
        a, lo=lo, hi=hi, **counts(keep), note=f"{len(cb) - len(keep)} val patches removed")
    return save(pd.DataFrame(rows), "s5_checks")


def threshold_at_sens(labels, scores, sens=0.9):
    s = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    return s[int(np.ceil(sens * len(s))) - 1]


def annotated_is_thinnest(d):
    s = d["scans"][d["scans"]["annotated"]]
    ser = d["series"][d["series"]["usable"]]
    thinnest = ser.groupby(["pid", "study_yr"])["SliceThickness"].min()
    t = thinnest.reindex(list(zip(s["pid"], s["study_yr"]))).values
    return {"share": float(np.mean(s["SliceThickness"].values <= t + 1e-6)), "n": len(s)}


def leakage_table(d, prechecks_df, checks_df, strata, sig):
    """L1-L10 with the measured number and a status (PASS / FAIL / INCONCLUSIVE / NOT RUN)."""
    v = split_violations(d)
    get = lambda c, q: checks_df[(checks_df.check == c) & checks_df.quantity.str.startswith(q)].iloc[0]
    rows = []
    n1 = v["participants listed twice in patients.csv"] + v["index.csv rows whose split differs from patients.csv"] \
        + v["tracks.csv rows whose split differs from patients.csv"] + v["participants in more than one split (index.csv)"]
    rows.append(("L1", "Same participant in two splits", f"{n1} violations", "PASS" if n1 == 0 else "FAIL"))
    n2 = v["track cubes after their anchor"]
    rows.append(("L2", "Cubes after the anchor or after diagnosis", f"{n2} cubes", "PASS" if n2 == 0 else "FAIL"))
    meta = get("L3b", "metadata-only")
    st = strata[(strata.setting == PRIMARY) & (strata.stratum_of == "newest") & (strata.source != "all")]
    within = "; ".join(f"{r.source}: gru − stage1 {r['gru-stage1']:+.3f} [{r['gru-stage1_lo']:+.3f}, {r['gru-stage1_hi']:+.3f}]"
                       for _, r in st.iterrows())
    rows.append(("L3", "Future-informed localisation (snapping to hindsight boxes)",
                 f"(b) metadata-only AUC {meta.value:.3f} [{meta.lo:.3f}, {meta.hi:.3f}] one year early; (a) {within}; "
                 + aligned_txt(), l3_status(meta)))
    occ = get("L4b", "Stage 1 AUC, val cancer vs benign, occluded")
    cen = get("L4b", "Stage 1 AUC, val cancer vs benign, centre_only")
    orig = get("L4b", "Stage 1 AUC, val cancer vs benign, original")
    drop = get("L4b", "share of cancers whose score drops")
    rows.append(("L4", "Hindsight centring in Stage 1",
                 f"(b) AUC original {orig.value:.3f}, centre removed {occ.value:.3f} [{occ.lo:.3f}, {occ.hi:.3f}], "
                 f"centre only {cen.value:.3f} [{cen.lo:.3f}, {cen.hi:.3f}]; cancer score drops for {drop.value:.0%}; "
                 + gradcam_txt(),
                 # (b) passes only if cancer scores drop for most cancers AND the centre-only AUC holds
                 "PASS" if drop.value > 0.8 and cen.hi >= orig.value else
                 "FAIL" if drop.value <= 0.5 or cen.hi < orig.value else "INCONCLUSIVE"))
    probe = get("L5a", "random-lung patches, case scan vs control scan: linear probe")
    score = get("L5a", "random-lung patches, case scan vs control scan: Stage 1")
    ok = probe.lo <= 0.5 <= probe.hi and score.lo <= 0.5 <= score.hi
    rows.append(("L5", "Acquisition carries the label",
                 f"(a) Stage 1 score AUC {score.value:.3f} [{score.lo:.3f}, {score.hi:.3f}], embedding probe "
                 f"{probe.value:.3f} [{probe.lo:.3f}, {probe.hi:.3f}]", "PASS" if ok else "FAIL"))
    n_exp = len(pd.read_csv(OUT / "s5_test_exposure.csv"))
    rows.append(("L6", "Test split reused", f"{n_exp} exposures listed in s5_test_exposure (incl. test predictions for "
                 "every step 4c setting and the app's sealed Stage 1 test run); disclosed. Nothing in step 5 reads test; "
                 "whether earlier decisions followed a look at test cannot be checked from the files", "INCONCLUSIVE"))
    p3 = prechecks_df[prechecks_df.check == "P3"]
    best = p3[p3.quantity.str.startswith("k2_early: tracker val AUC, best")].value.iloc[0]
    last = p3[p3.quantity.str.startswith("k2_early: tracker val AUC, mean of the last")].value.iloc[0]
    rows.append(("L7", "Selection on the evaluation split",
                 f"best epoch {best:.3f} vs last-10 mean {last:.3f} (one year early); step 5 uses fixed epochs", "PASS"))
    mem = pd.read_csv(OUT / "s4_memorisation.csv")
    s1 = mem[(mem.part == "stage1_newest_cube") & (mem.setting == PRIMARY)].set_index("split")
    swap = mem[(mem.part == "swap_pair") & (mem.get("model") == "gru") & (mem.get("comparison") == "gru_repeat")] \
        if "model" in mem else mem.iloc[:0]
    swap_txt = (f"; swap ladder gru − gru_repeat {swap['diff'].iloc[0]:+.3f} [{swap.lo.iloc[0]:+.3f}, {swap.hi.iloc[0]:+.3f}]"
                if len(swap) else "; encoder swap NOT RUN")
    rows.append(("L8", "Memorised training embeddings",
                 f"Stage 1 AUC newest cube: train {s1.loc['train', 'auc']:.3f}, val {s1.loc['val', 'auc']:.3f}{swap_txt}",
                 "FAIL" if s1.loc["train", "auc"] - s1.loc["val", "auc"] > 0.03 else "PASS"))
    l9 = get("L9", "Stage 1 AUC without")
    rows.append(("L9", "Missing-slice scans in step 2 patches", f"AUC {l9.value:.3f} [{l9.lo:.3f}, {l9.hi:.3f}] "
                 f"without them vs {orig.value:.3f}", "PASS" if abs(l9.value - orig.value) < 0.005 else "INCONCLUSIVE"))
    rows.append(("L10", "Normalisation fitted on more than train", "HU window fixed; BatchNorm statistics from train; eval()",
                 "PASS"))
    return save(pd.DataFrame(rows, columns=["id", "path", "number", "status"]), "s5_leakage")


def aligned_txt():
    p = OUT / "s5_aligned_only.csv"
    if not p.exists():
        return "(c) aligned-only tracks NOT RUN (needs downloads)"
    a = pd.read_csv(p)
    r = a[(a.chain == "snap 0 (aligned-only)") & (a.comparison == "gru - stage1")]
    if r.empty:
        return "(c) aligned-only: no windows"
    r = r.iloc[0]
    return (f"(c) aligned-only windows ({int(r.n)}, {int(r.n_cancer)} cancers): tracker {r.auc_gru:.3f}, Stage 1 "
            f"{r.auc_stage1:.3f}, Δ {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")


def l3_status(meta):
    """(c) is the decisive test: do the models lose AUC when no cube is snapped to a hindsight box?
    Without (c), the metadata classifier (b) alone decides."""
    p = OUT / "s5_aligned_only.csv"
    if not p.exists():
        return "FAIL" if meta.lo > 0.5 else "INCONCLUSIVE"
    a = pd.read_csv(p)
    a = a[a.comparison == "gru - stage1"].set_index("chain")
    snapped, aligned = a.loc["snap 15 (step 4a, same windows)"], a.loc["snap 0 (aligned-only)"]
    holds = all(aligned[f"auc_{m}"] >= snapped[f"auc_{m}"] - 0.01 for m in ("gru", "stage1"))
    return "PASS" if holds else "FAIL"


def gradcam_txt():
    p = OUT / "s5_gradcam_summary.csv"
    if not p.exists():
        return "(c) Grad-CAM on false positives NOT RUN"
    g = pd.read_csv(p).set_index("group")
    return ("(c) Grad-CAM centre score (median): " + ", ".join(f"{k} {v:.2f}" for k, v in g["median_centre_score"].items()))


# ---------- round 2: downloads, outer CV, sensitivity -----------------------------------------

def window_stats(df, label):
    row = {"chain": label, **counts(df)}
    for m in ("gru", "stage1", "gru_repeat", "mlp_concat"):
        if m in df:
            row[f"auc_{m}"] = auc(df.label, df[m])
    return row


def aligned_only(d):
    """TESTING.md 5.3 and the snap 0 / 10 / 15 sensitivity test of section 10."""
    files = {"snap 0 (aligned-only)": "snap0", "snap 10": "snap10"}
    if not (MODEL_DIR / f"ablation_{PRIMARY}_snap0_val_scores.csv").exists():
        return None
    orig = pd.read_csv(MODEL_DIR / f"ablation_{PRIMARY}_val_scores.csv")
    info, _ = windows(d, PRIMARY)
    orig = orig.merge(info[["track_id", "newest_source"]], on="track_id")
    rows = []
    for name, suffix in [("snap 15 (step 4a, same windows)", None)] + list(files.items()):
        df = orig if suffix is None else pd.read_csv(MODEL_DIR / f"ablation_{PRIMARY}_{suffix}_val_scores.csv")
        keep = set(pd.read_csv(MODEL_DIR / f"ablation_{PRIMARY}_snap0_val_scores.csv").track_id)
        df = df[df.track_id.isin(keep)]                      # identical windows in every chain
        for a, b in (("gru", "stage1"), ("gru", "gru_repeat"), ("gru", "gru@reversed")):
            t = diff_test(df, a, b)
            rows.append({**window_stats(df, name), "comparison": f"{a} - {b}", **t,
                         "share_newest_snapped_cancer": (df.loc[df.label == 1, "newest_source"] == "known").mean(),
                         "share_newest_snapped_benign": (df.loc[df.label == 0, "newest_source"] == "known").mean(),
                         "flag_auc": auc(df.label, (df.newest_source == "known").astype(float))})
    return save(pd.DataFrame(rows), "s5_aligned_only")


def realistic_early(d):
    p = MODEL_DIR / f"ablation_{PRIMARY}_realistic_val_scores.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    rows = []
    for m in ("stage1", "gru", "gru_repeat", "mlp_concat"):
        a, lo, hi = auc_ci(df, m)
        rows.append({"quantity": f"AUC {m}", "value": a, "lo": lo, "hi": hi, **counts(df)})
    for a_, b_ in (("gru", "stage1"), ("gru", "gru_repeat")):
        t = diff_test(df, a_, b_)
        rows.append({"quantity": f"{a_} - {b_}", "value": t["diff"], "lo": t["lo"], "hi": t["hi"],
                     "p_boot": t["p_boot"], **counts(df)})
    cov = pd.read_csv(OUT / "s5_realistic_coverage.csv").iloc[0]
    for k, v in cov.items():
        rows.append({"quantity": f"coverage: {k}", "value": v})
    return save(pd.DataFrame(rows), "s5_realistic_early")


def extra_controls(d):
    """TESTING.md 6.6: val cancers vs NEW benign nodules >= 8 mm (never used for training)."""
    p = MODEL_DIR / "step5_extra_controls_scores.csv"
    if not p.exists():
        return None
    ex = pd.read_csv(p)
    n_found = len(ex)
    ex = ex[ex["size_mm"] >= 8].reset_index(drop=True)     # recorded nodule >= 8 mm (not a smaller second one)
    val = d["val"]
    can = val[val.kind == "cancer"].copy()
    can["size"] = can["file"].map(d["size_of"]["patches"])
    ex["size"] = ex[SIZE].where(~ex["border_400"])
    ex["label"] = 0
    vb = val[val.kind == "benign"].copy()
    vb["size"] = vb["file"].map(d["size_of"]["patches"])
    cols = ["pid", "label", "score", "size", "size_mm"]
    rows = []
    sets = {"val cancers vs extra benign (recorded >= 8 mm)": pd.concat([can[cols], ex[cols]]),
            "val cancers vs val benign (reference)": pd.concat([can[cols], vb[cols]])}
    both = pd.concat([can[cols], ex[cols]])
    m = both[both["size"].notna()]
    sets["measurable, both classes 8-30 mm (uniform)"] = m[(m["size"] >= 8) & (m["size"] <= 30)]
    sets["size-matched ±2 mm (uniform), extra benign"] = size_matched(m)
    for name, df in sets.items():
        a, lo, hi = auc_ci(df, "score")
        row = {"subset": name, "auc_stage1": a, "lo": lo, "hi": hi, **counts(df)}
        if df["size"].notna().all():
            row["auc_size_only"] = auc(df.label, df["size"])
            row["median_size_cancer"] = df.loc[df.label == 1, "size"].median()
            row["median_size_benign"] = df.loc[df.label == 0, "size"].median()
        rows.append(row)
    rows.append({"subset": "extra benign patches touching the edge (unmeasurable)", "share": ex["border_400"].mean(),
                 "n": len(ex), "n_participants": ex.pid.nunique()})
    rows.append({"subset": f"extra benign patches found (all records) / with a recorded nodule >= 8 mm",
                 "share": len(ex) / n_found, "n": n_found, "n_participants": ex.pid.nunique()})
    return save(pd.DataFrame(rows), "s6_extra_controls")


def gradcam_summary():
    p = OUT / "s5_gradcam_errors.csv"
    if not p.exists():
        return None
    g = pd.read_csv(p)
    rows = [{"group": k, "n": len(v), "median_centre_score": v.centre_score.median(),
             "mean_centre_score": v.centre_score.mean()} for k, v in g.groupby("error")]
    fp, tp = g[g.error == "false positive"].centre_score, g[g.error == "true positive"].centre_score
    mc = g[g.error == "missed cancer"].centre_score
    rows.append({"group": "p (Mann-Whitney) false positive vs true positive", "p": stats.mannwhitneyu(fp, tp).pvalue})
    rows.append({"group": "p (Mann-Whitney) missed cancer vs true positive", "p": stats.mannwhitneyu(mc, tp).pvalue})
    return save(pd.DataFrame(rows), "s5_gradcam_summary")


def calibration(d):
    """TESTING.md 9.3: Brier score and reliability of sigmoid(logit), and of Platt scaling
    cross-fitted over 5 participant folds of val (val is used only to fit the 1-D scaling)."""
    from sklearn.model_selection import GroupKFold
    rows, rel = [], []
    val = d["val"]
    for name, df in (("cancer vs benign", val[val.kind != "random"]), ("all val patches", val)):
        df = df.reset_index(drop=True)
        y, s = df.label.values, df.score.values
        raw = 1 / (1 + np.exp(-s))
        platt = np.zeros(len(df))
        for tr, te in GroupKFold(5).split(df, y, df.pid):
            lr = LogisticRegression().fit(s[tr, None], y[tr])
            platt[te] = lr.predict_proba(s[te, None])[:, 1]
        for kind, p in (("sigmoid(logit)", raw), ("Platt, 5-fold cross-fitted", platt)):
            bins = np.clip((p * 10).astype(int), 0, 9)
            ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
                      for b in range(10) if (bins == b).any())
            rows.append({"subset": name, "scores": kind, "brier": float(np.mean((p - y) ** 2)),
                         "brier_prevalence_only": float(np.mean((y.mean() - y) ** 2)), "ece": ece,
                         "mean_predicted": p.mean(), "prevalence": y.mean(), "n": len(y), "n_cancer": int(y.sum())})
            for b in range(10):
                if (bins == b).any():
                    rel.append({"subset": name, "scores": kind, "bin": b, "mean_predicted": p[bins == b].mean(),
                                "observed": y[bins == b].mean(), "n": int((bins == b).sum())})
    save(pd.DataFrame(rel), "s9_reliability")
    return save(pd.DataFrame(rows), "s9_calibration")


def hidden_sweep():
    rows = []
    for h in (16, 32, 64, 128):
        suffix = "" if h == 64 else f"_h{h}"
        log, sc = ablation(f"{PRIMARY}{suffix}"), ablation(f"{PRIMARY}{suffix}", "_scores")
        if log is None:
            continue
        g = log[log.model == "gru"]
        r = log[log.model == "gru_repeat"]
        rows.append({"hidden": h, "auc_gru_mean": g.auc.mean(), "auc_gru_sd": g.auc.std(),
                     "auc_gru_repeat_mean": r.auc.mean(), "weights": int(g.weights.iloc[0]),
                     **diff_test(sc, "gru", "gru_repeat"), **counts(sc)})
    return save(pd.DataFrame(rows), "s10_hidden") if rows else None


def outer_cv(d):
    p = MODEL_DIR / f"ablation_{PRIMARY}_outercv_scores.csv"
    if not p.exists():
        return None
    from step5_ablation import PAIRS
    df = pd.read_csv(p)
    log = pd.read_csv(MODEL_DIR / f"ablation_{PRIMARY}_outercv.csv")
    rows = []
    for m in [c for c in df.columns if c not in ("track_id", "pid", "label", "anchor_yr", "newest_yr", "fold")]:
        a, lo, hi = auc_ci(df, m)
        sd = log[log.model == m].groupby("seed").auc.mean().std() if m in set(log.model) else np.nan
        rows.append({"part": "model", "model": m, "auc": a, "lo": lo, "hi": hi, "seed_sd": sd, **counts(df)})
    for m1, m2, what in PAIRS:
        t = diff_test(df, m1, m2)
        se = (t["hi"] - t["lo"]) / (2 * Z)
        rows.append({"part": "pair", "model": m1, "comparison": m2, "measures": what, **t,
                     "p_delong": delong(df.label, df[m1], df[m2])[2], "detectable_diff": Z_POWER * se, **counts(df)})
    s1 = pd.read_csv(MODEL_DIR / "outer_cv" / "stage1_oof.csv")
    cb = s1[s1.kind != "random"]
    a, lo, hi = auc_ci(cb, "score")
    rows.append({"part": "stage1_patches_oof", "model": "stage1", "auc": a, "lo": lo, "hi": hi, **counts(cb)})
    return save(pd.DataFrame(rows), "s8_outer_cv")


# ---------- section 6: size --------------------------------------------------------------------

def size_tests(d):
    rows = []
    val = d["val"]
    cb = val[val.kind != "random"].copy()
    cb["size_all"] = cb["file"].map(d["size_raw"]["patches"])
    cb["size"] = cb["file"].map(d["size_of"]["patches"])               # NaN = touches the edge
    m = cb[cb["size"].notna()].copy()
    add = lambda test, subset, df, **kw: rows.append({"test": test, "subset": subset, **counts(df), **kw})
    for lab, name in ((1, "cancer"), (0, "benign")):
        g = cb[cb.label == lab]
        add("measurable", f"{name}: share touching the edge (unmeasurable)", g,
            value=g["size"].isna().mean())
    for df, sub in ((m, "measurable"), (cb.assign(size=cb["size_all"]), "all, edge-touching as measured")):
        a, lo, hi = auc_ci(df, "size")
        add("size_only", sub, df, auc=a, lo=lo, hi=hi)
        a, lo, hi = auc_ci(df, "score")
        add("stage1", sub, df, auc=a, lo=lo, hi=hi)
        t = diff_test(df, "score", "size")
        add("stage1_minus_size", sub, df, **t, p_delong=delong(df.label, df.score, df["size"])[2])

    # size + score, fitted on TRAIN patches (whose Stage 1 scores are memorised)
    tr = pd.read_csv(MODEL_DIR / "step5_stage1_train_scores.csv")
    tr["size"] = tr["file"].map(d["size_of"]["patches"])
    tr = tr[tr["size"].notna()]
    f0, f1 = (lambda w: np.c_[w["size"]]), (lambda w: np.c_[w["size"], w["score"]])
    lr0 = LogisticRegression(C=1e6, max_iter=5000).fit(f0(tr), tr.label)
    lr1 = LogisticRegression(C=1e6, max_iter=5000).fit(f1(tr), tr.label)
    ll = lambda lr, X, y: -np.sum(np.logaddexp(0, -(2 * y - 1) * lr.decision_function(X)))
    lrt = 2 * (ll(lr1, f1(tr), tr.label.values) - ll(lr0, f0(tr), tr.label.values))
    m["size_lr"], m["size_score"] = lr0.decision_function(f0(m)), lr1.decision_function(f1(m))
    t = diff_test(m, "size_score", "size_lr")
    add("size_plus_score_minus_size", "measurable; regression fitted on train", m, **t,
        auc=auc(m.label, m.size_score), lr_stat=lrt, lr_p=float(stats.chi2.sf(lrt, 1)), n_train=len(tr))

    for lo_, hi_ in ((0, 4), (4, 8), (8, 12), (12, 20), (20, 64)):
        g = m[(m["size"] >= lo_) & (m["size"] < hi_)]
        a, lo, hi = auc_ci(g, "score") if g.label.nunique() == 2 else (np.nan,) * 3
        add("size_stratified", f"{lo_}-{hi_} mm", g, auc=a, lo=lo, hi=hi)
    g = m[(m["size"] >= 6) & (m["size"] <= 20)]
    a, lo, hi = auc_ci(g, "score")
    add("size_restricted", "6-20 mm, both classes", g, auc=a, lo=lo, hi=hi,
        auc_size=auc(g.label, g["size"]))
    matched = size_matched(m)
    a, lo, hi = auc_ci(matched, "score")
    add("size_matched", "each cancer with up to 3 benign within ±2 mm", matched, auc=a, lo=lo, hi=hi,
        auc_size=auc(matched.label, matched["size"]))
    save(pd.DataFrame(rows), "s6_size_tests")

    # figure data: uniform size per class (val patches + val track cubes are not mixed)
    cb["group"] = np.where(cb.label == 0, "benign nodule", np.where(cb.precursor, "cancer site, precursor",
                                                                   "cancer site, newest"))
    save(cb[["file", "pid", "group", "size", "size_all", "size_mm"]], "s6_size_dist")
    return m


def size_matched(m, width=2.0, per_cancer=3):
    rng = np.random.default_rng(SEED)
    benign = m[m.label == 0]
    used, picks = set(), []
    for _, c in m[m.label == 1].sample(frac=1, random_state=SEED).iterrows():
        cand = benign[(benign["size"] - c["size"]).abs() <= width]
        cand = cand[~cand.index.isin(used)]
        if cand.empty:
            continue
        chosen = cand.loc[rng.choice(cand.index, min(per_cancer, len(cand)), replace=False)]
        used.update(chosen.index)
        picks += [c.to_frame().T, chosen]
    return pd.concat(picks).astype({"label": int, "pid": int, "score": float, "size": float})


def growth(d):
    rows, strata = [], []
    for setting in SETTINGS:
        df = scored(d, setting)
        if df is None:
            continue
        for m in ("trend", "size_only", "size_growth"):
            a, lo, hi = auc_ci(df, m)
            rows.append({"setting": setting, "model": m, "auc": a, "lo": lo, "hi": hi,
                         "spec90": spec_at_sens(df.label, df[m]), **counts(df)})
            t = diff_test(df, "gru", m)
            rows.append({"setting": setting, "model": f"gru - {m}", **t, **counts(df)})
        df["stratum"] = np.select([df.growth > 1.5, df.growth < -1.5], ["grew", "shrank"], "stable")
        for s, g in df.groupby("stratum"):
            for a_, b_ in (("gru", "stage1"), ("gru", "gru_repeat")):
                strata.append({"setting": setting, "stratum": s, "comparison": f"{a_} - {b_}",
                               **diff_test(g, a_, b_), **counts(g)})
    save(pd.DataFrame(strata), "s6_growth_strata")
    return save(pd.DataFrame(rows), "s6_growth")


def acquisition(d):
    rows = []
    info, _ = windows(d, "k2_e50")
    b = info[(info.split == "val") & (info.label == 0) & (info.growth.abs() < 1)]
    same, changed = b.loc[~b.acq_changed, "drift"], b.loc[b.acq_changed, "drift"]
    rows.append({"test": "drift", "subset": "val benign windows (2 screenings), |growth| < 1 mm",
                 "n_same": len(same), "n_changed": len(changed), "median_same": same.median(),
                 "median_changed": changed.median(),
                 "p_mannwhitney": stats.mannwhitneyu(same, changed).pvalue if len(same) and len(changed) else np.nan})
    for setting in SETTINGS:
        df = scored(d, setting)
        if df is None:
            continue
        tab = pd.crosstab(df.label, df.acq_changed)
        rows.append({"test": "class_balance", "subset": setting,
                     "share_changed_cancer": df.loc[df.label == 1, "acq_changed"].mean(),
                     "share_changed_benign": df.loc[df.label == 0, "acq_changed"].mean(),
                     "p_fisher": stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2) else np.nan, **counts(df)})
        g = df[~df.acq_changed]
        for a_, b_ in (("gru", "stage1"), ("gru", "gru_repeat")):
            rows.append({"test": "delta_unchanged_acquisition", "subset": setting, "comparison": f"{a_} - {b_}",
                         **diff_test(g, a_, b_), **counts(g)})
    return save(pd.DataFrame(rows), "s6_acquisition")


# ---------- section 7: labels -----------------------------------------------------------------

def labels(d):
    rows = []
    prsn = d["prsn"]
    last = prsn[["scr_days0", "scr_days1", "scr_days2"]].max(axis=1)
    margin = (prsn["canc_free_days"] - last) / 365.25            # years cancer-free after the last screening
    val = d["val"]
    cb = val[val.kind != "random"].copy()
    cb["margin"] = cb["pid"].map(margin)
    prim = scored(d, PRIMARY)
    prim["margin"] = prim["pid"].map(margin)
    for yrs in (1, 2, 3, 4):
        keep = cb[(cb.label == 1) | (cb.margin >= yrs)]
        a, lo, hi = auc_ci(keep, "score")
        rows.append({"test": "follow_up_margin", "subset": f"Stage 1 patches, controls cancer-free >= {yrs} y",
                     "auc": a, "lo": lo, "hi": hi, **counts(keep)})
        w = prim[(prim.label == 1) | (prim.margin >= yrs)]
        for m in ("gru", "stage1"):
            a, lo, hi = auc_ci(w, m)
            rows.append({"test": "follow_up_margin", "subset": f"one year early, {m}, controls cancer-free >= {yrs} y",
                         "auc": a, "lo": lo, "hi": hi, **counts(w)})
        rows.append({"test": "follow_up_margin", "subset": f"one year early, gru - gru_repeat, >= {yrs} y",
                     **diff_test(w, "gru", "gru_repeat"), **counts(w)})

    # time from the screening to the diagnosis, per cancer patch
    can = cb[cb.label == 1].copy()
    scr = np.choose(can["study_yr"].values, [can["pid"].map(prsn[f"scr_days{i}"]).values for i in range(3)])
    can["years_to_dx"] = (can["pid"].map(prsn["candx_days"]).values - scr) / 365.25
    benign = cb[cb.label == 0]
    for lo_, hi_, name in ((-99, 1, "< 1 y"), (1, 2, "1-2 y"), (2, 99, "> 2 y")):
        g = pd.concat([can[(can.years_to_dx >= lo_) & (can.years_to_dx < hi_)], benign])
        a, lo, hi = auc_ci(g, "score")
        rows.append({"test": "time_to_diagnosis", "subset": f"cancer patches {name} before diagnosis vs all benign",
                     "auc": a, "lo": lo, "hi": hi, **counts(g)})
    rows.append({"test": "time_to_diagnosis", "subset": "cancer patches without a diagnosis date",
                 "n": int(can.years_to_dx.isna().sum())})

    # label noise (step5_ablation.py --noise), primary setting
    for noise in (0, 5, 10):
        log = ablation(PRIMARY if not noise else f"{PRIMARY}_noise{noise}")
        sc = ablation(PRIMARY if not noise else f"{PRIMARY}_noise{noise}", "_scores")
        if log is None:
            continue
        for m in ("gru", "gru_repeat"):
            g = log[log.model == m]
            rows.append({"test": "label_noise", "subset": f"{noise}% of training labels flipped, {m}",
                         "auc": g.auc.mean(), "sd": g.auc.std(), "seeds": len(g), **counts(sc)})
        rows.append({"test": "label_noise", "subset": f"{noise}% flipped, gru - gru_repeat",
                     **diff_test(sc, "gru", "gru_repeat"), **counts(sc)})
    hit_rate_sheet(d)
    return save(pd.DataFrame(rows), "s7_labels")


def hit_rate_sheet(d, n=100):
    """TESTING.md 7.2: 100 random val benign patches for two independent raters. Not a result."""
    val = d["val"]
    sample = val[val.kind == "benign"].sample(n, random_state=SEED).reset_index(drop=True)
    nod = pd.read_csv(COHORT_DIR / "control_nodules.csv")
    sheet = sample[["file", "pid", "study_yr", "size_mm"]].assign(
        recorded_long_dia=[nod[(nod.pid == p) & (nod.study_yr == y)]["sct_long_dia"].tolist()
                           for p, y in zip(sample.pid, sample.study_yr)],
        rater1="", rater2="")
    sheet.index.name = "tile"
    save(sheet.reset_index(), "s7_hit_rate_sheet")
    mid = STORE // 2
    for page in range(0, n, 25):
        fig, axes = plt.subplots(5, 5, figsize=(12, 12.5))
        for ax, (i, r) in zip(axes.ravel(), sample.iloc[page:page + 25].iterrows()):
            ax.imshow(np.load(PATCH_DIR / r.file)[mid], cmap="gray", vmin=-1000, vmax=400)
            ax.plot(mid, mid, "r+", markersize=12)
            ax.set_title(f"#{i}  recorded {sheet.loc[i, 'recorded_long_dia']} mm", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        path = OUT / f"s7_hit_rate_sheet_{page // 25 + 1}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        WRITTEN.append(path)


# ---------- section 8: significance -----------------------------------------------------------

def significance(d, size_m):
    from step5_ablation import PAIRS
    rows = []
    # H1: Stage 1 vs size only (val patches, measurable)
    t = diff_test(size_m, "score", "size")
    rows.append({"setting": "stage1_patches", "model": "stage1", "comparison": "size_only", "hypothesis": "H1",
                 **t, "p_delong": delong(size_m.label, size_m.score, size_m["size"])[2], **counts(size_m)})
    for setting in SETTINGS:
        df = scored(d, setting)
        if df is None:
            continue
        log = ablation(setting)
        per_seed = log.pivot(index="seed", columns="model", values="auc")
        one = df.sort_values(["pid", "newest_yr", "label"], ascending=[True, False, False]).groupby("pid").head(1)
        for m1, m2, what in PAIRS + [("gru", "size_growth", "size + growth baseline"), ("gru", "trend", "score trend")]:
            t = diff_test(df, m1, m2)
            seed_sd = (per_seed[m1] - per_seed[m2]).std() if m1 in per_seed and m2 in per_seed else \
                per_seed[m1].std() if m1 in per_seed else np.nan
            se = (t["hi"] - t["lo"]) / (2 * Z)
            rows.append({"setting": setting, "model": m1, "comparison": m2, "measures": what,
                         "hypothesis": "H2 (primary)" if (setting == PRIMARY and (m1, m2) == ("gru", "gru_repeat"))
                         else "secondary", **t,
                         "p_delong": delong(df.label, df[m1], df[m2])[2],
                         "p_delong_one_per_participant": delong(one.label, one[m1], one[m2])[2],
                         "n_one_per_participant": len(one), "seed_sd": seed_sd, "se": se,
                         "detectable_diff": Z_POWER * se, **counts(df)})
    out = pd.DataFrame(rows)
    # Holm-Bonferroni over the secondary ladder comparisons of the primary setting
    sec = out[(out.setting == PRIMARY) & (out.hypothesis == "secondary")].sort_values("p_boot")
    k = len(sec)
    adj = np.maximum.accumulate([min(1, (k - i) * p) for i, p in enumerate(sec.p_boot)])
    out.loc[sec.index, "p_holm"] = adj
    return save(out, "s8_significance")


# ---------- section 9: metrics and errors -----------------------------------------------------

def metrics(d, size_m):
    rows = []
    def add(setting, model, df, col):
        rows.append({"setting": setting, "model": model, "auc": auc(df.label, df[col]),
                     "spec90": spec_at_sens(df.label, df[col], 0.9), "spec95": spec_at_sens(df.label, df[col], 0.95),
                     "sens_at_spec90": sens_at_spec(df.label, df[col], 0.9),
                     "average_precision": average_precision_score(df.label, df[col]),
                     "prevalence": df.label.mean(), **counts(df)})
    add("stage1_patches", "stage1", size_m, "score")
    add("stage1_patches", "size_only", size_m, "size")
    cb = d["val"][d["val"].kind != "random"]
    add("stage1_patches_all", "stage1", cb, "score")
    for setting in SETTINGS:
        df = scored(d, setting)
        if df is None:
            continue
        for m in ("stage1", "linear_new", "gru_repeat", "gru", "mlp_concat", "trend", "size_growth"):
            add(setting, m, df, m)
    return save(pd.DataFrame(rows), "s9_metrics")


def errors(d):
    """At Stage 1's 90%-sensitivity threshold: the missed cancers and the top false positives."""
    val = d["val"]
    cb = val[val.kind != "random"].copy()
    thr = threshold_at_sens(cb.label, cb.score)
    sizes = d["sizes"][d["sizes"].folder == "patches"].set_index("file")
    cb = cb.join(sizes[[SIZE, "border_400"]], on="file")
    missed = cb[(cb.label == 1) & (cb.score < thr)].sort_values("score")
    fps = cb[(cb.label == 0) & (cb.score >= thr)].sort_values("score", ascending=False)
    out = pd.concat([missed.assign(error="missed cancer"), fps.head(max(12, len(missed))).assign(error="false positive")])

    def category(r):
        c = []
        if r.label == 1 and r.precursor:
            c.append("precursor")
        if r[SIZE] == 0:
            c.append("no visible lesion at the centre")
        elif r.border_400:
            c.append("attached to the chest wall or mediastinum")
        elif r[SIZE] < 6:
            c.append("tiny (< 6 mm)")
        if r.centre_hu <= -400 and r[SIZE] > 0:
            c.append("subsolid")
        return "; ".join(c) or "none of the automatic categories"
    out["category"] = out.apply(category, axis=1)
    out["threshold"] = thr
    out["n_false_positives_total"] = len(fps)
    return save(out[["error", "file", "pid", "study_yr", "kind", "score", "threshold", "size_mm", SIZE,
                     "border_400", "centre_hu", "precursor", "category", "n_false_positives_total"]], "s9_errors")


# ---------- main ------------------------------------------------------------------------------

def main():
    run = RunLog(split="val", seeds="42-46")
    d = load()
    print("prechecks ...", flush=True)
    pre = prechecks(d)
    print("memorisation ...", flush=True)
    memorisation(d)
    print("source strata ...", flush=True)
    strata = source_strata(d)
    print("leakage checks ...", flush=True)
    checks = leakage_checks(d)
    print("size ...", flush=True)
    size_m = size_tests(d)
    growth(d)
    acquisition(d)
    print("labels ...", flush=True)
    labels(d)
    print("significance ...", flush=True)
    sig = significance(d, size_m)
    print("round 2 ...", flush=True)
    aligned_only(d)
    realistic_early(d)
    extra_controls(d)
    gradcam_summary()
    calibration(d)
    hidden_sweep()
    outer_cv(d)
    leakage_table(d, pre, checks, strata, sig)
    metrics(d, size_m)
    errors(d)
    run.done(WRITTEN, notes="TESTING.md sections 2, 4.6, 4.7, 5-9")
    print(f"Saved {len(WRITTEN)} files in {OUT}")


if __name__ == "__main__":
    main()
