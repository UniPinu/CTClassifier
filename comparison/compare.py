"""
Comparison, step 2 - Our model against Sybil, on scans neither of them was trained on.

  scan score, ours  : the highest Stage 1 logit (or Stage 2 tracker logit) of the scan's known lesions
  scan score, Sybil : risk1 (cancer within 1 year) or risk2, the output matching the question asked
  negatives         : scans of controls (never diagnosed, cancer-free >= 1 year after the last scan)
  CI                : 95%, resampling whole patients; the difference uses the same resamples

Reads : comparison/sybil_scores.csv, sybil_test_pids.csv, models/stage1_val_predictions.csv,
        app_data/test/stage1_test_predictions.csv (the sealed test run), models/stage2_pred_k2_*.csv
Writes: comparison/results.json, and prints the tables of COMPARISON.md
Run   : python comparison/compare.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from idc_index import IDCClient
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from config import MODEL_DIR, ROOT                       # noqa: E402
from step1_cohort import load_clinical                   # noqa: E402
from step3_evaluate import auc_ci, bootstrap, spec_at_sens   # noqa: E402

KEY = ["pid", "study_yr"]


def stage1_scans():
    """Our Stage 1 score per scan. Val and test are separate files of the same frozen model."""
    cols = ["pid", "study_yr", "series_uid", "kind", "label", "file"]
    val = pd.read_csv(MODEL_DIR / "stage1_val_predictions.csv")[cols + ["score"]].assign(split="val")
    test = pd.read_csv(ROOT / "app_data" / "test" / "stage1_test_predictions.csv")
    test = test.rename(columns={"logit": "score"})
    test["series_uid"] = test["file"].map(pd.read_csv(ROOT / "patches" / "index.csv").set_index("file")["series_uid"])
    test = test[cols + ["score"]].assign(split="test")
    p = pd.concat([val, test])
    p = p[p["kind"] != "random"]                         # lesions only
    return p.groupby(KEY + ["series_uid", "label", "split"], as_index=False).agg(stage1=("score", "max"))


def tracker_scans():
    """Stage 2 k2 tracker logit per anchor scan (2 screenings)."""
    t = pd.concat([pd.read_csv(MODEL_DIR / f"stage2_pred_k2_{s}.csv") for s in ("val", "test")])
    t = t.rename(columns={"newest_yr": "study_yr"})
    return t.groupby(KEY, as_index=False).agg(tracker=("tracker", "max"))


def report(df, name, cols, out):
    """AUC with CI per column, spec at 90% sens, and the paired difference ours - Sybil."""
    n_pos = int(df["label"].sum())
    print(f"\n{name}: {len(df)} scans of {df.pid.nunique()} patients, {n_pos} cancer scans "
          f"({df[df.label == 1].pid.nunique()} patients)")
    row = {"n": len(df), "n_pos": n_pos, "patients": df.pid.nunique(),
           "cancer_patients": df[df.label == 1].pid.nunique()}
    for c in cols:
        a, lo, hi = auc_ci(df.rename(columns={c: "score"}))
        row[c] = {"auc": a, "lo": lo, "hi": hi, "spec90": spec_at_sens(df["label"], df[c])}
        print(f"  {c:10s} AUC {a:.3f} [{lo:.3f}, {hi:.3f}]   spec @ 90% sens {row[c]['spec90']:.2f}")
    for c in cols[:-1]:                                  # last column is Sybil
        stat = lambda d: roc_auc_score(d["label"], d[c]) - roc_auc_score(d["label"], d[cols[-1]])
        lo, hi = bootstrap(df, stat)
        row[f"{c}-{cols[-1]}"] = [stat(df), lo, hi]
        print(f"  {c} - {cols[-1]}: {stat(df):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out[name] = row


def main():
    prsn, _ = load_clinical(IDCClient())
    sybil = pd.read_csv(HERE / "sybil_scores.csv")
    bad = sybil["problem"].notna().sum()
    sybil = sybil[sybil["problem"].isna()].drop(columns="problem")
    for c in [f"risk{i}" for i in range(1, 7)]:
        sybil[c] = pd.to_numeric(sybil[c])
    print(f"Sybil scores: {len(sybil)} scans ({bad} could not be scored)")

    days = prsn.melt("pid", [f"scr_days{i}" for i in range(3)], var_name="study_yr", value_name="scr_days")
    days["study_yr"] = days["study_yr"].str[-1].astype(int)
    ctx = days.merge(prsn[["pid", "candx_days", "canc_free_days"]], on="pid")
    ctx["days_to_dx"] = ctx["candx_days"] - ctx["scr_days"]
    ctx["days_free"] = ctx["canc_free_days"] - ctx["scr_days"]

    # ----- 1. Patients held out by BOTH models: our val+test and Sybil's test split
    df = stage1_scans().merge(sybil, on="series_uid").merge(ctx, on=KEY)
    df = df.merge(tracker_scans(), on=KEY, how="left")
    out = {"sybil_unreadable": int(bad)}
    print("Days to diagnosis on the cancer scans:", df.loc[df.label == 1, "days_to_dx"].describe().round(0).to_dict())

    yr1 = df[(df.label == 0) | (df.days_to_dx <= 365)]
    yr2 = df[((df.label == 0) & (df.days_free >= 730)) | ((df.label == 1) & (df.days_to_dx <= 730))]
    newest = df[(df.label == 0) | (df.days_to_dx <= 365)].sort_values("study_yr").groupby("pid").tail(1)
    anchors = yr1[yr1["tracker"].notna()]
    report(yr1, "A. cancer within 1 year, per scan", ["stage1", "risk1"], out)
    report(yr2, "B. cancer within 2 years, per scan", ["stage1", "risk2"], out)
    report(newest, "C. one scan per patient, cancer within 1 year", ["stage1", "risk1"], out)
    report(anchors, "D. scans with 2 screenings, cancer within 1 year", ["tracker", "stage1", "risk1"], out)
    test = yr1[yr1["split"] == "test"]
    report(test, "A, our test split only", ["stage1", "risk1"], out)

    # ----- 1b. The same question WITHOUT telling our model where the cancer is (val cancers only:
    # step3_realistic.py located them with the blob finder on NLST's records, like the controls)
    rec = pd.read_csv(ROOT / "checks" / "stage1_realistic.csv")
    blob = rec[rec["found"]].groupby(KEY, as_index=False).agg(blob=("score", "max"))   # any blob, hit or not
    val = yr1[yr1["split"] == "val"].merge(blob, on=KEY, how="left")
    val["no_box"] = val["stage1"].where(val["label"] == 0, val["blob"])                  # controls: unchanged
    found = val["no_box"].notna()
    out["G_cancer_scans_found"] = [int((found & (val.label == 1)).sum()), int((val.label == 1).sum())]
    print("val cancer scans where the blob finder found any nodule:", out["G_cancer_scans_found"])
    report(val[found], "G1. val, our model without the boxes, scans with a blob only", ["no_box", "risk1"], out)
    val["no_box"] = val["no_box"].fillna(val["no_box"].min() - 1)                        # missed = lowest score
    report(val, "G2. val, our model without the boxes, missed cancers scored lowest", ["no_box", "stage1", "risk1"], out)

    # ----- 1c. The same on ALL our val cancers (not only Sybil-test ones; our model only, more cancers)
    v = stage1_scans()
    v = v[v["split"] == "val"].merge(ctx, on=KEY)
    v = v[(v.label == 0) | (v.days_to_dx <= 365)]
    hit = rec[rec["found"]].groupby(KEY, as_index=False).agg(blob=("score", "max"), hit=("is_cancer", "max"))
    v = v.merge(hit, on=KEY, how="left")
    v["no_box"] = v["stage1"].where(v["label"] == 0, v["blob"])
    c = v.label == 1
    out["H_val_cancer_scans"] = {"all": int(c.sum()), "blob found": int(v[c].blob.notna().sum()),
                                 "blob on the cancer": int((v[c].hit == True).sum())}   # noqa: E712
    print("all val cancer scans:", out["H_val_cancer_scans"])
    report(v[v.no_box.notna()], "H1. all val, without the boxes, scans with a blob only", ["no_box"], out)
    report(v[(~c) | (v.hit == True)], "H2. all val, blob on the cancer", ["no_box"], out)   # noqa: E712
    v["no_box"] = v["no_box"].fillna(v["no_box"].min() - 1)
    report(v, "H3. all val, without the boxes, missed cancers scored lowest", ["no_box", "stage1"], out)

    # ----- 2. Each model on everything it has not seen (different patients, so not paired)
    held = stage1_scans().merge(ctx, on=KEY)
    held = held[(held.label == 0) | (held.days_to_dx <= 365)]
    report(held, "E. Stage 1 alone, all our val+test patients", ["stage1"], out)
    idx = pd.read_csv(ROOT / "patches" / "index.csv")
    idx = idx[idx["kind"] != "random"][KEY + ["series_uid", "label"]].drop_duplicates()
    syb = idx.merge(sybil, on="series_uid").merge(ctx, on=KEY)
    syb = syb[(syb.label == 0) | (syb.days_to_dx <= 365)]
    report(syb, "F. Sybil alone, all its test patients in our cohort", ["risk1"], out)
    print("\nCorrelation of the two scores on A:", round(yr1["stage1"].corr(yr1["risk1"], method="spearman"), 2))
    out["ties_risk1_A"] = int((yr1["risk1"].round(6) == 0).sum())
    print("scans in A with Sybil risk1 = 0 (ties):", out["ties_risk1_A"])
    report(yr1, "A, with Sybil's 6-year risk instead of 1-year", ["stage1", "risk6"], out)
    out["spearman_A"] = yr1["stage1"].corr(yr1["risk1"], method="spearman")
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
