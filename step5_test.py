"""
Step 5 - TESTING.md section 11: the pre-declared numbers on the final split, computed ONE way.

Everything here is fixed before the test run (git tag pre-test) and dry-run on val first:
  python step5_test.py --split val     dry run: same code, val files (val numbers already known)
  python step5_test.py --split test    ONCE, after checks/step5/run_test.sh has scored test

Pre-declared (TESTING.md 9.2):
  H1  Stage 1 AUC > size-only AUC on cancer vs benign patches with a measurable uniform size
      (paired participant bootstrap CI of the difference excludes 0)
  H2  primary: k2_early_e50, gru - gru_repeat > 0, fixed 50 epochs, 5 seeds averaged (CI excludes 0)
  Secondary / descriptive: every other ladder pair of the 4 declared settings (Holm over the
  primary setting's secondary pairs), size + growth / size only / score trend baselines (fitted
  on train windows), operating points and PR-AUC, calibration (Platt fitted on ALL val patches,
  applied unchanged), and the step 4c tracker (best-val-epoch, the report's original method).

Reads : models/stage1_<split>_predictions.csv, models/stage1_val_predictions.csv, checks/sizes.csv,
        models/ablation_<setting>_<split>_scores.csv, models/stage2_results.csv
Writes: checks/step5/s11_<split>_hypotheses.csv, _ladder.csv, _metrics.csv, _calibration.csv, _tracker.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from config import CHECK_DIR, MODEL_DIR, TRACK_DIR
from runlog import RunLog
from step3_evaluate import delong, sens_at_spec, spec_at_sens
from step4_tracker import make_windows
from step5_ablation import PAIRS
from step5_checks import SIZE, Z, Z_POWER, auc, auc_ci, counts, diff_test

DECLARED = {"k2_early_e50": (2, True), "k2_e50": (2, False), "k3_e50": (3, False),
            "k2_early_plain_e50": (2, True)}
PRIMARY = "k2_early_e50"
TRACKER_SETTINGS = ["k2", "k3", "k2_early", "k1", "k3_plain"]
OUT = CHECK_DIR / "step5"


def operating_points(y, s):
    return {"auc": auc(y, s), "spec90": spec_at_sens(y, s, 0.9), "spec95": spec_at_sens(y, s, 0.95),
            "sens_at_spec90": sens_at_spec(y, s, 0.9), "average_precision": average_precision_score(y, s),
            "prevalence": float(np.mean(y))}


def ece(y, p):
    bins = np.clip((p * 10).astype(int), 0, 9)
    return float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
                     for b in range(10) if (bins == b).any()))


def stage1_part(split, sizes):
    pred = pd.read_csv(MODEL_DIR / f"stage1_{split}_predictions.csv")
    cb = pred[pred.kind != "random"].copy()
    s = sizes[sizes.folder == "patches"].set_index("file")
    cb["size_all"] = cb.file.map(s[SIZE])
    cb["size"] = cb["size_all"].where(~cb.file.map(s["border_400"]).astype(bool))
    assert cb["size_all"].notna().all(), "checks/sizes.csv lacks some patches"
    m = cb[cb["size"].notna()]
    hyp, met = [], []
    for subset, df, col in (("measurable (H1)", m, "size"), ("all, edge-touching as measured", cb, "size_all")):
        t = diff_test(df, "score", col)
        hyp.append({"hypothesis": "H1" if subset.endswith("(H1)") else "H1 (sensitivity)",
                    "setting": "stage1_patches", "subset": subset, "model": "stage1", "comparison": "size_only",
                    "auc_model": auc(df.label, df.score), "auc_comparison": auc(df.label, df[col]), **t,
                    "p_delong": delong(df.label, df.score, df[col])[2], **counts(df)})
    for subset, df in (("cancer vs benign, measurable", m), ("cancer vs benign, all", cb), ("all patches", pred)):
        for model, col in (("stage1", "score"), ("size_only", "size_all" if "all" in subset else "size")):
            if col not in df:
                continue
            a, lo, hi = auc_ci(df, col)
            met.append({"setting": "stage1_patches", "subset": subset, "model": model, "auc_lo": lo, "auc_hi": hi,
                        **operating_points(df.label.values, df[col].values), **counts(df)})

    # calibration: Platt scaling fitted once on ALL val cancer-vs-benign patches, applied unchanged
    val = pd.read_csv(MODEL_DIR / "stage1_val_predictions.csv")
    val = val[val.kind != "random"]
    platt = LogisticRegression().fit(val[["score"]].values, val.label)
    y = cb.label.values
    cal = []
    for kind, p in (("sigmoid(logit)", 1 / (1 + np.exp(-cb.score.values))),
                    ("Platt fitted on val", platt.predict_proba(cb[["score"]].values)[:, 1])):
        cal.append({"subset": "cancer vs benign", "scores": kind, "brier": float(np.mean((p - y) ** 2)),
                    "brier_prevalence_only": float(np.mean((y.mean() - y) ** 2)), "ece": ece(y, p),
                    "mean_predicted": float(p.mean()), "prevalence": float(y.mean()), **counts(cb)})
    return hyp, met, cal


def window_baselines(split, setting, sizes):
    """Score trend, size + growth and size only, fitted on the TRAIN windows of the setting."""
    k, early = DECLARED[setting]
    t = pd.read_csv(TRACK_DIR / "tracks.csv")
    emb = np.load(TRACK_DIR / "embeddings.npz")
    info, rows = make_windows(t, k, early)
    size = sizes[sizes.folder == "tracks"].set_index("file")[SIZE]
    info["logit_new"], info["logit_old"] = emb["logit"][rows[:, -1]], emb["logit"][rows[:, 0]]
    info["size_new"] = size.reindex(t.file.values[rows[:, -1]]).values
    info["growth"] = info["size_new"] - size.reindex(t.file.values[rows[:, -2]]).values
    tr, ev = info[info.split == "train"], info[info.split == split]
    feats = {"trend": lambda w: np.c_[w.logit_new, w.logit_new - w.logit_old],
             "size_growth": lambda w: np.c_[w.size_new, w.growth], "size_only": lambda w: np.c_[w.size_new]}
    out = ev[["track_id"]].copy()
    for name, f in feats.items():
        out[name] = LogisticRegression(max_iter=1000).fit(f(tr), tr.label).decision_function(f(ev))
    return out


def ladder_part(split, sizes):
    rows, met = [], []
    for setting in DECLARED:
        path = MODEL_DIR / f"ablation_{setting}_{split}_scores.csv"
        df = pd.read_csv(path).merge(window_baselines(split, setting, sizes), on="track_id")
        log = pd.read_csv(MODEL_DIR / f"ablation_{setting}_{split}.csv")
        per_seed = log.pivot(index="seed", columns="model", values="auc")
        for m1, m2, what in PAIRS + [("gru", "size_growth", "size + growth baseline"),
                                     ("gru", "trend", "score trend"), ("stage1", "size_only", "size only (windows)")]:
            t = diff_test(df, m1, m2)
            se = (t["hi"] - t["lo"]) / (2 * Z)
            primary = setting == PRIMARY and (m1, m2) == ("gru", "gru_repeat")
            rows.append({"hypothesis": "H2 (primary)" if primary else "secondary", "setting": setting,
                         "model": m1, "comparison": m2, "measures": what,
                         "auc_model": auc(df.label, df[m1]), "auc_comparison": auc(df.label, df[m2]), **t,
                         "p_delong": delong(df.label, df[m1], df[m2])[2],
                         "seed_sd": (per_seed[m1] - per_seed[m2]).std() if m2 in per_seed and m1 in per_seed else np.nan,
                         "detectable_diff": Z_POWER * se, **counts(df)})
        for m in ("stage1", "linear_new", "mlp_new", "gru_repeat", "gru", "gru_reversed", "mlp_concat",
                  "gru@reversed", "gru@shuffled", "trend", "size_growth", "size_only"):
            a, lo, hi = auc_ci(df, m)
            met.append({"setting": setting, "subset": "windows", "model": m, "auc_lo": lo, "auc_hi": hi,
                        **operating_points(df.label.values, df[m].values), **counts(df)})
    out = pd.DataFrame(rows)
    sec = out[(out.setting == PRIMARY) & (out.hypothesis == "secondary")].sort_values("p_boot")
    adj = np.maximum.accumulate([min(1.0, (len(sec) - i) * p) for i, p in enumerate(sec.p_boot)])
    out.loc[sec.index, "p_holm"] = adj
    return out, met


def tracker_part(split):
    r = pd.read_csv(MODEL_DIR / "stage2_results.csv")
    r = r[(r.split == split) & r.setting.isin(TRACKER_SETTINGS)]
    return r.sort_values("time").groupby("setting").tail(1)      # the newest run per setting


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    split = parser.parse_args().split
    run = RunLog(split=split)
    sizes = pd.read_csv(CHECK_DIR / "sizes.csv")
    hyp, met, cal = stage1_part(split, sizes)
    ladder, met2 = ladder_part(split, sizes)
    hyp = pd.concat([pd.DataFrame(hyp), ladder[ladder.hypothesis == "H2 (primary)"]], ignore_index=True)
    # PASS: CI of the difference above 0; FAIL: below 0; INCONCLUSIVE: the CI includes 0
    hyp["status"] = np.select([hyp["lo"] > 0, hyp["hi"] < 0], ["PASS", "FAIL"], "INCONCLUSIVE")
    files = {"hypotheses": hyp, "ladder": ladder, "metrics": pd.DataFrame(met + met2),
             "calibration": pd.DataFrame(cal), "tracker": tracker_part(split)}
    outputs = []
    for name, df in files.items():
        path = OUT / f"s11_{split}_{name}.csv"
        df.to_csv(path, index=False)
        outputs.append(path)
    print(hyp[["hypothesis", "setting", "subset", "model", "comparison", "diff", "lo", "hi", "p_boot", "status"]]
          .to_string(index=False))
    run.done(outputs, notes="TESTING.md 11: H1, H2 and the declared secondary numbers")


if __name__ == "__main__":
    main()
