"""
Step 6d - Every model, hypothesis and validity check of FUTURE.md on the future cohort (CPU).

Per encoder (E0 frozen, E1 retrained baseline, E2 with hard negatives; E2 uses fold f's own
encoder for the windows it scores and for the windows it trains on), 5-fold CV inside step 6:
the ladder of step 5 (50 fixed epochs, 5 seeds, weight-matched MLPs), the encoder's own score,
size / size + growth (logistic regression on step 5's uniform diameter) and, for E0, the
zero-shot step 5 models trained on main-cohort windows. Out-of-fold scores are pooled.

Writes: results/future/scores_<enc>_k<k>.csv   one row per window, every model's score
        results/future/auc.csv, pairs.csv, hypotheses.csv, subgroups.csv, spec95.csv, checks.csv
        results/future/sizes.csv (cached), anchor_grid.png, SUMMARY.md
Run   : python step6_evaluate.py
"""
import math
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import MODEL_DIR, ROOT, SEED
from runlog import RunLog
from step3_evaluate import bootstrap, bootstrap_samples
from step4_tracker import Tracker, make_windows
from step5_ablation import MLP, MLPDiff, fit, matched_width, n_weights, predict, view
from step5_movers import at_sens
from step6_cohort import OUT as FUT
from step6_tracks import CUBES

RES = ROOT / "results" / "future"
SEEDS, EPOCHS, FOLDS = 5, 50, 5
ZERO_SHOT = MODEL_DIR / "ablation_models" / "k2_early_e50"
MODELS = ["cnn", "linear_new", "mlp_new", "gru_repeat", "gru", "mlp_diff", "mlp_concat", "size", "size_growth"]
PAIRS = [("gru", "gru_repeat", "history, same architecture"), ("gru", "cnn", "tracker vs the CNN alone"),
         ("gru", "size_growth", "tracker vs size + growth"), ("size_growth", "size", "growth vs size"),
         ("mlp_diff", "mlp_new", "the change input, no recurrence"), ("gru", "mlp_diff", "recurrence"),
         ("zero_shot_gru", "cnn", "main-cohort GRU, unchanged, vs the CNN"),
         ("zero_shot_gru", "zero_shot_gru_repeat", "main-cohort GRU: history")]
sig = lambda v: 1 / (1 + np.exp(-v))                                   # noqa: E731


# ---------- data ------------------------------------------------------------------------------

def sizes(tracks):
    path = RES / "sizes.csv"
    if path.exists():
        s = pd.read_csv(path)
        if set(s.file) >= set(tracks.file):
            return s.set_index("file")
    from step5_size import measure_file
    with Pool(8) as pool:
        m = pool.map(measure_file, [CUBES / f for f in tracks.file])
    s = pd.DataFrame(m).assign(file=tracks.file.values)
    s.to_csv(path, index=False)
    return s.set_index("file")


def load(k):
    tracks = pd.read_csv(FUT / "tracks.csv")
    cohort = pd.read_csv(FUT / "cohort.csv").set_index("pid")
    win, rows = make_windows(tracks, k, False)
    win = win.join(cohort[["fold", "days_to_dx", "long_dia", "can_scr"]], on="pid")
    sz = sizes(tracks)["diam_long_400"].reindex(tracks.file).to_numpy()
    win["size_new"], win["size_prev"] = sz[rows[:, -1]], sz[rows[:, -2]]
    win["src_prev"] = tracks.source.to_numpy()[rows[:, -2]]
    win["near_prev"] = tracks.nearest_mm.to_numpy()[rows[:, -2]]
    return tracks, win, rows


def embeddings(enc, fold):
    name = f"{enc}_f{fold}" if enc == "E2" else enc
    return np.load(FUT / f"emb_{name}.npz")


# ---------- one encoder, all models, 5-fold CV --------------------------------------------------

def score_encoder(enc, tracks, win, rows, k):
    out = win[["track_id", "pid", "label", "fold", "anchor_yr", "days_to_dx", "long_dia", "can_scr",
               "size_new", "size_prev"]].copy()
    for m in MODELS:
        out[m] = np.nan
    target = n_weights(Tracker())
    nets = {"linear_new": ("new", lambda: MLP(128, 0)), "mlp_new": ("new", lambda: MLP(128, matched_width(128, target))),
            "gru_repeat": ("repeat", lambda: Tracker()), "gru": ("full", lambda: Tracker()),
            "mlp_diff": ("full", lambda: MLPDiff(matched_width(256, target))),
            "mlp_concat": ("full", lambda: MLP(128 * k, matched_width(128 * k, target)))}
    for f in range(FOLDS):
        e = embeddings(enc, f)
        assert (e["files"] == tracks.file.to_numpy(dtype=str)).all(), f"emb_{enc} is out of date"
        tr, ev = np.flatnonzero(win.fold != f), np.flatnonzero(win.fold == f)
        y_tr = torch.tensor(win.label.values[tr], dtype=torch.float32)[:, None]
        x_tr = torch.tensor(e["aug"])[torch.tensor(rows[tr])]
        x_ev = torch.tensor(e["centre"])[torch.tensor(rows[ev])]
        out.loc[out.index[ev], "cnn"] = e["logit"][rows[ev, -1]]
        for name, (how, build) in nets.items():
            s = []
            for seed in range(SEED, SEED + SEEDS):
                torch.manual_seed(seed)
                model, _ = fit(build(), view(x_tr, how), y_tr, EPOCHS, view(x_ev, how), win.label.values[ev])
                s.append(predict(model, view(x_ev, how)))
            out.loc[out.index[ev], name] = np.mean(s, axis=0)
        for name, cols in (("size", ["size_new"]), ("size_growth", ["size_new", "growth"])):
            d = out.assign(growth=out.size_new - out.size_prev)
            lr = LogisticRegression().fit(d.iloc[tr][cols].values, d.iloc[tr].label)
            out.loc[out.index[ev], name] = lr.decision_function(d.iloc[ev][cols].values)
        if enc == "E0" and k == 2:                                     # zero-shot: nothing fitted here
            for name, how in (("zero_shot_gru", "full"), ("zero_shot_gru_repeat", "repeat")):
                s = []
                for seed in range(SEED, SEED + SEEDS):
                    m = Tracker()
                    m.load_state_dict(torch.load(ZERO_SHOT / f"{name.removeprefix('zero_shot_')}_s{seed}.pt"))
                    s.append(predict(m, view(x_ev, how)))
                out.loc[out.index[ev], name] = np.mean(s, axis=0)
        print(f"  {enc} k{k} fold {f}: trained on {len(tr)} windows ({int(y_tr.sum())} cancer), "
              f"scored {len(ev)}", flush=True)
    return out


# ---------- statistics --------------------------------------------------------------------------

def auc_table(d, models, enc, k, group="all"):
    rows = []
    for m in models:
        lo, hi = bootstrap(d, lambda s, m=m: roc_auc_score(s.label, s[m]))
        rows.append({"encoder": enc, "k": k, "group": group, "model": m, "auc": roc_auc_score(d.label, d[m]),
                     "lo": lo, "hi": hi, "n": len(d), "n_cancer": int(d.label.sum())})
    return rows


def pair_table(d, pairs, enc, k, group="all"):
    pairs = [p for p in pairs if p[0] in d and p[1] in d and d[p[0]].notna().all() and d[p[1]].notna().all()]
    if not pairs or d.label.nunique() < 2:
        return []
    stat = lambda s: [roc_auc_score(s.label, s[a]) - roc_auc_score(s.label, s[b]) for a, b, _ in pairs]  # noqa: E731
    vals = bootstrap_samples(d, stat)
    point = stat(d)
    rows = []
    for i, (a, b, what) in enumerate(pairs):
        lo, hi = np.percentile(vals[:, i], [2.5, 97.5])
        rows.append({"encoder": enc, "k": k, "group": group, "model": a, "comparison": b, "measures": what,
                     "diff": point[i], "lo": lo, "hi": hi, "p_boot": float(2 * min((vals[:, i] <= 0).mean(), (vals[:, i] >= 0).mean())),
                     "detectable": 2.8 * vals[:, i].std(), "n": len(d), "n_cancer": int(d.label.sum())})
    return rows


def subgroups(d):
    yrs = d.days_to_dx / 365.25
    return {"all": d.index,
            "dx 1-2 y": d.index[(d.label == 0) | yrs.between(1, 2)],
            "dx 2-4 y": d.index[(d.label == 0) | yrs.between(2, 4, inclusive="right")],
            "dx > 2 y": d.index[(d.label == 0) | (yrs > 2)],
            "dx > 1 y": d.index[(d.label == 0) | (yrs > 1)],
            ">= 8 mm": d.index[d.long_dia >= 8]}


# ---------- validity checks ---------------------------------------------------------------------

def checks(tracks, win):
    cohort = pd.read_csv(FUT / "cohort.csv")
    located = set(tracks.loc[tracks.study_yr == tracks.anchor_yr, "pid"])
    rows = []
    for lab in (1, 0):
        c = cohort[cohort.label == lab]
        rows.append({"check": f"located at the anchor, label {lab}", "value": c.pid.isin(located).mean(),
                     "n": len(c)})
    rows.append({"check": "located rate difference (cases - controls), points",
                 "value": 100 * (rows[0]["value"] - rows[1]["value"]), "n": len(cohort)})
    in_win = cohort[cohort.pid.isin(win.pid)]
    rows.append({"check": "participants with a k=2 window, label 1 / label 0",
                 "value": f"{int(in_win.label.sum())} / {int((in_win.label == 0).sum())}", "n": len(in_win)})
    d = win.assign(snapped=(win.src_prev == "known").astype(int))
    rows.append({"check": "AUC of the snapping flag (previous cube) for the label",
                 "value": roc_auc_score(d.label, d.snapped), "n": len(d)})
    near = d.near_prev.fillna(d.near_prev.max())
    rows.append({"check": "AUC of -distance to the nearest record (previous cube)",
                 "value": roc_auc_score(d.label, -near), "n": len(d)})
    series = pd.read_parquet(ROOT / "app_data" / "tables" / "series.parquet")[["SeriesInstanceUID", "ConvolutionKernel",
                                                                              "Manufacturer"]]
    scr = pd.read_csv(FUT / "screens.csv").merge(series, on="SeriesInstanceUID", how="left")
    acq = scr.set_index(["pid", "study_yr"])
    changed = []
    for r in win.itertuples():
        a = acq.loc[(r.pid, r.newest_yr)]
        prev = tracks[(tracks.track_id == r.track_id) & (tracks.study_yr < r.newest_yr)].study_yr.max()
        b = acq.loc[(r.pid, int(prev))]
        changed.append(int(a.ConvolutionKernel != b.ConvolutionKernel or a.Manufacturer != b.Manufacturer))
    rows.append({"check": "AUC of an acquisition change (kernel or manufacturer) for the label",
                 "value": roc_auc_score(win.label, changed), "n": len(win)})
    rows.append({"check": "acquisition changed, cases / controls",
                 "value": f"{np.mean([c for c, l in zip(changed, win.label) if l]):.2f} / "
                          f"{np.mean([c for c, l in zip(changed, win.label) if not l]):.2f}", "n": len(win)})
    return pd.DataFrame(rows)


def label_sensitivity(d):
    """Cases whose lesion's lobe has a record at an earlier screening too (more likely the tumour)."""
    rec = pd.read_csv(FUT / "records.csv")
    coh = pd.read_csv(FUT / "cohort.csv").set_index("pid")
    keep = []
    for r in d.itertuples():
        if r.label == 0:
            keep.append(True)
            continue
        rr = rec[(rec.pid == r.pid) & (rec.study_yr < coh.loc[r.pid, "anchor_yr"])]
        keep.append(bool((rr.sct_epi_loc == coh.loc[r.pid, "lobe"]).any()))
    return d.index[np.array(keep)]


def grid(tracks):
    a = tracks[tracks.study_yr == tracks.anchor_yr]
    picks = pd.concat([a[a.label == 1].sample(min(10, (a.label == 1).sum()), random_state=SEED),
                       a[a.label == 0].sample(min(10, (a.label == 0).sum()), random_state=SEED)])
    fig, ax = plt.subplots(2, 10, figsize=(15, 3.4))
    for i, r in enumerate(picks.itertuples()):
        c = np.load(CUBES / r.file)
        axis = ax[0 if r.label else 1, i % 10]
        axis.imshow(np.clip(c[36], -1000, 400), cmap="gray")
        axis.set_title(f"{r.pid}", fontsize=7)
    for axis in ax.ravel():
        axis.axis("off")
    ax[0, 0].text(-20, 36, "cases", rotation=90, va="center")
    ax[1, 0].text(-20, 36, "controls", rotation=90, va="center")
    fig.tight_layout()
    fig.savefig(RES / "anchor_grid.png", dpi=90)
    plt.close(fig)


# ---------- main --------------------------------------------------------------------------------

def main():
    run = RunLog(split="future (5-fold CV)", seeds=f"{SEED}-{SEED + SEEDS - 1}", epochs=EPOCHS)
    RES.mkdir(parents=True, exist_ok=True)
    aucs, pairs, subs, specs, hyp = [], [], [], [], []
    scores = {}
    for k in (2, 3):
        tracks, win, rows = load(k)
        if win.label.sum() < 10:
            print(f"k={k}: only {int(win.label.sum())} cancer windows, skipped")
            continue
        for enc in ("E0", "E1", "E2"):
            if not all((FUT / f"emb_{enc}_f{f}.npz" if enc == "E2" else FUT / f"emb_{enc}.npz").exists() for f in range(FOLDS)):
                print(f"{enc}: embeddings missing, skipped")
                continue
            d = score_encoder(enc, tracks, win, rows, k)
            d.to_csv(RES / f"scores_{enc}_k{k}.csv", index=False)
            scores[(enc, k)] = d
            models = [m for m in MODELS + ["zero_shot_gru", "zero_shot_gru_repeat"] if m in d and d[m].notna().all()]
            aucs += auc_table(d, models, enc, k)
            pairs += pair_table(d, PAIRS, enc, k)
            for g, idx in subgroups(d).items():
                if g != "all":
                    sub = d.loc[idx].reset_index(drop=True)
                    if sub.label.sum() >= 8:
                        subs += pair_table(sub, PAIRS[:3], enc, k, g)
            sens_idx = label_sensitivity(d)
            subs += pair_table(d.loc[sens_idx].reset_index(drop=True), PAIRS[:3], enc, k, "cases with an earlier same-lobe record")
            for m in models:
                r = at_sens(d.label.to_numpy(), sig(d[m].to_numpy()))
                specs.append({"encoder": enc, "k": k, "model": m, **r})
    pairs_df = pd.DataFrame(pairs)

    # H5: E2 cnn - E1 cnn, paired on the same windows (k = 2)
    if ("E1", 2) in scores and ("E2", 2) in scores:
        d = scores[("E1", 2)][["pid", "label", "cnn"]].rename(columns={"cnn": "E1_cnn"})
        d["E2_cnn"] = scores[("E2", 2)]["cnn"].values
        d["E1_gru"], d["E2_gru"] = scores[("E1", 2)]["gru"].values, scores[("E2", 2)]["gru"].values
        extra = pair_table(d, [("E2_cnn", "E1_cnn", "hard negatives in the CNN"),
                               ("E2_gru", "E1_gru", "hard negatives, tracker")], "E2 vs E1", 2)
        pairs_df = pd.concat([pairs_df, pd.DataFrame(extra)], ignore_index=True)

    def find(enc, a, b, k=2):
        r = pairs_df[(pairs_df.encoder == enc) & (pairs_df.k == k) & (pairs_df.model == a) & (pairs_df.comparison == b)]
        return r.iloc[0] if len(r) else None
    for hid, enc, a, b in (("H3 (primary)", "E0", "gru", "gru_repeat"), ("H4", "E0", "gru", "cnn"),
                           ("H5", "E2 vs E1", "E2_cnn", "E1_cnn"), ("H6", "E2", "gru", "gru_repeat")):
        r = find(enc, a, b)
        if r is None:
            hyp.append({"hypothesis": hid, "comparison": f"{enc}: {a} - {b}", "status": "NOT RUN"})
            continue
        status = "PASS" if r.lo > 0 else ("FAIL" if r.hi < 0 else "INCONCLUSIVE")
        hyp.append({"hypothesis": hid, "comparison": f"{enc}: {a} - {b}", "diff": r["diff"], "lo": r.lo, "hi": r.hi,
                    "p_boot": r.p_boot, "detectable": r.detectable, "n": r.n, "n_cancer": r.n_cancer, "status": status})

    tracks, win, _ = load(2)
    chk = checks(tracks, win)
    grid(tracks)
    for name, df in (("auc", pd.DataFrame(aucs)), ("pairs", pairs_df), ("subgroups", pd.DataFrame(subs)),
                     ("spec95", pd.DataFrame(specs)), ("hypotheses", pd.DataFrame(hyp)), ("checks", chk)):
        df.to_csv(RES / f"{name}.csv", index=False)
    summary(pd.DataFrame(hyp), pd.DataFrame(aucs), pairs_df, pd.DataFrame(subs), pd.DataFrame(specs), chk)
    run.done([str(RES / "SUMMARY.md")], notes="step 6 future cohort")


def summary(hyp, aucs, pairs, subs, specs, chk):
    ci = lambda r, sign=True: (f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" if sign
                               else f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")  # noqa: E731
    L = ["# Step 6: future cancer from pre-diagnosis nodules (FUTURE.md)", "",
         "Generated by `python step6_evaluate.py`. Fresh NLST participants only; cases and controls located the "
         "same way; controls size- and year-matched (hard negatives). 5-fold CV, out-of-fold scores pooled. "
         "95% CIs from 2,000 participant resamples.", "", "## Hypotheses", "",
         "| hypothesis | comparison | difference [95% CI] | p | detectable | cancers | status |", "|---|---|---|---|---|---|---|"]
    for _, r in hyp.iterrows():
        if r.get("status") == "NOT RUN":
            L.append(f"| {r.hypothesis} | {r.comparison} | – | – | – | – | NOT RUN |")
        else:
            L.append(f"| {r.hypothesis} | {r.comparison} | {ci(r)} | {r.p_boot:.2f} | {r.detectable:.3f} | "
                     f"{int(r.n_cancer)} | {r.status} |")
    for k in sorted(aucs.k.unique()):
        L += ["", f"## AUC per model (k = {k})", "", "| model | " + " | ".join(sorted(aucs[aucs.k == k].encoder.unique())) + " |",
              "|---|" + "---|" * aucs[aucs.k == k].encoder.nunique()]
        a = aucs[aucs.k == k]
        for m in a.model.unique():
            cells = []
            for enc in sorted(a.encoder.unique()):
                r = a[(a.encoder == enc) & (a.model == m)]
                cells.append(ci(r.iloc[0], False) if len(r) else "–")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        n = a.iloc[0]
        L.append(f"\n{int(n.n)} windows, {int(n.n_cancer)} cancers.")
    L += ["", "## Paired differences (all windows)", "", "| encoder | k | comparison | difference [95% CI] | detectable |",
          "|---|---|---|---|---|"]
    for _, r in pairs[pairs.group == "all"].iterrows():
        L.append(f"| {r.encoder} | {r.k} | {r.model} − {r.comparison} ({r.measures}) | {ci(r)} | {r.detectable:.3f} |")
    if len(subs):
        L += ["", "## Subgroups (k = 2)", "", "| encoder | group | comparison | difference [95% CI] | cancers |", "|---|---|---|---|---|"]
        for _, r in subs[subs.k == 2].iterrows():
            L.append(f"| {r.encoder} | {r.group} | {r.model} − {r.comparison} | {ci(r)} | {int(r.n_cancer)} |")
    L += ["", "## Specificity at 95% sensitivity (k = 2, own threshold per model)", "",
          "| encoder | model | threshold | cancers kept | benign rejected | specificity |", "|---|---|---|---|---|---|"]
    for _, r in specs[specs.k == 2].iterrows():
        L.append(f"| {r.encoder} | {r.model} | {r.threshold:.3f} | {r.cancers_kept} / {r.n_cancer} | "
                 f"{r.benign_rejected} / {r.n_benign} | {r.specificity:.3f} |")
    L += ["", "## Validity checks (FUTURE.md section 7)", "", "| check | value | n |", "|---|---|---|"]
    for _, r in chk.iterrows():
        v = f"{r.value:.3f}" if isinstance(r.value, float) else r.value
        L.append(f"| {r.check} | {v} | {r.n} |")
    L += ["", "![anchor cubes](anchor_grid.png)"]
    (RES / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())      # the Windows console is cp1252


if __name__ == "__main__":
    main()
