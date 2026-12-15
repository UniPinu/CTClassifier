"""
Step 5 - Movers and specificity at 95% sensitivity, on the pooled out-of-fold windows (option A).

Data: models/ablation_k2_early_e50_outercv_scores.csv (step5_outer_cv.py): every train + val window
(2 screenings, one year early) scored by encoders and GRUs that never saw its patient. 1,540 windows,
139 cancers, 987 participants. The test split is not used.

Models compared (scores are probabilities, sigmoid of the logit):
  cnn     the CNN's score of the newest cube (out-of-fold encoder)
  gru     the GRU tracker, as implemented (every window)
  hybrid  the GRU only where the CNN is unsure: GRU score if cnn < 0.92, else the CNN score

For each model separately: the threshold that keeps 95% of the cancers (the k-th highest cancer
score, k = ceil(0.95 * n_cancer)), then how many benign windows fall below it (rejected).
95% CIs: 2,000 resamples of whole participants; thresholds are re-chosen inside every resample.

Writes: results/movers/movers.png, results/movers/spec95.csv, results/movers/SUMMARY.md
Run   : python step5_movers.py
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import MODEL_DIR, N_BOOTSTRAP, ROOT, SEED

CUT = 0.92                    # the hybrid hands over to the GRU below this CNN score
SENS = 0.95
OUT = ROOT / "results" / "movers"
# --data: which scores. name -> (file in models/, output folder, what the windows are, what the CNN is)
DATA = {
    "outercv": ("ablation_k2_early_e50_outercv_scores.csv", "movers",
                "out-of-fold train + val windows",
                "The CNN here is the out-of-fold encoder (trained on 40% of the data), weaker than stage1_final.pt."),
    "outercv_full": ("ablation_k2_early_e50_outercv_full_scores.csv", "movers_full",
                     "out-of-fold train + val windows, full-strength CNN",
                     "The CNN of each fold is trained on all train + val participants outside the fold (~68% of the "
                     "cohort, as much as stage1_final.pt), 120 epochs, last epoch kept (step5_outer_cv_full.py)."),
    "val_final": ("ablation_k2_early_e50_val_scores.csv", "movers_val_final",
                  "validation windows, stage1_final.pt",
                  "The CNN is stage1_final.pt itself; only validation windows are clean for it (it trained on the "
                  "training patients), so this uses 36 cancers instead of 139."),
}
BENIGN, CANCER, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#8a8a8a"
sig = lambda v: 1 / (1 + np.exp(-v))                                  # noqa: E731


def threshold(y, s, sens=SENS):
    """Highest threshold that keeps at least `sens` of the cancers (score >= threshold = flagged)."""
    pos = np.sort(s[y == 1])[::-1]
    return pos[math.ceil(sens * len(pos)) - 1]


def at_sens(y, s):
    t = threshold(y, s)
    return {"threshold": t, "cancers_kept": int((s[y == 1] >= t).sum()), "n_cancer": int((y == 1).sum()),
            "benign_rejected": int((s[y == 0] < t).sum()), "n_benign": int((y == 0).sum()),
            "sensitivity": float((s[y == 1] >= t).mean()), "specificity": float((s[y == 0] < t).mean()),
            "auc": roc_auc_score(y, s)}


def bootstrap(d, models, n=N_BOOTSTRAP):
    """Participant resampling; per resample: specificity and AUC of every model."""
    rng = np.random.default_rng(SEED)
    groups = [g.index.to_numpy() for _, g in d.groupby("pid")]
    y_all, out = d["label"].to_numpy(), []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        y = y_all[idx]
        out.append({m: at_sens(y, d[m].to_numpy()[idx]) for m in models})
    return out


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi


def panel(ax, d, model, title, res):
    """CNN score (x) against the model's final score (y), logit axes; dashed lines = 95%-sens thresholds."""
    eps = 1e-4
    x, y = d["cnn"].clip(eps, 1 - eps), d[model].clip(eps, 1 - eps)
    for lab, colour, marker, name in ((0, BENIGN, "o", "benign"), (1, CANCER, "^", "cancer")):
        m = d["label"] == lab
        ax.scatter(x[m], y[m], s=22 if lab else 14, c=colour, marker=marker, alpha=0.9 if lab else 0.45,
                   edgecolors="white", linewidths=0.6, label=f"{name} ({m.sum()})", zorder=3 if lab else 2)
    ax.plot([eps, 1 - eps], [eps, 1 - eps], color=MUTED, lw=1, zorder=1)
    tc, tm = res["cnn"]["threshold"], res[model]["threshold"]
    ax.axvline(tc, color=INK, lw=1, ls="--", zorder=1)
    ax.axhline(tm, color=INK, lw=1, ls="--", zorder=1)
    ax.text(tc, 0.9998, f" CNN threshold {tc:.3f}", fontsize=8, color=INK, va="top", ha="left")
    ax.text(0.00015, tm, f"{model.upper()} threshold {tm:.3f}", fontsize=8, color=INK, va="bottom")
    if model == "hybrid":
        ax.axvspan(CUT, 1 - eps, color=MUTED, alpha=0.08, lw=0, zorder=0)
        ax.text(CUT, 0.0002, " CNN ≥ 0.92:\n CNN score kept", fontsize=8, color=MUTED, va="bottom")
    ax.set_xscale("logit"); ax.set_yscale("logit")
    ticks = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(eps, 1 - eps); ax.set_ylim(eps, 1 - eps)
    ax.set_xlabel("CNN score (newest scan only)", color=INK)
    ax.set_ylabel(f"{'GRU' if model == 'gru' else 'Hybrid'} score", color=INK)
    r = res[model]
    ax.set_title(f"{title}\nAUC {r['auc']:.3f} · at 95% sensitivity rejects {r['benign_rejected']} "
                 f"of {r['n_benign']} benign", fontsize=10, color=INK, loc="left")
    ax.grid(color="#e6e6e6", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=8, bbox_to_anchor=(0, 0.95))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=list(DATA), default="outercv")
    args = parser.parse_args()
    file, folder, what, cnn_note = DATA[args.data]
    out_dir = ROOT / "results" / folder
    d = pd.read_csv(MODEL_DIR / file).reset_index(drop=True)
    d["cnn"], d["gru"] = sig(d["stage1"]), sig(d["gru"])
    d["hybrid"] = np.where(d["cnn"] >= CUT, d["cnn"], d["gru"])
    y, models = d["label"].to_numpy(), ["cnn", "gru", "hybrid"]
    res = {m: at_sens(y, d[m].to_numpy()) for m in models}
    boot = bootstrap(d, models)

    rows = []
    for m in models:
        r = res[m]
        lo, hi = ci([b[m]["specificity"] for b in boot])
        alo, ahi = ci([b[m]["auc"] for b in boot])
        row = {"model": m, **r, "spec_lo": lo, "spec_hi": hi, "auc_lo": alo, "auc_hi": ahi}
        if m != "cnn":
            diffs = [b[m]["specificity"] - b["cnn"]["specificity"] for b in boot]
            row["spec_minus_cnn"] = r["specificity"] - res["cnn"]["specificity"]
            row["spec_minus_cnn_lo"], row["spec_minus_cnn_hi"] = ci(diffs)
            row["auc_minus_cnn"] = r["auc"] - res["cnn"]["auc"]
            row["auc_minus_cnn_lo"], row["auc_minus_cnn_hi"] = ci([b[m]["auc"] - b["cnn"]["auc"] for b in boot])
            rej_c = d["cnn"][y == 0] < res["cnn"]["threshold"]
            rej_m = d[m][y == 0] < r["threshold"]
            row["rejected_by_both"] = int((rej_c & rej_m).sum())
            row["rejected_only_by_cnn"] = int((rej_c & ~rej_m).sum())
            row["rejected_only_by_model"] = int((~rej_c & rej_m).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "spec95.csv", index=False)

    # movers by RANK, not raw score: the GRU's scores sit higher overall (another calibration), so a
    # raw change says little. Percentile among all windows; a mover shifts by more than 10 points.
    pct = {m: d[m].rank(pct=True) * 100 for m in models}
    move = {}
    for m in ("gru", "hybrid"):
        delta = pct[m] - pct["cnn"]
        for lab, name in ((1, "cancer"), (0, "benign")):
            sel = y == lab
            move[(m, name)] = (int((delta[sel] > 10).sum()), int((delta[sel] < -10).sum()), int(sel.sum()))
    under = d["cnn"] < CUT

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    panel(axes[0], d, "gru", "1. Current implementation: GRU for every window", res)
    panel(axes[1], d, "hybrid", f"2. GRU only where the CNN score is below {CUT}", res)
    fig.suptitle(f"Movers: CNN score vs final score · {what}, 2 screenings one year early",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "movers.png", dpi=150)
    plt.close(fig)

    f3 = lambda v: f"{v:.3f}"                                          # noqa: E731
    lines = [f"# Movers and specificity at 95% sensitivity ({what})", "",
             f"Generated by `python step5_movers.py --data {args.data}`. Data: `models/{file}`, "
             f"{len(d)} windows ({int(y.sum())} cancers, {d.pid.nunique()} participants), 2 screenings one year "
             "early, no window scored by a GRU trained on its participant. The test split is not used. "
             f"Hybrid = GRU score where the CNN score is below {CUT} ({int(under.sum())} windows, "
             f"{int(y[under].sum())} cancers), CNN score otherwise.", "",
             "![movers](movers.png)", "",
             "## Specificity at 95% sensitivity, each model with its own threshold", "",
             "| model | threshold | cancers kept | benign rejected | specificity [95% CI] | vs CNN [95% CI] | AUC [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        vs = (f"{r.spec_minus_cnn:+.3f} [{r.spec_minus_cnn_lo:+.3f}, {r.spec_minus_cnn_hi:+.3f}]"
              if r.model != "cnn" else "–")
        lines.append(f"| {r.model} | {f3(r.threshold)} | {r.cancers_kept} / {r.n_cancer} | "
                     f"{r.benign_rejected} / {r.n_benign} | {f3(r.specificity)} [{f3(r.spec_lo)}, {f3(r.spec_hi)}] | "
                     f"{vs} | {f3(r.auc)} [{f3(r.auc_lo)}, {f3(r.auc_hi)}] |")
    lines += ["", "Benign windows rejected (below the model's own threshold), paired with the CNN:", "",
              "| model | by both | only by the CNN | only by the model |", "|---|---|---|---|"]
    for _, r in table[table.model != "cnn"].iterrows():
        lines.append(f"| {r.model} | {int(r.rejected_by_both)} | {int(r.rejected_only_by_cnn)} | {int(r.rejected_only_by_model)} |")
    lines += ["", "Movers (rank among all windows shifts by more than 10 percentile points vs the CNN):", "",
              "| model | cancers up | cancers down | benign up | benign down |", "|---|---|---|---|---|"]
    for m in ("gru", "hybrid"):
        cu, cd, nc = move[(m, "cancer")]
        bu, bd, nb = move[(m, "benign")]
        lines.append(f"| {m} | {cu} / {nc} | {cd} / {nc} | {bu} / {nb} | {bd} / {nb} |")
    same = int((d["hybrid"] != d["gru"]).sum())
    t_max = max(res["gru"]["threshold"], res["hybrid"]["threshold"])
    if res["hybrid"]["benign_rejected"] == res["gru"]["benign_rejected"] and t_max < CUT:
        lines += ["", f"Why the hybrid equals the GRU at 95% sensitivity: both thresholds lie far below {CUT}. The hybrid "
                  f"differs from the GRU only on the {len(d) - int(under.sum())} windows with a CNN score of at least {CUT} "
              f"({same} scores differ), and those windows are flagged by either model anyway. The cut-off can only "
              "matter at operating points with a threshold near or above it (low sensitivity, high specificity)."]
    lines += ["", "Notes: thresholds are chosen on the same windows they are evaluated on (as for any "
              "fixed-sensitivity operating point), but separately for each model, so the comparison is fair. "
              f"The {CUT} cut-off was set in advance, not tuned. "
              + ("Scores from the 5 folds are pooled into one ranking. " if "fold" in d else "") + cnn_note]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
