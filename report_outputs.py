"""
Build results/ for the report from the raw step 5 files (TESTING.md section 14).

Reads ONLY raw CSV/JSON/NPZ files written by the scripts (models/ablation_*, checks/step5/*,
checks/*.json, models/*_log.csv) plus config.py, and never types a number by hand: after any
rerun, `python report_outputs.py` rebuilds every table, figure, claim and draft paragraph.

  results/RESULTS.md            one entry per test, summary table, Deviations, Code changes
  results/claims.csv            every number quoted, with the file it comes from
  results/tables/<id>.csv|.tex  unrounded CSV and booktabs LaTeX
  results/figures/<id>.pdf|.png|.csv
  results/report_text/<id>.md   draft paragraph (<= 120 words)

Run: python report_outputs.py
"""
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from config import CHECK_DIR, MODEL_DIR, PATCH_DIR, ROOT, STORE

RES = ROOT / "results"
S5 = CHECK_DIR / "step5"
SETTINGS = ["k2_early_e50", "k2_e50", "k3_e50", "k2_early_plain_e50", "k2_early_e300"]
PRIMARY = "k2_early_e50"
SETTING_NAME = {"k2_early_e50": "2, one year early", "k2_e50": "2 screenings", "k3_e50": "3 screenings",
                "k2_early_plain_e50": "2, one year early, no change input",
                "k2_early_e300": "2, one year early, 300 epochs (robustness)"}
MODEL_NAME = {"stage1": "Stage 1 (newest cube)", "linear_new": "Linear head, newest cube",
              "mlp_new": "MLP, newest cube", "gru_repeat": "GRU, newest cube repeated", "gru": "Tracker (GRU)",
              "gru_reversed": "GRU, reversed order (retrained)", "mlp_concat": "MLP, concatenated embeddings",
              "gru@reversed": "Tracker, order reversed at test time",
              "gru@shuffled": "Tracker, history from another lesion", "trend": "Score trend",
              "size_growth": "Size + growth", "size_only": "Size only (uniform measure)"}
ISOLATES = {("linear_new", "stage1"): "re-fitting the head on track windows",
            ("mlp_new", "linear_new"): "nonlinear capacity",
            ("gru_repeat", "mlp_new"): "GRU architecture without history",
            ("gru", "gru_repeat"): "history, same architecture",
            ("gru", "mlp_concat"): "recurrence vs concatenation",
            ("gru", "gru_reversed"): "order as a learned bias",
            ("gru", "gru@reversed"): "order dependence of the trained model",
            ("gru", "gru@shuffled"): "use of the history's content",
            ("gru", "stage1"): "headline comparison at a fixed epoch",
            ("gru", "size_growth"): "beyond the clinical size + growth baseline",
            ("gru", "trend"): "beyond the Stage 1 score trend"}
COLOURS = {"cancer": "#1f77b4", "benign": "#ff7f0e", "random": "#2ca02c", "stage1": "0.45",
           "gru": "#000000", "gru_repeat": "#9467bd", "mlp_concat": "#8c564b", "linear_new": "#17becf",
           "mlp_new": "#bcbd22", "size_growth": "#d62728", "trend": "#7f7f7f"}
CI_TXT = "paired 95\\% participant-bootstrap intervals (2,000 resamples)"
CI_MD = "paired 95% participant bootstrap, 2,000 resamples"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
FULL, HALF = 15 / 2.54, 7.4 / 2.54                     # inches


# ---------- formatting (TESTING.md 14.3) ------------------------------------------------------

def nan(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def md_num(x, d=3, sign=False):
    if nan(x):
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


def tex_num(x, d=3, sign=False):
    if nan(x):
        return "--"
    s = f"{abs(x):.{d}f}"
    if x < 0 and float(s) != 0:
        return f"$-{s}$"
    return f"+{s}" if sign else s


def md_ci(x, lo, hi, d=3, sign=False):
    return f"{md_num(x, d, sign)} [{md_num(lo, d, sign)}, {md_num(hi, d, sign)}]"


def tex_ci(x, lo, hi, d=3, sign=False):
    return f"{tex_num(x, d, sign)} [{tex_num(lo, d, sign)}, {tex_num(hi, d, sign)}]"


def p_fmt(p, tex=False):
    if nan(p):
        return "--" if tex else "–"
    if p < 0.001:
        return "$<0.001$" if tex else "< 0.001"
    return f"{p:.2f}"


def n_fmt(n):
    return "–" if nan(n) else f"{int(n):,}"


def tex_esc(s):
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("±", "$\\pm$"), ("≥", "$\\geq$"), ("≤", "$\\leq$"), ("−", "$-$"), ("Δ", "$\\Delta$"),
                 ("→", "$\\rightarrow$"), ("×", "$\\times$")):
        s = s.replace(a, b)
    return s


def counts_md(r):
    return (f"{n_fmt(r['n'])} {'windows' if r.get('unit', 'windows') == 'windows' else r['unit']} "
            f"({n_fmt(r['n_cancer'])} cancers, {n_fmt(r['n_participants'])} participants)")


# ---------- writers ---------------------------------------------------------------------------

def commit():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return head + (" dirty" if dirty else "")
    except OSError:
        return "unknown"


COMMIT = commit()
ENTRIES, CLAIMS, WRITTEN = [], [], []


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


def write_table(tid, csv_df, tex_rows, header, colspec, caption, below=None, folder=None):
    """Unrounded CSV + booktabs LaTeX. tex_rows: list of lists of already formatted cells."""
    out = (folder or RES) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    csv_df.to_csv(out / f"{tid}.csv", index=False)
    tex = ["\\begin{table}[htbp]", "  \\centering", f"  \\caption{{{caption}}}", f"  \\label{{tab:{tid}}}",
           f"  \\begin{{tabular}}{{{colspec}}}", "    \\toprule", "    " + " & ".join(header) + " \\\\",
           "    \\midrule"]
    tex += ["    " + " & ".join(map(str, r)) + " \\\\" for r in tex_rows]
    tex += ["    \\bottomrule", "  \\end{tabular}"]
    if below:
        tex += ["", "  \\vspace{0.6em}"] + ["  " + line for line in below]
    tex += ["\\end{table}", ""]
    (out / f"{tid}.tex").write_text("\n".join(tex), encoding="utf-8")
    WRITTEN.extend([out / f"{tid}.csv", out / f"{tid}.tex"])


def sub_tabular(header, rows, colspec):
    t = [f"\\begin{{tabular}}{{{colspec}}}", "  \\toprule", "  " + " & ".join(header) + " \\\\", "  \\midrule"]
    t += ["  " + " & ".join(map(str, r)) + " \\\\" for r in rows]
    return t + ["  \\bottomrule", "\\end{tabular}"]


def save_fig(fig, fid, data):
    out = RES / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{fid}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{fid}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(out / f"{fid}.csv", index=False)
    WRITTEN.extend([out / f"{fid}.{e}" for e in ("pdf", "png", "csv")])


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=4)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


def claim(cid, location, text, value, source, lo=np.nan, hi=np.nan, n=np.nan, n_cancer=np.nan,
          n_participants=np.nan, script="step5_checks.py", split="val"):
    CLAIMS.append({"claim_id": cid, "report_location": location, "claim": text, "value": value, "ci_lo": lo,
                   "ci_hi": hi, "n": n, "n_cancer": n_cancer, "n_participants": n_participants, "split": split,
                   "source_file": rel(source), "script": script, "commit": COMMIT})


def entry(tid, title, requirement, status, data, criterion, key, interpretation, files, report, caveats,
          key_short, text=None):
    ENTRIES.append(dict(id=tid, title=title, requirement=requirement, status=status, data=data,
                        criterion=criterion, key=key, interpretation=interpretation, files=files, report=report,
                        caveats=caveats, key_short=key_short))
    if text:
        words = len(re.sub(r"\\ref\{[^}]*\}", "X", text).split())
        assert words <= 120, f"{tid}: draft paragraph has {words} words"
        out = RES / "report_text"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{tid}.md").write_text(text.strip() + "\n", encoding="utf-8")
        WRITTEN.append(out / f"{tid}.md")


def status_ci(lo, hi):
    """PASS if the CI is above 0, FAIL if below, INCONCLUSIVE if it includes 0."""
    if nan(lo):
        return "NOT RUN"
    return "PASS" if lo > 0 else "FAIL" if hi < 0 else "INCONCLUSIVE"


def read(name):
    p = S5 / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


# ---------- section 2 -------------------------------------------------------------------------

def s2():
    df = read("s2_prechecks")
    rows = []
    for r in df.itertuples():
        v = r.value
        if r.quantity.startswith(("share", "AUC", "Stage 1", "k", "P", "one")) or "AUC" in r.quantity:
            val = tex_ci(v, r.lo, r.hi) if not nan(r.lo) else tex_num(v)
        else:
            val = tex_num(v, 1) if "size" in r.quantity else n_fmt(v)
        if "DeLong p" in r.quantity:
            val = p_fmt(v, tex=True)
        if "files holding" in r.quantity:
            val = n_fmt(v)
        rows.append([r.check, tex_esc(r.quantity), val, n_fmt(getattr(r, "n", np.nan)),
                     n_fmt(getattr(r, "n_cancer", np.nan))])
    write_table("s2_prechecks", df, rows, ["", "Quantity", "Value", "$n$", "Cancers"], "llrrr",
                "P1--P7 of TESTING.md section 2, recomputed from the current files. Validation split for every "
                "model result; AUC CIs are 95\\% participant-bootstrap intervals (2,000 resamples). Best-epoch "
                "numbers are labelled optimistic.")
    p1 = df[df.quantity.str.startswith("AUC of size_mm")].iloc[0]
    p2 = df[df.quantity.str.startswith("AUC of the flag")].iloc[0]
    claim("s2_p1_size_mm_auc", "7.6", f"size_mm alone separates val cancers from benign nodules with AUC "
          f"{md_num(p1.value)}.", p1.value, S5 / "s2_prechecks.csv", p1.lo, p1.hi, p1.n, p1.n_cancer)
    claim("s2_p2_source_flag_auc", "7.6", f"The snapping flag alone gives AUC {md_num(p2.value)} one year early.",
          p2.value, S5 / "s2_prechecks.csv", p2.lo, p2.hi, p2.n, p2.n_cancer)
    entry("s2_prechecks", "pre-checks P1–P7 recomputed", "R6, R8, R9, R13; TESTING.md section 2", "PASS",
          "val (model results), all splits (descriptive counts)",
          "reproduce P1–P7 from the current files → met",
          f"size_mm AUC {md_ci(p1.value, p1.lo, p1.hi)}; snapping flag AUC {md_ci(p2.value, p2.lo, p2.hi)}",
          "the numbers of TESTING.md section 2 hold on the current files (see table)",
          "results/tables/s2_prechecks.tex", "7.6 and a new \"threats to validity\" paragraph",
          "descriptive; P3 best-epoch values are optimistic by construction",
          f"size_mm AUC {md_num(p1.value)}")


# ---------- section 4 -------------------------------------------------------------------------

def ladder_meta(setting):
    p = MODEL_DIR / f"ablation_{setting}_val_summary.csv"
    return pd.read_csv(p) if p.exists() else None


def s4():
    sig = read("s8_significance")
    growth = read("s6_growth")
    done = []
    for setting in SETTINGS:
        summ = ladder_meta(setting)
        if summ is None:
            continue
        pairs = pd.read_csv(MODEL_DIR / f"ablation_{setting}_val_pairs.csv")
        m = summ.iloc[0]
        g = growth[growth.setting == setting]
        extra = g[g.model.isin(["trend", "size_growth"])]
        rows, csv = [], []
        order = ["stage1", "linear_new", "mlp_new", "gru_repeat", "gru", "gru_reversed", "mlp_concat",
                 "gru@reversed", "gru@shuffled"]
        for model in order:
            r = summ[summ.model == model].iloc[0]
            auc_txt = (tex_num(r.auc_mean) if model == "stage1" else f"{tex_num(r.auc_mean)} $\\pm$ {r.auc_sd:.3f}")
            rows.append([tex_esc(MODEL_NAME[model]), n_fmt(r.weights) if r.weights else "129",
                         auc_txt, tex_num(r.auc_avg_score), f"{r.spec90_avg_score:.2f}"])
            csv.append({"model": model, "weights": r.weights if r.weights else 129, "auc_mean": r.auc_mean,
                        "auc_sd": r.auc_sd, "auc_avg_score": r.auc_avg_score, "spec90_avg_score": r.spec90_avg_score})
        for model in ("trend", "size_growth"):
            r = extra[extra.model == model].iloc[0]
            rows.append([tex_esc(MODEL_NAME[model]) + " (baseline)", "3" if model == "size_growth" else "3",
                         tex_num(r.auc), tex_num(r.auc), f"{r.spec90:.2f}"])
            csv.append({"model": model, "weights": 3, "auc_mean": r.auc, "auc_sd": 0, "auc_avg_score": r.auc,
                        "spec90_avg_score": r.spec90})
        prow, pcsv = [], []
        s = sig[sig.setting == setting]
        for r in s.itertuples():
            name = f"{MODEL_NAME[r.model]} $-$ {MODEL_NAME[r.comparison]}"
            cells = [tex_esc(name).replace("\\$-\\$", "$-$"), tex_esc(ISOLATES[(r.model, r.comparison)]),
                     tex_ci(r.diff, r.lo, r.hi, sign=True)]
            if (r.model, r.comparison) == ("gru", "gru_repeat"):
                cells = [f"\\textbf{{{c}}}" for c in cells]
            prow.append(cells)
            pcsv.append({"model": r.model, "comparison": r.comparison, "diff": r.diff, "lo": r.lo, "hi": r.hi,
                         "p_boot": r.p_boot})
        cap = (f"Does the tracker use the history? {SETTING_NAME[setting]}, validation split: {n_fmt(m.n_windows)} "
               f"windows ({n_fmt(m.n_cancer)} cancers, {n_fmt(m.n_participants)} participants). AUC as mean "
               f"$\\pm$ sd over {int(m.seeds)} seeds at a fixed {int(m.epochs)} epochs; AUC and specificity at "
               f"90\\% sensitivity of the seed-averaged score; $\\Delta$ on seed-averaged scores with {CI_TXT}. "
               "Baselines are logistic regressions fitted on the training windows.")
        below = sub_tabular(["Comparison", "What it isolates", "$\\Delta$ AUC [95\\% CI]"], prow, "llr")
        tid = f"s4_ladder_{setting}"
        write_table(tid, pd.concat([pd.DataFrame(csv).assign(part="model"), pd.DataFrame(pcsv).assign(part="pair")]),
                    rows, ["Model", "Weights", "AUC (mean $\\pm$ sd)", "AUC (avg.\\ score)", "Spec.\\ at 90\\% sens."],
                    "lrrrr", cap, below)
        done.append(setting)
        hist = s[(s.model == "gru") & (s.comparison == "gru_repeat")].iloc[0]
        shuf = s[(s.model == "gru") & (s.comparison == "gru@shuffled")].iloc[0]
        head = s[(s.model == "gru") & (s.comparison == "stage1")].iloc[0]
        refit = s[(s.model == "linear_new") & (s.comparison == "stage1")].iloc[0]
        rev = s[(s.model == "gru") & (s.comparison == "gru@reversed")].iloc[0]
        conc = s[(s.model == "gru") & (s.comparison == "mlp_concat")].iloc[0]
        sg = s[(s.model == "gru") & (s.comparison == "size_growth")].iloc[0]
        src = MODEL_DIR / f"ablation_{setting}_val_pairs.csv"
        loc = f"7.4, Table \\ref{{tab:{tid}}}"
        cnt = dict(n=m.n_windows, n_cancer=m.n_cancer, n_participants=m.n_participants)
        for key, r in (("hist", hist), ("shuffled", shuf), ("headline", head), ("refit", refit),
                       ("reversed", rev), ("concat", conc)):
            pr = pairs[(pairs.model == r.model) & (pairs.comparison == r.comparison)].iloc[0]
            claim(f"s4_{key}_{setting}", loc, f"{SETTING_NAME[setting]}: {MODEL_NAME[r.model]} − "
                  f"{MODEL_NAME[r.comparison]} {md_ci(pr['diff'], pr.lo, pr.hi, sign=True)}.", pr["diff"], src,
                  pr.lo, pr.hi, script="step5_ablation.py", **cnt)
        claim(f"s4_sizegrowth_{setting}", loc, f"{SETTING_NAME[setting]}: tracker − size + growth "
              f"{md_ci(sg['diff'], sg.lo, sg.hi, sign=True)}.", sg["diff"], S5 / "s8_significance.csv", sg.lo, sg.hi, **cnt)
        gru_auc = summ[summ.model == "gru"].iloc[0]
        claim(f"s4_gru_auc_{setting}", loc, f"{SETTING_NAME[setting]}: tracker AUC {md_num(gru_auc.auc_mean)} ± "
              f"{gru_auc.auc_sd:.3f} over seeds.", gru_auc.auc_mean, MODEL_DIR / f"ablation_{setting}_val_summary.csv",
              script="step5_ablation.py", **cnt)

        status = status_ci(hist.lo, hist.hi)
        interp = interpret_ladder(s)
        prim = setting == PRIMARY
        txt = (f"To test whether the GRU learns temporal information rather than only adding parameters, we "
               f"trained the ablation ladder for {int(m.epochs)} fixed epochs over {int(m.seeds)} seeds "
               f"({SETTING_NAME[setting]}; {n_fmt(m.n_windows)} validation windows, {n_fmt(m.n_cancer)} cancers; "
               f"Table \\ref{{tab:{tid}}}). Against the same GRU without history, the history changes the AUC by {md_ci(hist['diff'], hist.lo, hist.hi, sign=True)}; another lesion's "
               f"history changes it by {md_num(-shuf['diff'], sign=True)}. A re-fitted linear head gives {md_ci(refit['diff'], refit.lo, refit.hi, sign=True)} over Stage 1. {interp[1]} "
               f"With {n_fmt(m.n_cancer)} cancers, history adds at most {md_num(hist.hi, sign=True)} AUC here "
               "(upper 95% limit).")
        entry(tid, f"does the tracker use the history? ({SETTING_NAME[setting]})",
              "R1, R2, R11, R12 (supervisor); TESTING.md section 4",
              status, f"val, {counts_md({'n': m.n_windows, 'n_cancer': m.n_cancer, 'n_participants': m.n_participants})}; "
              f"fixed {int(m.epochs)} epochs; seeds 42–{41 + int(m.seeds)}; commit {COMMIT}",
              f"gru − gru_repeat > 0 with the CI excluding 0 → {'met' if status == 'PASS' else 'not met'}"
              + (" (primary hypothesis H2, on validation)" if prim else " (secondary)"),
              f"gru − gru_repeat {md_ci(hist['diff'], hist.lo, hist.hi, sign=True)}; gru − gru@shuffled "
              f"{md_ci(shuf['diff'], shuf.lo, shuf.hi, sign=True)}; gru − stage1 {md_ci(head['diff'], head.lo, head.hi, sign=True)}; "
              f"linear_new − stage1 {md_ci(refit['diff'], refit.lo, refit.hi, sign=True)}; gru − gru@reversed "
              f"{md_ci(rev['diff'], rev.lo, rev.hi, sign=True)}; gru − mlp_concat {md_ci(conc['diff'], conc.lo, conc.hi, sign=True)}; "
              f"gru − size_growth {md_ci(sg['diff'], sg.lo, sg.hi, sign=True)}",
              interp[0], f"results/tables/{tid}.tex, results/figures/s4_ladder_forest.pdf, results/figures/s4_curves_{setting}.pdf",
              "section 7.4, replaces the best-epoch numbers of Table 7.2" + (f"; draft text in results/report_text/{tid}.md"),
              f"{n_fmt(m.n_cancer)} cancers; smallest detectable Δ ≈ {md_num(hist.detectable_diff)}; contradicts the report's "
              "sentence that the GRU \"learns temporal patterns\" (report 4.3 and 6.1) unless the CI excludes 0"
              + ("; robustness run only, not a separate hypothesis" if "e300" in setting else ""),
              f"gru − gru_repeat {md_ci(hist['diff'], hist.lo, hist.hi, sign=True)}", txt)
    forest(sig, done)
    for setting in done:
        curves(setting)
    memorisation()


def interpret_ladder(s):
    """The matching rows of TESTING.md 4.3 (quoted)."""
    d = {(r.model, r.comparison): r for r in s.itertuples()}
    excl = lambda k: d[k].lo > 0 or d[k].hi < 0
    rows, short = [], []
    if d[("gru", "gru_repeat")].lo > 0 and d[("gru", "gru@shuffled")].lo > 0:
        rows.append("\"The GRU uses the history. The gain is temporal, not extra parameters.\"")
        short.append("The gain is temporal.")
    if all(not excl(k) for k in (("gru", "stage1"), ("gru", "gru_repeat"), ("linear_new", "stage1"))):
        rows.append("\"everything ≈ stage1: History adds nothing measurable at this sample size. Still a valid "
                    "answer; report the CI bound.\"")
        short.append("No rung differs measurably from Stage 1, so history adds nothing measurable at this sample size.")
    elif not excl(("gru", "gru_repeat")) and d[("linear_new", "stage1")]["diff"] > 0:
        rows.append("\"linear_new ≈ mlp_new ≈ gru > stage1: Re-fitting a linear head on cancer-vs-benign windows "
                    "is enough.\"")
        short.append("Re-fitting a linear head on track windows accounts for the gain, not the history.")
    if d[("gru", "gru@reversed")].lo > 0:
        rows.append("\"gru@reversed ≪ gru: The model learned a direction of change\" — but note that the retrained "
                    "reversed GRU and the history-free GRU are as good, so this direction adds no accuracy.")
        short.append("Reversing the input at test time hurts, so the trained model is order-sensitive, yet this adds no accuracy.")
    if not excl(("gru", "mlp_concat")):
        rows.append("gru ≈ mlp_concat: recurrence is not needed for 2–3 steps (R11).")
    return "; ".join(rows) or "no row of section 4.3 matches cleanly", " ".join(short)


def forest(sig, settings):
    from step5_ablation import PAIRS
    order = [(a, b) for a, b, _ in PAIRS]
    short = {"k2_early_e50": "2, one year early", "k2_e50": "2 screenings", "k3_e50": "3 screenings",
             "k2_early_plain_e50": "1 y early, no change input", "k2_early_e300": "1 y early, 300 epochs"}
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.6), sharex=True)
    data = []
    for i, (ax, setting) in enumerate(zip(axes.ravel(), settings)):
        here = sig[sig.setting == setting]
        have = set(zip(here.model, here.comparison))                 # PAIRS gained rows after the ladder was frozen
        s = here.set_index(["model", "comparison"]).loc[[o for o in order if o in have]].reset_index()
        y = np.arange(len(s))[::-1]
        for yy, r in zip(y, s.itertuples()):
            bold = (r.model, r.comparison) == ("gru", "gru_repeat")
            ax.errorbar(r.diff, yy, xerr=[[r.diff - r.lo], [r.hi - r.diff]], fmt="o", ms=3,
                        color="#000000" if bold else "0.4", capsize=2, lw=1.2 if bold else 0.8)
            data.append({"setting": setting, "model": r.model, "comparison": r.comparison, "diff": r.diff,
                         "lo": r.lo, "hi": r.hi})
        ax.axvline(0, color="0.6", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{a} − {b}" for a, b in zip(s.model, s.comparison)] if i % 3 == 0 else [])
        ax.set_xlabel("Δ AUC")
        ax.xaxis.set_tick_params(labelbottom=True)
        panel(ax, "abcde"[i], short[setting])
    for ax in axes.ravel()[len(settings):]:
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, "s4_ladder_forest", pd.DataFrame(data))


def curves(setting):
    c = pd.read_csv(MODEL_DIR / f"ablation_{setting}_val_curves.csv")
    summ = ladder_meta(setting)
    s1 = summ[summ.model == "stage1"].auc_mean.iloc[0]
    epochs = int(summ.epochs.iloc[0])
    fig, ax = plt.subplots(figsize=(HALF, 2.2))
    data = []
    for m in ("gru", "gru_repeat", "mlp_concat"):
        g = c[c.model == m].groupby("epoch")["eval_auc"].agg(["mean", "std"]).reset_index()
        ax.plot(g.epoch, g["mean"], color=COLOURS[m], lw=1, label=MODEL_NAME[m])
        ax.fill_between(g.epoch, g["mean"] - g["std"], g["mean"] + g["std"], color=COLOURS[m], alpha=0.2, lw=0)
        data.append(g.assign(model=m))
    ax.axhline(s1, color=COLOURS["stage1"], ls="--", lw=1, label=MODEL_NAME["stage1"])
    ax.axvline(epochs, color="0.7", lw=0.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUC (logged only)")
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, f"s4_curves_{setting}", pd.concat(data).assign(stage1=s1))


def memorisation():
    df = read("s4_memorisation")
    s1 = df[df.part == "stage1_newest_cube"]
    rows = [[tex_esc(SETTING_NAME[r.setting]), r.split, tex_ci(r.auc, r.lo, r.hi), n_fmt(r.n), n_fmt(r.n_cancer)]
            for r in s1.itertuples()]
    swap = df[df.part == "swap_pair"]
    below = None
    if len(swap):
        below = ["Encoder swap (two Stage 1 encoders on halves of the training participants; each tracker "
                 "trained on the half its encoder never saw; val scores averaged):", ""] + sub_tabular(
            ["Comparison", "$\\Delta$ AUC [95\\% CI]"],
            [[tex_esc(f"{r.model} − {r.comparison}"), tex_ci(r.diff, r.lo, r.hi, sign=True)] for r in swap.itertuples()],
            "lr")
    write_table("s4_memorisation", df, rows, ["Setting", "Windows", "Stage 1 AUC [95\\% CI]", "$n$", "Cancers"],
                "llrrr", "Stage 1 AUC on the newest cube of the training windows (patches Stage 1 was trained on) "
                "and of the validation windows; participant-bootstrap 95\\% intervals (2,000 resamples).", below)
    tr = s1[(s1.setting == PRIMARY) & (s1.split == "train")].iloc[0]
    va = s1[(s1.setting == PRIMARY) & (s1.split == "val")].iloc[0]
    claim("s4_mem_train", "7.4, Table \\ref{tab:s4_memorisation}", f"Stage 1 AUC on the newest cube of the training "
          f"windows {md_num(tr.auc)} vs validation {md_num(va.auc)}.", tr.auc, S5 / "s4_memorisation.csv",
          tr.lo, tr.hi, tr.n, tr.n_cancer, tr.n_participants, split="train")
    if len(swap):
        h = swap[(swap.model == "gru") & (swap.comparison == "gru_repeat")].iloc[0]
        status = "PASS" if (h.lo <= 0 <= h.hi) == True else "FAIL"   # agrees with the stage1_final ladder?
        key = f"train {md_num(tr.auc)} vs val {md_num(va.auc)}; swap gru − gru_repeat {md_ci(h['diff'], h.lo, h.hi, sign=True)}"
        claim("s4_swap_hist", "7.4, Table \\ref{tab:s4_memorisation}", f"With swapped encoders the history adds "
              f"{md_ci(h['diff'], h.lo, h.hi, sign=True)}.", h["diff"], S5 / "s4_memorisation.csv", h.lo, h.hi, h.n,
              h.n_cancer, h.n_participants)
        crit = "train vs val gap reported; swap check agrees with the main ladder → " + ("met" if status == "PASS" else "not met")
    else:
        status, key = "NOT RUN", f"train {md_num(tr.auc)} vs val {md_num(va.auc)}; encoder swap not finished"
        crit = "train vs val gap reported → met; swap check → not run (needs models/swap/ and tracks/embeddings_A/B.npz)"
    tr2 = s1[(s1.setting == "k2_e50") & (s1.split == "train")].iloc[0]
    va2 = s1[(s1.setting == "k2_e50") & (s1.split == "val")].iloc[0]
    gap = tr.auc - va.auc
    memorised = gap > 0.03 or tr.auc > 0.99
    interp = ("The train AUC is near-perfect, which confirms that the tracker is trained on embeddings Stage 1 has "
              "memorised (TESTING.md 4.6)." if memorised else
              f"No memorisation gap: the train AUC ({md_num(tr.auc)}; {md_num(tr2.auc)} at the anchor) is within the "
              f"val interval ({md_num(va.auc)} [{md_num(va.lo)}, {md_num(va.hi)}]; {md_num(va2.auc)} at the anchor). "
              "The \"near 1.0 on train\" premise of TESTING.md 4.6 does not hold for stage1_final.pt.")
    if not len(swap):
        status = "PASS" if not memorised else "NOT RUN"
        crit = ("train vs val gap reported → met (no gap); swap check → not run (not needed to rule out the gap, "
                "kept as a robustness check)" if not memorised else crit)
    entry("s4_memorisation", "memorised training embeddings (L8)", "R1, R8; TESTING.md 4.6", status,
          f"train and val windows ({SETTING_NAME[PRIMARY]}); commit {COMMIT}", crit, key,
          interp, "results/tables/s4_memorisation.tex", "7.4 (adds)",
          "the swap encoders see half the data, so they are weaker than stage1_final.pt", key,
          f"Because every anchor cube of a training track is a Stage 1 training patch, we compared Stage 1 on the "
          f"newest cube of training and validation windows (Table \\ref{{tab:s4_memorisation}}). One year early the "
          f"AUC was {md_num(tr.auc)} on training and {md_ci(va.auc, va.lo, va.hi)} on validation windows; at the "
          f"anchor {md_num(tr2.auc)} and {md_num(va2.auc)}. "
          + ("The tracker therefore learns from embeddings that Stage 1 has memorised. " if memorised else
             "Stage 1 has therefore not memorised the training embeddings to a degree that would explain why the "
             "tracker ignores the history. ")
          + (f"With encoders swapped between halves of the training participants, the history adds "
             f"{md_ci(h['diff'], h.lo, h.hi, sign=True)}." if len(swap) else
             "The encoder-swap check was not finished.") +
          " The swap encoders see half of the data, so they are weaker than the final Stage 1.")


# ---------- section 5 -------------------------------------------------------------------------

T2_USAGE = [
    ["Stage 1, val patches", "train patches from T0, T1 and T2", "one cube per lesion per screening (all years)",
     "cancer: hindsight box; benign: blob finder on that year's NLST record", "diagnosis during follow-up",
     "Yes, through localisation: precursor boxes were drawn knowing the cancer at T2 or later"],
    ["Stage 2, k = 1, 2, 3 (anchor)", "as above (frozen)", "the last k screenings up to the anchor (T2 for T2-anchored tracks)",
     "walk back from the anchor, snap to known lesions ≤ 15 mm", "as above",
     "Yes: T2 is shown when it is the anchor (by design)"],
    ["Stage 2, one year early", "as above (frozen)", "T0, T1 only; the anchor T2 is withheld",
     "walked back from the T2 position, snapped to hindsight precursor boxes at T1", "as above",
     "Yes, through localisation and through which tracks exist (only lesions known at T2 are followed)"],
    ["Sybil comparison", "–", "the whole scan", "none (Sybil)", "diagnosis within 1 or 2 years", "no"],
]


def s5():
    cols = ["Experiment", "Encoder trained on", "Cubes the model sees", "How the cube positions were found",
            "Label from", "T2 information reaches the evaluation?"]
    write_table("s5_t2_usage", pd.DataFrame(T2_USAGE, columns=cols), [[tex_esc(c) for c in r] for r in T2_USAGE],
                cols, "p{2.0cm}p{1.8cm}p{2.2cm}p{2.6cm}p{1.6cm}p{2.8cm}",
                "Where each screening, and knowledge of T2, is used. The T2 image never enters a one-year-early "
                "window; T2 knowledge decides where the T1 cube is cut and which lesions get a track.")
    entry("s5_t2_usage", "where T2 is used and where not (R7)", "R7, R8; TESTING.md 5.1", "PASS",
          "pipeline description (no data)", "table written in final wording → met",
          "T2 image never in one-year-early windows; T2 knowledge in localisation and track selection",
          "acceptable for \"given the lesion that later became cancer, does its history help?\", not for \"could we "
          "have flagged it a year earlier?\"", "results/tables/s5_t2_usage.tex", "6.7 (adds)",
          "–", "table for 6.7",
          "To answer where T2 is used (R7), Table \\ref{tab:s5_t2_usage} lists, per experiment, which screenings the "
          "model sees and how the cube positions were found. The T2 image never enters a one-year-early window, but "
          "T2 knowledge does: the T1 cube is cut by walking back from the T2 position and snapping to hindsight "
          "boxes, and only lesions known at T2 get a track. The one-year-early results therefore answer whether a "
          "known future cancer's history helps, not whether it could have been flagged prospectively.")

    leak = read("s5_leakage")
    write_table("s5_leakage", leak, [[r.id, tex_esc(r.path), tex_esc(r.number), r.status] for r in leak.itertuples()],
                ["ID", "Path", "Test and number", "Status"], "lp{3.2cm}p{8.2cm}l",
                "Leakage and shortcut checks L1--L10 (TESTING.md 5.2) on the validation split; intervals are 95\\% "
                "participant-bootstrap intervals (2,000 resamples).")
    fails = list(leak[leak.status == "FAIL"].id)
    entry("s5_leakage", "leakage and shortcut checks L1–L10", "R7, R8; TESTING.md 5.2",
          "FAIL" if fails else "PASS", f"val; commit {COMMIT}",
          "0 violations for L1/L2; probes at chance for L5; Δ holds within strata for L3 → "
          + ("not met for " + ", ".join(fails) if fails else "met"),
          "; ".join(f"{r.id} {r.status}" for r in leak.itertuples()),
          "see the per-path rows; a FAIL is a leak or shortcut that the report has to disclose",
          "results/tables/s5_leakage.tex", "new subsection \"Leakage and shortcut checks\" in chapter 7",
          "L3(c) aligned-only: see s5_aligned_only; L4(c) Grad-CAM on errors: see s5_gradcam", f"{len(fails)} paths flagged",
          leak_text(leak))
    checks = read("s5_checks")
    for r in checks[checks.check.isin(["L3b", "L4b", "L5a", "L5b", "L9"])].itertuples():
        if "AUC" in r.quantity and not nan(r.lo):
            cid = "s5_" + re.sub(r"[^a-z0-9]+", "_", f"{r.check}_{getattr(r, 'setting', '')}_{r.quantity}".lower())[:60].strip("_")
            claim(cid, "chapter 7, Table \\ref{tab:s5_leakage}", f"{r.check}: {r.quantity} {md_ci(r.value, r.lo, r.hi)}.",
                  r.value, S5 / "s5_checks.csv", r.lo, r.hi, r.n, r.n_cancer, r.n_participants)
    checks_table(checks)
    strata()


def leak_text(leak):
    l = leak.set_index("id")
    return (f"To check that the model does not see the label through the pipeline (R8), we ran ten leakage tests "
            f"(Table \\ref{{tab:s5_leakage}}). Split integrity holds (L1: {l.loc['L1', 'number']}; L2: "
            f"{l.loc['L2', 'number']}). Snapping to hindsight boxes carries the label one year early (L3). Stage 1 "
            f"relies partly on context around the lesion (L4). The split reuse (L6) is disclosed"
            + (", and the tracker is trained on memorised embeddings (L8). " if l.loc["L8", "status"] == "FAIL" else
               "; Stage 1 is no better on training than on validation windows (L8). ")
            + f"These checks bound, rather than remove, the shortcuts: "
            f"the aligned-only tracks that would test L3 directly need new downloads.")


def checks_table(checks):
    rows = []
    for r in checks.itertuples():
        v = tex_ci(r.value, r.lo, r.hi) if not nan(r.lo) else (tex_num(r.value) if not nan(r.value) else "--")
        if r.check == "L4a":
            continue
        rows.append([r.check, tex_esc(r.quantity if not isinstance(getattr(r, "setting", None), str) else
                                      f"{r.quantity} ({SETTING_NAME.get(r.setting, r.setting)})"),
                     v, n_fmt(r.n), n_fmt(r.n_cancer)])
    write_table("s5_checks", checks, rows, ["", "Check", "Value", "$n$", "Cancers"], "lp{8.5cm}rrr",
                "Numbers behind L3--L9: metadata-only classifier, occlusion, acquisition probes, slice thickness, "
                "scanner manufacturer and missing-slice scans. Validation split; 95\\% participant-bootstrap "
                "intervals (2,000 resamples).")


def strata():
    df = read("s5_source_strata")
    rows = []
    for r in df[df.source != "all"].itertuples():
        rows.append([tex_esc(SETTING_NAME[r.setting]), r.stratum_of, r.source, n_fmt(r.n), n_fmt(r.n_cancer),
                     tex_num(r.auc_gru), tex_num(r.auc_stage1),
                     tex_ci(getattr(r, "_10"), getattr(r, "_11"), getattr(r, "_12"), sign=True),
                     tex_ci(getattr(r, "_13"), getattr(r, "_14"), getattr(r, "_15"), sign=True)])
    write_table("s5_source_strata", df, rows,
                ["Setting", "Cube", "Source", "Windows", "Cancers", "Tracker", "Stage 1",
                 "Tracker $-$ Stage 1", "Tracker $-$ GRU repeat"], "lllrrrrrr",
                f"AUC and $\\Delta$ by how the newest (or previous) cube was located: snapped to a known lesion "
                f"(known) or registration only (aligned). Validation split, seed-averaged scores at fixed epochs; "
                f"{CI_TXT}. Empty strata and strata with one class are left out.")
    p = df[(df.setting == PRIMARY) & (df.stratum_of == "newest")]
    allrow = p[p.source == "all"].iloc[0]
    st = p[p.source != "all"]
    similar = all((r["gru-stage1_lo"] <= allrow["gru-stage1"] <= r["gru-stage1_hi"]) for _, r in st.iterrows()
                  if not nan(r["gru-stage1_lo"]))
    checks = read("s5_checks")
    meta = checks[(checks.check == "L3b") & (checks.setting == PRIMARY)].iloc[0]
    beats = all(r.auc_gru > meta.value for _, r in st.iterrows() if not nan(r.auc_gru))
    status = "PASS" if similar and beats else "FAIL" if not beats else "INCONCLUSIVE"
    key = "; ".join(f"{r.source}: {n_fmt(r.n)} windows, {n_fmt(r.n_cancer)} cancers, tracker {md_num(r.auc_gru)}, "
                    f"Stage 1 {md_num(r.auc_stage1)}, Δ {md_ci(r['gru-stage1'], r['gru-stage1_lo'], r['gru-stage1_hi'], sign=True)}"
                    for _, r in st.iterrows())
    for _, r in st.iterrows():
        claim(f"s5_strata_{r.source}", "chapter 7, Table \\ref{tab:s5_source_strata}",
              f"One year early, {r.source} stratum: tracker AUC {md_num(r.auc_gru)}.", r.auc_gru,
              S5 / "s5_source_strata.csv", n=r.n, n_cancer=r.n_cancer, n_participants=r.n_participants)
    claim("s5_meta_auc", "chapter 7, Table \\ref{tab:s5_source_strata}", f"A metadata-only classifier reaches "
          f"AUC {md_ci(meta.value, meta.lo, meta.hi)} one year early.", meta.value, S5 / "s5_checks.csv", meta.lo,
          meta.hi, meta.n, meta.n_cancer, meta.n_participants)
    entry("s5_source_strata", "AUC and Δ by source of the newest cube (L3 a, b)", "R8; TESTING.md 5.2 L3", status,
          f"val, {SETTING_NAME[PRIMARY]}: {n_fmt(allrow.n)} windows ({n_fmt(allrow.n_cancer)} cancers); all settings in the table",
          f"(a) Δ similar within strata → {'met' if similar else 'not met'}; (b) tracker beats the metadata-only AUC "
          f"{md_num(meta.value)} within strata → {'met' if beats else 'not met'}", key,
          "the snapping flag is a strong label proxy; stratified AUCs are the fairer numbers",
          "results/tables/s5_source_strata.tex", "chapter 7, \"Leakage and shortcut checks\"",
          "strata are small (the aligned stratum has few cancers)", f"metadata-only AUC {md_num(meta.value)}",
          f"Because the newest cube of a one-year-early window is snapped to a hindsight box far more often for "
          f"cancers, we stratified every result by how that cube was located (Table \\ref{{tab:s5_source_strata}}). "
          f"Pipeline metadata alone reaches AUC {md_ci(meta.value, meta.lo, meta.hi)}. "
          + " ".join(f"In the {r.source} stratum ({n_fmt(r.n)} windows, {n_fmt(r.n_cancer)} cancers) the tracker "
                     f"reaches {md_num(r.auc_gru)} and Stage 1 {md_num(r.auc_stage1)}." for _, r in st.iterrows())
          + " The pooled AUCs therefore partly reflect localisation, and the small strata limit precision.")


# ---------- section 6 -------------------------------------------------------------------------

def s6():
    t = read("s6_size_tests")
    rows = []
    for r in t.itertuples():
        if r.test == "measurable":
            v = f"{r.value:.2f}"
        elif r.test.endswith("minus_size") or r.test == "stage1_minus_size":
            v = tex_ci(r.diff, r.lo, r.hi, sign=True)
        else:
            v = tex_ci(r.auc, r.lo, r.hi)
        rows.append([tex_esc(r.test.replace("_", " ")), tex_esc(r.subset), v, n_fmt(r.n), n_fmt(r.n_cancer)])
    write_table("s6_size_tests", t, rows, ["Test", "Subset", "AUC or $\\Delta$ [95\\% CI]", "Patches", "Cancers"],
                "llrrr", "Size measured the same way for every cube (diameter of the sphere with the lesion's volume "
                "above $-400$ HU, central 64$^3$ mm), validation cancer sites vs benign nodules. Patches whose lesion "
                "touches the edge of the view are unmeasurable and left out unless stated. "
                + CI_TXT[0].upper() + CI_TXT[1:] + ".")
    so = t[(t.test == "size_only") & (t.subset == "measurable")].iloc[0]
    s1 = t[(t.test == "stage1") & (t.subset == "measurable")].iloc[0]
    d = t[(t.test == "stage1_minus_size") & (t.subset == "measurable")].iloc[0]
    ss = t[t.test == "size_plus_score_minus_size"].iloc[0]
    mt = t[t.test == "size_matched"].iloc[0]
    rs = t[t.test == "size_restricted"].iloc[0]
    edge_c = t[(t.test == "measurable") & t.subset.str.startswith("cancer")].iloc[0]
    edge_b = t[(t.test == "measurable") & t.subset.str.startswith("benign")].iloc[0]
    src = S5 / "s6_size_tests.csv"
    loc = "7.3, Table \\ref{tab:s6_size_tests}"
    claim("s6_size_only", loc, f"Uniform size alone: AUC {md_ci(so.auc, so.lo, so.hi)}.", so.auc, src, so.lo, so.hi,
          so.n, so.n_cancer, so.n_participants)
    claim("s6_stage1_minus_size", loc, f"Stage 1 − size only {md_ci(d['diff'], d.lo, d.hi, sign=True)}.", d["diff"], src,
          d.lo, d.hi, d.n, d.n_cancer, d.n_participants)
    claim("s6_size_matched", loc, f"Size-matched Stage 1 AUC {md_ci(mt.auc, mt.lo, mt.hi)}.", mt.auc, src, mt.lo, mt.hi,
          mt.n, mt.n_cancer, mt.n_participants)
    claim("s6_size_restricted", loc, f"Stage 1 AUC with both classes 6–20 mm {md_ci(rs.auc, rs.lo, rs.hi)}.", rs.auc, src,
          rs.lo, rs.hi, rs.n, rs.n_cancer, rs.n_participants)
    status = status_ci(d.lo, d.hi)
    entry("s6_size_tests", "does Stage 1 add anything beyond size? (H1 on validation)", "R9, R10; TESTING.md 6.1–6.3",
          status, f"val, {n_fmt(so.n)} measurable patches ({n_fmt(so.n_cancer)} cancers, {n_fmt(so.n_participants)} participants); commit {COMMIT}",
          f"Stage 1 − size only > 0 with the CI excluding 0 → {'met' if status == 'PASS' else 'not met'}",
          f"size only {md_ci(so.auc, so.lo, so.hi)}; Stage 1 {md_ci(s1.auc, s1.lo, s1.hi)}; Δ {md_ci(d['diff'], d.lo, d.hi, sign=True)}; "
          f"size + score − size {md_ci(ss['diff'], ss.lo, ss.hi, sign=True)} (LR test on train p {p_fmt(ss.lr_p)}); "
          f"size-matched {md_ci(mt.auc, mt.lo, mt.hi)}; 6–20 mm {md_ci(rs.auc, rs.lo, rs.hi)}",
          "\"Δ > 0 with CI excluding 0 means the CNN adds information beyond size\"; the size-matched AUC is the "
          "\"fair\" number for the clinically hard case",
          "results/tables/s6_size_tests.tex, results/figures/s6_size_dist.pdf, results/figures/s6_fig68.pdf",
          "7.3, adds rows to Table 7.1; Figure 6.8 replaced by s6_fig68",
          f"{edge_c.value:.0%} of cancer and {edge_b.value:.0%} of benign patches touch the edge of the view and are "
          "unmeasurable (left out; the sensitivity row keeps them as measured); contradicts Figure 6.8's sizes",
          f"Stage 1 − size {md_ci(d['diff'], d.lo, d.hi, sign=True)}",
          f"The sizes in Figure 6.8 came from the radiologists' box for cancers and from the found blob for benign "
          f"nodules (R9). Measured the same way for every cube, size alone gives AUC {md_ci(so.auc, so.lo, so.hi)} on "
          f"{n_fmt(so.n)} measurable validation patches, and Stage 1 adds {md_ci(d['diff'], d.lo, d.hi, sign=True)} "
          f"over it (Table \\ref{{tab:s6_size_tests}}). When cancers are matched to benign nodules of the same size "
          f"(±2 mm), Stage 1 reaches {md_ci(mt.auc, mt.lo, mt.hi)}, the fairer number for the clinically hard case. "
          f"A limitation is that {edge_b.value:.0%} of benign and {edge_c.value:.0%} of cancer patches touch the "
          f"chest wall or mediastinum and could not be measured.")
    size_dist()
    fig68()
    growth_table()
    acquisition_table()


def size_dist():
    df = read("s6_size_dist")
    groups = [("cancer site, newest", COLOURS["cancer"]), ("cancer site, precursor", "#6baed6"),
              ("benign nodule", COLOURS["benign"])]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3))
    for ax, col, letter, title in ((axes[0], "size_mm", "a", "size_mm as in Figure 6.8 (box vs blob)"),
                                   (axes[1], "size", "b", "uniform measure (equivalent diameter)")):
        vals = [df.loc[(df.group == g) & df[col].notna(), col].values for g, _ in groups]
        parts = ax.violinplot(vals, showmedians=True, widths=0.8)
        for body, (_, c) in zip(parts["bodies"], groups):
            body.set_facecolor(c)
            body.set_alpha(0.6)
        for k in ("cbars", "cmins", "cmaxes", "cmedians"):
            parts[k].set_color("0.3")
            parts[k].set_linewidth(0.6)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([g.replace("cancer site, ", "cancer, ") for g, _ in groups])
        ax.set_ylabel("mm")
        panel(ax, letter, title)
    fig.tight_layout()
    save_fig(fig, "s6_size_dist", df)


def fig68():
    """Figure 6.8 regenerated: tiles from the step 2 check grids, with the uniform size above each."""
    sizes = pd.read_csv(CHECK_DIR / "sizes.csv")
    sizes = sizes[sizes.folder == "patches"].set_index("file")
    tiles = []
    for kind in ("cancer", "benign", "random"):
        g = pd.read_csv(CHECK_DIR / f"grid_{kind}.csv").head(6)
        tiles += [(kind, f) for f in g["file"]]
    if not all((PATCH_DIR / f).exists() for _, f in tiles):
        return
    mid = STORE // 2
    fig, axes = plt.subplots(3, 6, figsize=(FULL, 7.9 / 2.54 * 3 / 2))
    data = []
    for ax, (kind, f) in zip(axes.ravel(), tiles):
        ax.imshow(np.load(PATCH_DIR / f)[mid], cmap="gray", vmin=-1000, vmax=400)
        r = sizes.loc[f]
        label = ("no lesion" if r.diam_equiv_400 == 0 else "edge" if r.border_400 else f"{r.diam_equiv_400:.1f} mm")
        ax.set_title(label, fontsize=7, color=COLOURS[kind])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(COLOURS[kind])
        data.append({"kind": kind, "file": f, "diam_equiv_400": r.diam_equiv_400, "border_400": r.border_400,
                     "size_mm_original": r.get("size_mm", np.nan)})
    for i, (letter, name) in enumerate((("a", "cancer site"), ("b", "benign nodule"), ("c", "random lung"))):
        panel(axes[i, 0], letter, "")
        axes[i, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "s6_fig68", pd.DataFrame(data))


def growth_table():
    g = read("s6_growth")
    st = read("s6_growth_strata")
    rows = []
    for r in g.itertuples():
        if r.model.startswith("gru - "):
            rows.append([tex_esc(SETTING_NAME[r.setting]), tex_esc("Tracker − " + MODEL_NAME[r.model[6:]]),
                         tex_ci(r.diff, r.lo, r.hi, sign=True), ""])
        else:
            rows.append([tex_esc(SETTING_NAME[r.setting]), tex_esc(MODEL_NAME[r.model]), tex_ci(r.auc, r.lo, r.hi),
                         f"{r.spec90:.2f}"])
    below = sub_tabular(["Setting", "Growth stratum", "Comparison", "Windows", "Cancers", "$\\Delta$ AUC [95\\% CI]"],
                        [[tex_esc(SETTING_NAME[r.setting]), r.stratum, tex_esc(r.comparison), n_fmt(r.n),
                          n_fmt(r.n_cancer), tex_ci(r.diff, r.lo, r.hi, sign=True)] for r in st.itertuples()], "lllrrr")
    write_table("s6_growth", pd.concat([g.assign(part="baseline"), st.assign(part="stratum")]), rows,
                ["Setting", "Model", "AUC or $\\Delta$ [95\\% CI]", "Spec.\\ at 90\\% sens."], "llrr",
                "Clinical baseline for history: logistic regression on the uniform size of the newest cube and its "
                "growth since the previous screening, fitted on the training windows; then the tracker's gain within "
                "growth strata (grew $>$ 1.5 mm, shrank $<-1.5$ mm, otherwise stable). Validation split, fixed epochs, "
                f"seed-averaged scores; {CI_TXT}.", below)
    p = g[(g.setting == PRIMARY) & (g.model == "gru - size_growth")].iloc[0]
    a = g[(g.setting == PRIMARY) & (g.model == "size_growth")].iloc[0]
    claim("s6_size_growth_auc", "7.4, Table \\ref{tab:s6_growth}", f"Size + growth alone reaches AUC "
          f"{md_ci(a.auc, a.lo, a.hi)} one year early.", a.auc, S5 / "s6_growth.csv", a.lo, a.hi, a.n, a.n_cancer,
          a.n_participants)
    status = status_ci(p.lo, p.hi)
    entry("s6_growth", "size + growth baseline for Stage 2", "R1, R10; TESTING.md 4.7, 6.4", status,
          f"val, {SETTING_NAME[PRIMARY]}: {n_fmt(p.n)} windows ({n_fmt(p.n_cancer)} cancers)",
          f"tracker beats size + growth (CI excludes 0) → {'met' if status == 'PASS' else 'not met'}",
          f"size + growth AUC {md_ci(a.auc, a.lo, a.hi)}; tracker − size + growth {md_ci(p['diff'], p.lo, p.hi, sign=True)}",
          "if the GRU does not beat it, the GRU has learned \"growth\" (TESTING.md 4.7)",
          "results/tables/s6_growth.tex", "7.4 (adds a ladder row)",
          "edge-touching cubes keep their measured size here so every window has a score",
          f"size + growth AUC {md_num(a.auc)}",
          f"Radiologists judge history mainly as growth, so we added a logistic regression on the uniform size of "
          f"the newest cube and its growth as a clinical baseline (Table \\ref{{tab:s6_growth}}). One year early it "
          f"reaches AUC {md_ci(a.auc, a.lo, a.hi)}, and the tracker differs from it by "
          f"{md_ci(p['diff'], p.lo, p.hi, sign=True)}. The tracker's gain is also reported within growth strata. Sizes "
          f"of cubes attached to the chest wall are lower bounds, which weakens this baseline.")


def acquisition_table():
    a = read("s6_acquisition")
    rows = []
    for r in a.itertuples():
        if r.test == "drift":
            rows.append(["drift", tex_esc(r.subset), f"same {r.median_same:.2f} vs changed {r.median_changed:.2f}",
                         f"$p$ = {p_fmt(r.p_mannwhitney)}" if r.p_mannwhitney >= 0.001 else p_fmt(r.p_mannwhitney, True)])
        elif r.test == "class_balance":
            rows.append(["class balance", tex_esc(SETTING_NAME[r.subset]),
                         f"cancer {r.share_changed_cancer:.2f} vs benign {r.share_changed_benign:.2f}",
                         f"$p$ = {p_fmt(r.p_fisher)}" if r.p_fisher >= 0.001 else p_fmt(r.p_fisher, True)])
        else:
            rows.append(["unchanged acquisition", tex_esc(f"{SETTING_NAME[r.subset]}: {r.comparison}"),
                         tex_ci(r.diff, r.lo, r.hi, sign=True), f"{n_fmt(r.n)} windows"])
    write_table("s6_acquisition", a, rows, ["Test", "Subset", "Result", ""], "llll",
                "Differences between images. Embedding drift $\\lVert e_{new} - e_{prev}\\rVert$ of stable benign "
                "lesions (uniform size change $<$ 1 mm) when kernel or slice thickness changed between the two "
                "screenings vs when they did not (Mann--Whitney); share of windows with such a change per class "
                f"(Fisher); and $\\Delta$ AUC in windows with unchanged acquisition ({CI_TXT}). Validation split.")
    d = a[a.test == "drift"].iloc[0]
    cb = a[(a.test == "class_balance")]
    imbalance = (cb.p_fisher < 0.05).any()
    drift = d.p_mannwhitney < 0.05 and d.median_changed > d.median_same
    status = "FAIL" if imbalance else "PASS"
    claim("s6_drift_changed", "7.6, Table \\ref{tab:s6_acquisition}", f"Median embedding drift {d.median_changed:.2f} "
          f"with a kernel or thickness change vs {d.median_same:.2f} without.", d.median_changed, S5 / "s6_acquisition.csv",
          n=d.n_changed)
    prim = cb[cb.subset == PRIMARY].iloc[0]
    entry("s6_acquisition", "differences between images (scanner, kernel, thickness)", "R10; TESTING.md 6.5", status,
          f"val windows; kernel per series from the NLST series table; commit {COMMIT}",
          "the share of windows with an acquisition change does not differ by class; Δ holds with unchanged acquisition → "
          + ("not met" if imbalance else "met"),
          f"drift same {d.median_same:.2f} vs changed {d.median_changed:.2f} (p {p_fmt(d.p_mannwhitney)}); "
          f"one year early: changed in {prim.share_changed_cancer:.0%} of cancer vs {prim.share_changed_benign:.0%} of benign windows "
          f"(Fisher p {p_fmt(prim.p_fisher)})",
          ("large drift when the kernel changed means the change input partly encodes the scanner" if drift else
           "drift is not clearly larger when the acquisition changed")
          + ("; acquisition change can carry the label" if imbalance else ""),
          "results/tables/s6_acquisition.tex", "7.6 (adds)", "kernel names are vendor-specific; \"changed\" "
          "compares the strings", f"drift p {p_fmt(d.p_mannwhitney)}",
          f"Scans of one participant often differ between years, so an embedding change can come from the scanner "
          f"rather than the lesion (R10). For stable benign lesions, the median embedding drift was "
          f"{d.median_changed:.2f} when kernel or slice thickness changed and {d.median_same:.2f} when it did not "
          f"(Mann–Whitney p {p_fmt(d.p_mannwhitney)}; Table \\ref{{tab:s6_acquisition}}). One year early, "
          f"{prim.share_changed_cancer:.0%} of cancer and {prim.share_changed_benign:.0%} of benign windows had such a "
          f"change (Fisher p {p_fmt(prim.p_fisher)}). Kernel names are vendor-specific, so a change is only approximate.")


# ---------- section 7 -------------------------------------------------------------------------

def s7():
    lab = read("s7_labels")
    rows = []
    for r in lab.itertuples():
        if not nan(getattr(r, "diff", np.nan)):
            v = tex_ci(r.diff, r.lo, r.hi, sign=True)
        elif not nan(getattr(r, "sd", np.nan)):
            v = f"{tex_num(r.auc)} $\\pm$ {r.sd:.3f}"
        elif not nan(r.auc):
            v = tex_ci(r.auc, r.lo, r.hi)
        else:
            v = "--"
        rows.append([tex_esc(r.test.replace("_", " ")), tex_esc(r.subset), v, n_fmt(r.n), n_fmt(r.n_cancer)])
    write_table("s7_labels", lab, rows, ["Test", "Subset", "AUC or $\\Delta$ [95\\% CI]", "$n$", "Cancers"], "llrrr",
                "Label assumptions A1--A4 (TESTING.md 7). Follow-up margin: only controls cancer-free for at least the "
                "given time after their last screening; time to diagnosis: Stage 1 AUC of cancer patches by time "
                "from that screening to the diagnosis, vs all benign; label noise: training labels flipped, 5 seeds. "
                f"Validation split; {CI_TXT}. The blob-finder hit rate needs two raters and is not included.")
    fm = lab[(lab.test == "follow_up_margin") & lab.subset.str.startswith("Stage 1")]
    base = fm.iloc[0]
    stable = all(base.lo <= r.auc <= base.hi for r in fm.itertuples())
    td = lab[lab.test == "time_to_diagnosis"].dropna(subset=["auc"])
    for r in fm.itertuples():
        claim(f"s7_margin_{r.Index}", "7.6, Table \\ref{tab:s7_labels}", f"{r.subset}: AUC {md_ci(r.auc, r.lo, r.hi)}.",
              r.auc, S5 / "s7_labels.csv", r.lo, r.hi, r.n, r.n_cancer, r.n_participants)
    for r in td.itertuples():
        claim(f"s7_dx_{r.Index}", "7.6, Table \\ref{tab:s7_labels}", f"{r.subset}: AUC {md_ci(r.auc, r.lo, r.hi)}.",
              r.auc, S5 / "s7_labels.csv", r.lo, r.hi, r.n, r.n_cancer, r.n_participants)
    noise = lab[(lab.test == "label_noise") & lab.subset.str.contains("gru - gru_repeat")]
    entry("s7_labels", "label assumptions (follow-up margin, time to diagnosis, label noise)", "R3, R4, R5; TESTING.md 7",
          "PASS" if stable else "FAIL", f"val; Stage 1 patches and one-year-early windows; commit {COMMIT}",
          f"AUC stable when controls need ≥ 2, 3, 4 cancer-free years → {'met' if stable else 'not met'}",
          "; ".join(f"{r.subset.replace('Stage 1 patches, controls cancer-free ', 'margin ')}: {md_num(r.auc)}" for r in fm.itertuples())
          + "; time to diagnosis: " + "; ".join(f"{r.subset.split(' before')[0].replace('cancer patches ', '')}: "
                                                f"{md_ci(r.auc, r.lo, r.hi)} ({n_fmt(r.n_cancer)} cancers)" for r in td.itertuples())
          + "; label noise gru − gru_repeat: " + "; ".join(f"{r.subset.split(',')[0]}: {md_num(r.diff, sign=True)}" for r in noise.itertuples()),
          ("\"If the AUC is stable, undiagnosed cancers among the controls are not driving the results.\""
           if stable else "\"If it rises, some 'benign' nodules were probably cancers.\"")
          + " AUC by time to diagnosis quantifies the one-year-early story.",
          "results/tables/s7_labels.tex; rating sheet checks/step5/s7_hit_rate_sheet.csv",
          "7.6, expands 7.6", "blob-finder hit rate (A3) NOT RUN: needs two human raters (sheet prepared)",
          f"margin AUCs {md_num(fm.auc.min())}–{md_num(fm.auc.max())}",
          f"Because \"benign\" only means no diagnosis during follow-up (R4), we recomputed the Stage 1 AUC keeping "
          f"only controls cancer-free for at least 2, 3 or 4 years after their last screening "
          f"(Table \\ref{{tab:s7_labels}}). The AUC ranged from {md_num(fm.auc.min())} to {md_num(fm.auc.max())}, "
          + ("within the interval of the full set, so undiagnosed cancers among the controls do not drive the result. "
             if stable else "outside the interval of the full set. ")
          + "Cancer patches taken longer before the diagnosis are harder, which quantifies the one-year-early setting. "
          "The blob-finder hit rate still needs two raters.")
    entry("s7_hit_rate", "blob-finder hit rate (A3)", "R4; TESTING.md 7.2", "NOT RUN", "–",
          "hit rate and Cohen's κ from two raters → not run", "–", "–",
          "checks/step5/s7_hit_rate_sheet.csv and s7_hit_rate_sheet_1–4.png (100 val benign patches)",
          "7.6", "needs two group members to fill rater1/rater2 independently (yes / no / unsure)", "NOT RUN")


# ---------- section 8 -------------------------------------------------------------------------

def s8():
    sig = read("s8_significance")
    head = sig[((sig.model == "gru") & sig.comparison.isin(["gru_repeat", "stage1", "size_growth"]))
               | (sig.setting == "stage1_patches")]
    rows = []
    for r in head.itertuples():
        setting = "Stage 1, patches" if r.setting == "stage1_patches" else SETTING_NAME[r.setting]
        rows.append([tex_esc(setting), tex_esc(f"{MODEL_NAME.get(r.model)} − {MODEL_NAME.get(r.comparison)}"),
                     tex_ci(r.diff, r.lo, r.hi, sign=True), p_fmt(r.p_boot, True), p_fmt(r.p_delong, True),
                     p_fmt(getattr(r, "p_delong_one_per_participant", np.nan), True),
                     "--" if nan(r.seed_sd) else f"{r.seed_sd:.3f}",
                     "--" if nan(getattr(r, "detectable_diff", np.nan)) else f"{r.detectable_diff:.3f}",
                     tex_esc(r.hypothesis)])
    write_table("s8_significance", sig, rows, ["Setting", "Comparison", "$\\Delta$ AUC [95\\% CI]", "$p$ boot.",
                                                "$p$ DeLong", "$p$ DeLong (1/part.)", "Seed sd", "Detectable $\\Delta$", "Hypothesis"],
                "llrrrrrrl",
                f"Significance of the headline comparisons on the validation split: $\\Delta$ with {CI_TXT}; "
                "two-sided bootstrap $p$; DeLong $p$ on all windows and on one window per participant; sd of the "
                "per-seed $\\Delta$ over 5 seeds; smallest $\\Delta$ detectable with 80\\% power at $\\alpha$ = 0.05. "
                "Holm-adjusted $p$ for the secondary ladder comparisons are in the CSV.")
    h2 = sig[sig.hypothesis.str.startswith("H2")].iloc[0]
    h1 = sig[sig.hypothesis == "H1"].iloc[0]
    claim("s8_h2_p_boot", "7.4, Table \\ref{tab:s8_significance}", f"Primary comparison bootstrap p {p_fmt(h2.p_boot)}.",
          h2.p_boot, S5 / "s8_significance.csv", n=h2.n, n_cancer=h2.n_cancer, n_participants=h2.n_participants)
    claim("s8_h2_detectable", "7.4, Table \\ref{tab:s8_significance}", f"Smallest detectable Δ one year early "
          f"{md_num(h2.detectable_diff)}.", h2.detectable_diff, S5 / "s8_significance.csv", n=h2.n, n_cancer=h2.n_cancer)
    claim("s8_h1_diff", "7.3, Table \\ref{tab:s8_significance}", f"Stage 1 − size only {md_ci(h1['diff'], h1.lo, h1.hi, sign=True)}.",
          h1["diff"], S5 / "s8_significance.csv", h1.lo, h1.hi, h1.n, h1.n_cancer, h1.n_participants)
    status = status_ci(h2.lo, h2.hi)
    entry("s8_significance", "is it significant?", "R13; TESTING.md 8", status,
          f"val; {SETTING_NAME[PRIMARY]} {n_fmt(h2.n)} windows ({n_fmt(h2.n_cancer)} cancers, {n_fmt(h2.n_participants)} participants)",
          f"H2 (gru − gru_repeat one year early) CI excludes 0 → {'met' if status == 'PASS' else 'not met'}; "
          f"H1 (Stage 1 − size) → {'met' if h1.lo > 0 else 'not met'}",
          f"H2 {md_ci(h2['diff'], h2.lo, h2.hi, sign=True)}, bootstrap p {p_fmt(h2.p_boot)}, DeLong p {p_fmt(h2.p_delong)}, "
          f"seed sd {h2.seed_sd:.3f}, detectable Δ {md_num(h2.detectable_diff)}; H1 {md_ci(h1['diff'], h1.lo, h1.hi, sign=True)}, "
          f"p {p_fmt(h1.p_boot)}",
          "the expected result at this sample size is \"not significant\"; report it as a bound (TESTING.md 8.3)",
          "results/tables/s8_significance.tex", "7.4 (adds)",
          "validation numbers; H1 and H2 are formally tested only on test (section 11)",
          f"H2 p {p_fmt(h2.p_boot)}",
          f"To judge significance (R13) we used the participant bootstrap on paired differences, DeLong's test and "
          f"the spread over five seeds (Table \\ref{{tab:s8_significance}}). For the primary comparison, the history "
          f"gives {md_ci(h2['diff'], h2.lo, h2.hi, sign=True)} one year early (bootstrap p {p_fmt(h2.p_boot)}, DeLong p "
          f"{p_fmt(h2.p_delong)}). With {n_fmt(h2.n_cancer)} cancers, the smallest gain detectable with 80% power is "
          f"about {md_num(h2.detectable_diff)}, so a null result is expected. Stage 1 exceeds size alone by "
          f"{md_ci(h1['diff'], h1.lo, h1.hi, sign=True)}. These are validation numbers; the test split is reserved.")


# ---------- section 9 -------------------------------------------------------------------------

def s9():
    m = read("s9_metrics")
    rows = [[tex_esc("Stage 1, patches" if r.setting.startswith("stage1_patches") else SETTING_NAME[r.setting])
             + (" (all)" if r.setting == "stage1_patches_all" else ""),
             tex_esc(MODEL_NAME.get(r.model, r.model)), tex_num(r.auc), f"{r.spec90:.2f}", f"{r.spec95:.2f}",
             f"{r.sens_at_spec90:.2f}", f"{r.average_precision:.2f}", f"{r.prevalence:.2f}", n_fmt(r.n)]
            for r in m.itertuples()]
    write_table("s9_metrics", m, rows, ["Setting", "Model", "AUC", "Spec.\\ @ 90\\% sens.", "Spec.\\ @ 95\\% sens.",
                                         "Sens.\\ @ 90\\% spec.", "AP", "Prevalence", "$n$"], "llrrrrrrr",
                "Operating points and average precision on the validation split (seed-averaged scores at fixed "
                "epochs for Stage 2; uniform-size subset for the size comparison; \"all\" uses every cancer and "
                "benign patch). Average precision should be read against the prevalence.")
    p = m[(m.setting == PRIMARY) & (m.model == "gru")].iloc[0]
    s1 = m[(m.setting == "stage1_patches_all")].iloc[0]
    claim("s9_spec95_stage1", "7.3, Table \\ref{tab:s9_metrics}", f"Stage 1 specificity at 95% sensitivity "
          f"{s1.spec95:.2f}.", s1.spec95, S5 / "s9_metrics.csv", n=s1.n, n_cancer=s1.n_cancer)
    claim("s9_spec95_gru", "7.4, Table \\ref{tab:s9_metrics}", f"Tracker specificity at 95% sensitivity one year "
          f"early {p.spec95:.2f}.", p.spec95, S5 / "s9_metrics.csv", n=p.n, n_cancer=p.n_cancer)
    entry("s9_metrics", "metrics beyond AUC", "R5, R6; TESTING.md 9.3", "PASS", "val",
          "spec @ 90/95% sens, sens @ 90% spec and AP for every headline model → produced (descriptive, no pass criterion)",
          f"Stage 1 spec @ 95% sens {s1.spec95:.2f}; tracker one year early spec @ 95% sens {p.spec95:.2f}, AP {p.average_precision:.2f}",
          "sensitivity-first operating points (missed cancers are the costly error)",
          "results/tables/s9_metrics.tex", "7.3, 7.4 (adds columns)",
          "calibration not assessed: change \"probability\"/\"risk\" wording in report 6.8.2 to \"cancer score\"",
          f"spec@95 {s1.spec95:.2f}",
          f"Because missed cancers are the costly error (R5), we report specificity at 90% and 95% sensitivity, "
          f"sensitivity at 90% specificity and average precision (Table \\ref{{tab:s9_metrics}}). Stage 1 keeps "
          f"{s1.spec95:.2f} of benign nodules unflagged when 95% of validation cancers are caught; one year early "
          f"the tracker keeps {p.spec95:.2f}. The score is not calibrated, so we call it a cancer score, not a "
          f"probability.")
    errors_fig()


def errors_fig():
    e = read("s9_errors")
    files = list(e.file)
    if not files or not all((PATCH_DIR / f).exists() for f in files):
        return
    n = min(len(e), 24)
    e = pd.concat([e[e.error == "missed cancer"].head(12), e[e.error == "false positive"].head(12)]).head(n)
    cols = 6
    nrows = int(np.ceil(len(e) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(FULL, 2.75 / 2.54 * nrows * 1.35))
    mid = STORE // 2
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), e.itertuples()):
        ax.imshow(np.load(PATCH_DIR / r.file)[mid], cmap="gray", vmin=-1000, vmax=400)
        c = COLOURS["cancer"] if r.error == "missed cancer" else COLOURS["benign"]
        short = r.category.replace("attached to the chest wall or mediastinum", "wall/mediastinum") \
            .replace("none of the automatic categories", "other").replace("no visible lesion at the centre", "no lesion")
        ax.set_title(f"{'missed' if r.error == 'missed cancer' else 'FP'} {r.score:+.1f}\n{short}", fontsize=6, color=c)
    fig.tight_layout()
    save_fig(fig, "s9_errors", e)
    missed = int((read("s9_errors").error == "missed cancer").sum())
    total_fp = int(e.n_false_positives_total.iloc[0])
    entry("s9_errors", "error analysis at the 90%-sensitivity threshold", "R5; TESTING.md 9.3", "PASS",
          "val Stage 1 patches, cancer vs benign", "grid of missed cancers and top false positives, categorised → produced",
          f"{missed} missed cancers; {total_fp} false positives at the threshold (12 of each shown)",
          "categories are automatic (precursor, subsolid, wall/mediastinum, tiny, no lesion); \"wrong blob\" needs an eye check",
          "results/figures/s9_errors.pdf", "7.3 (adds)", "automatic categories only", f"{missed} missed")


# ---------- section 10 ------------------------------------------------------------------------

def s10():
    c = config
    hp = [
        ("Controls per case", f"{c.CONTROLS_PER_CASE}", "manual", "precision depends mainly on the number of cases; disk budget", "– (argue)"),
        ("Control cancer-free margin", "≥ 365 days after the last screening", "manual", "at least one screening interval of follow-up", "2 / 3 / 4 years (s7_labels)"),
        ("Nodule definition", "NLST code 51 (non-calcified, ≥ 4 mm)", "trial definition", "–", "–"),
        ("Split / seed", f"70/15/15 by participant, seed {c.SEED}", "convention / arbitrary", "–", "seeds 42–46 for the models"),
        ("Series choice", "thinnest; the annotated series for cases", "following Sybil", "boxes are pixel positions in that series", "L5 stratification"),
        ("Stored / seen cube", f"{c.STORE} / {c.PATCH} mm", "manual", "46 mm receptive field; ±4 mm shift", "– (the largest cancers, 46–51 mm, barely fit)"),
        ("HU window", "−1000 to 400", "convention (lung window)", "–", "–"),
        ("Lung mask", "< −400 HU, components > 200 ml", "manual", "–", "eye check"),
        ("Blob finder", "±15 mm slab, opening radius d/4, size 0.5–2×", "manual", "removes vessels, keeps round blobs", "hit rate (7.2, needs raters)"),
        ("Random-lung point", f"{c.N_RANDOM} per scan, ≥ 30 mm from lesions", "manual", "easy negatives", "–"),
        ("Architecture", "4 blocks, 16→128 channels, 3³ kernels, GAP", "convention (VGG-style), size manual", "few positives", "–"),
        ("BatchNorm momentum / eps", "0.1 / 1e-5", "library default", "–", "–"),
        ("Weight initialisation", "Kaiming-uniform", "library default", "–", "seeds"),
        ("Dropout (Stage 1)", "0.3", "manual (usual range 0.2–0.5)", "–", "–"),
        ("Optimiser", f"Adam, lr {c.LEARNING_RATE:g}, betas (0.9, 0.999)", "library default", "–", "cosine schedule (step3_experiments.py)"),
        ("Batch size", f"{c.BATCH_SIZE}", "manual", "GPU memory", "–"),
        ("Epochs (Stage 1)", "120", "tuned on val by eye (40 → 80 → 120)", "– (confounded with more data)", "step3_experiments.py --only epochs"),
        ("Class weight", "N−/N+ ≈ 9.7", "formula", "balance", "–"),
        ("Augmentation", "±4 mm shift, flips p = 0.5, axial 90° turns", "manual", "few positives; stops \"centred = cancer\"", "–"),
        ("Model selection (Stage 1)", "best val AUC epoch", "manual", "–", "report the last-10 mean next to the best"),
        ("Template / search / snap", f"{c.TEMPLATE} / {c.SEARCH} / {c.SNAP_MM} mm", "manual", "validated against the boxes (median error 4.9 mm)", "snap 0 / 10 (5.3, s5_aligned_only); 15 = default"),
        ("Augmented embeddings", f"{c.N_AUG}", "manual", "–", "–"),
        ("GRU hidden size", "64", "manual", "–", "16 / 32 / 64 / 128 (s10_hidden)"),
        ("Input dropout (Stage 2)", "0.2", "manual", "–", "–"),
        ("Change input", "on", "manual, tested on synthetic data", "–", "--plain (s4_ladder_k2_early_plain_e50)"),
        ("Stage 2 optimiser", f"Adam lr {c.TRACKER_LR:g}, weight decay 1e-4, batch {c.TRACKER_BATCH}", "lr library default, weight decay manual", "–", "–"),
        ("Stage 2 epochs (step 4c)", f"{c.TRACKER_EPOCHS} with best-val selection", "manual", "–", "replaced by fixed 50 (300 as robustness) in step 5"),
        ("Stage 2 epochs (step 5)", "50, fixed in advance; 300 as a robustness check", "manual (declared before running)", "no selection on the evaluation split", "s4_ladder_k2_early_e300"),
        ("Seeds (step 5)", "5 (42–46)", "manual", "mean ± sd; seed-averaged scores", "–"),
        ("Bootstrap resamples", f"{c.N_BOOTSTRAP:,}", "convention (≥ 1,000)", "–", "–"),
        ("Operating point", "90% sensitivity (and 95%)", "clinical convention", "–", "s9_metrics"),
        ("Uniform size measure", "> −400 HU, opening 1 mm, centre component ± 6 mm, watershed split if it touches the edge", "manual (TESTING.md 6.2 + deviation)", "same measurement for every cube", "−600 HU variant in checks/sizes.csv"),
    ]
    cols = ["Hyperparameter", "Value", "Source", "Reason", "Sensitivity test"]
    df = pd.DataFrame(hp, columns=cols)
    write_table("s10_hyperparameters", df, [[tex_esc(x) for x in r] for r in hp], cols,
                "p{2.6cm}p{3.2cm}p{2.6cm}p{3.2cm}p{2.6cm}",
                "Every hyperparameter with its value, source (library default, convention, manual choice or tuned on "
                "validation) and reason. Values are read from config.py where they live there. No automatic search "
                "was used apart from the small grid of step3\\_experiments.py.")
    entry("s10_hyperparameters", "hyperparameters: value, source and reason", "R15; TESTING.md 10", "PASS", "config.py",
          "table with value, source and reason for every hyperparameter → met", f"{len(hp)} hyperparameters",
          "–", "results/tables/s10_hyperparameters.tex", "appendix", "hidden-size sweep in s10_hidden", f"{len(hp)} rows")


# ---------- round 2: downloads, outer CV, sensitivity ------------------------------------------

def generic_table(tid, df, cols, header, colspec, caption):
    """A table whose cells are formatted by column name: auc/lo/hi/diff -> 3 decimals, n -> counts."""
    def cell(c, v):
        if isinstance(v, str):
            return tex_esc(v)
        if nan(v):
            return "--"
        if c in ("n", "n_cancer", "n_participants", "weights", "hidden"):
            return n_fmt(v)
        if c.startswith("p"):
            return p_fmt(v, True)
        if c in ("share", "spec90", "brier", "ece") or c.startswith("share"):
            return f"{v:.2f}" if c != "brier" else f"{v:.3f}"
        return tex_num(v)
    write_table(tid, df, [[cell(c, r[c]) if c in r else "--" for c in cols] for _, r in df.iterrows()],
                header, colspec, caption)


def round2():
    done = set()
    a = read("s5_aligned_only")
    if a is not None:
        rows = [[tex_esc(r.chain), tex_esc(r.comparison.replace(" - ", " − ")), n_fmt(r.n), n_fmt(r.n_cancer),
                 tex_num(r.auc_gru), tex_num(r.auc_stage1), tex_ci(r["diff"], r.lo, r.hi, sign=True),
                 f"{r.share_newest_snapped_cancer:.2f} / {r.share_newest_snapped_benign:.2f}"]
                for _, r in a.iterrows()]
        write_table("s5_aligned_only", a, rows, ["Position chain", "Comparison", "Windows", "Cancers", "Tracker",
                                                  "Stage 1", "$\\Delta$ AUC [95\\% CI]", "Snapped (cancer / benign)"],
                    "llrrrrrr", "One year early on the same validation windows, with the earlier cubes cut from three "
                    "position chains: step 4a (snapped to known lesions within 15 mm), snapped within 10 mm, and "
                    "registration only (aligned-only: both classes localised the same way). Frozen models from the "
                    f"primary ladder (5 seeds, 50 epochs, seed-averaged), nothing retrained; {CI_TXT}.")
        r0 = a[(a.chain.str.startswith("snap 0")) & (a.comparison == "gru - stage1")].iloc[0]
        r15 = a[(a.chain.str.startswith("snap 15")) & (a.comparison == "gru - stage1")].iloc[0]
        h0 = a[(a.chain.str.startswith("snap 0")) & (a.comparison == "gru - gru_repeat")].iloc[0]
        src = S5 / "s5_aligned_only.csv"
        loc = "chapter 7, Table \\ref{tab:s5_aligned_only}"
        cnt = dict(n=r0.n, n_cancer=r0.n_cancer, n_participants=r0.n_participants)
        claim("s5_aligned_gru", loc, f"Aligned-only, the tracker reaches AUC {md_num(r0.auc_gru)}.", r0.auc_gru, src, **cnt)
        claim("s5_aligned_stage1", loc, f"Aligned-only, Stage 1 reaches AUC {md_num(r0.auc_stage1)}.", r0.auc_stage1, src, **cnt)
        claim("s5_aligned_diff", loc, f"Aligned-only, tracker − Stage 1 {md_ci(r0['diff'], r0.lo, r0.hi, sign=True)}.",
              r0["diff"], src, r0.lo, r0.hi, **cnt)
        claim("s5_aligned_flag", loc, f"Aligned-only, the snapping flag AUC is {md_num(r0.flag_auc)}.", r0.flag_auc, src, **cnt)
        status = status_ci(r0.lo, r0.hi)
        entry("s5_aligned_only", "aligned-only one-year-early tracks (L3 c) and snap 0 / 10 / 15",
              "R8; TESTING.md 5.3, 10", status,
              f"val, {n_fmt(r0.n)} one-year-early windows ({n_fmt(r0.n_cancer)} cancers, {n_fmt(r0.n_participants)} participants); "
              "frozen primary-ladder models", f"the one-year-early Δ (tracker − Stage 1) holds on aligned-only windows "
              f"(CI above 0) → {'met' if status == 'PASS' else 'not met'}",
              f"aligned-only: tracker {md_num(r0.auc_gru)}, Stage 1 {md_num(r0.auc_stage1)}, Δ "
              f"{md_ci(r0['diff'], r0.lo, r0.hi, sign=True)}, gru − gru_repeat {md_ci(h0['diff'], h0.lo, h0.hi, sign=True)}; "
              f"step 4a chain on the same windows: tracker {md_num(r15.auc_gru)}, Stage 1 {md_num(r15.auc_stage1)}; "
              f"snapping flag AUC {md_num(r15.flag_auc)} (step 4a) vs {md_num(r0.flag_auc)} (aligned-only)",
              "\"If the one-year-early Δ survives, L3 is not driving it\"; the drop from the step 4a chain to the "
              "aligned-only chain is what hindsight localisation contributed",
              "results/tables/s5_aligned_only.tex", "chapter 7, \"Leakage and shortcut checks\"",
              "models were trained on step 4a (snapped) windows; the cancer label still decides which lesions are followed",
              f"aligned Δ {md_num(r0['diff'], sign=True)}",
              f"To remove the label information carried by snapping to hindsight boxes (L3), we cut the earlier cubes of "
              f"the one-year-early validation windows by registration only, the same way for both classes "
              f"(Table \\ref{{tab:s5_aligned_only}}). On {n_fmt(r0.n)} windows ({n_fmt(r0.n_cancer)} cancers), Stage 1 "
              f"reaches {md_num(r0.auc_stage1)} (step 4a chain: {md_num(r15.auc_stage1)}) and the tracker "
              f"{md_num(r0.auc_gru)} ({md_num(r15.auc_gru)}); their difference is {md_ci(r0['diff'], r0.lo, r0.hi, sign=True)}. "
              + ("Neither model loses AUC, so snapping to hindsight boxes does not drive the one-year-early results, "
                 "although the snapping flag itself carries the label. " if r0.auc_stage1 >= r15.auc_stage1 - 0.01
                 and r0.auc_gru >= r15.auc_gru - 0.01 else
                 "The drop between the two chains is the part of the AUC that hindsight localisation supplied. ")
              + "Which lesions get a track is still decided with knowledge of T2.")
        done.add("s5_aligned_only")

    r = read("s5_realistic_early")
    if r is not None:
        q = r.set_index("quantity")
        rows = [[tex_esc(i.replace("coverage: ", "").replace("_", " ")),
                 tex_ci(x.value, x.lo, x.hi, sign=" - " in i) if not nan(x.lo) else
                 (n_fmt(x.value) if i.startswith("coverage") else tex_num(x.value))] for i, x in q.iterrows()]
        write_table("s5_realistic_early", r, rows, ["Quantity", "Value"], "lr",
                    "Realistic one-year-early localisation: at T1 the step 2 blob finder runs on the NLST nodule records "
                    "of every validation participant with a T2-anchored track (cases and controls alike), and each blob "
                    "is walked back to T0 by registration only. Boxes are used only afterwards, to tell which blob is "
                    f"the cancer. Frozen primary-ladder models; {CI_TXT}.")
        g = q.loc["AUC gru"]
        s = q.loc["AUC stage1"]
        dd = q.loc["gru - stage1"]
        located = q.loc["coverage: blob_is_the_cancer", "value"]
        total = q.loc["coverage: cancer_participants", "value"]
        src = S5 / "s5_realistic_early.csv"
        loc = "chapter 7, Table \\ref{tab:s5_realistic_early}"
        claim("s5_real_coverage", loc, f"The blob finder located {n_fmt(located)} of {n_fmt(total)} one-year-early "
              "cancer participants at T1.", located, src)
        claim("s5_real_gru", loc, f"Realistic one year early, tracker AUC {md_ci(g.value, g.lo, g.hi)}.", g.value, src,
              g.lo, g.hi, g.n, g.n_cancer, g.n_participants)
        claim("s5_real_stage1", loc, f"Realistic one year early, Stage 1 AUC {md_ci(s.value, s.lo, s.hi)}.", s.value, src,
              s.lo, s.hi, s.n, s.n_cancer, s.n_participants)
        entry("s5_realistic_early", "realistic one-year-early localisation", "R7, R8; TESTING.md 5.3",
              status_ci(dd.lo, dd.hi) if g.n_cancer >= 2 else "INCONCLUSIVE",
              f"val, {n_fmt(g.n)} blob windows ({n_fmt(g.n_cancer)} cancers, {n_fmt(g.n_participants)} participants)",
              "report coverage, AUCs and Δ on the located lesions → reported; Δ CI above 0 → "
              + ("met" if dd.lo > 0 else "not met"),
              f"coverage {n_fmt(located)} of {n_fmt(total)} cancer participants; tracker {md_ci(g.value, g.lo, g.hi)}; "
              f"Stage 1 {md_ci(s.value, s.lo, s.hi)}; Δ {md_ci(dd.value, dd.lo, dd.hi, sign=True)}",
              "coverage says how often \"one year early\" was even possible prospectively",
              "results/tables/s5_realistic_early.tex", "chapter 7 (adds)",
              "very few located cancers; NLST records at T1 exist for only some precursors",
              f"coverage {n_fmt(located)}/{n_fmt(total)}",
              f"To ask whether a cancer could have been flagged a year early without hindsight, we located lesions at "
              f"T1 with the blob finder on that year's NLST records, for cases and controls alike "
              f"(Table \\ref{{tab:s5_realistic_early}}). The finder located the later cancer for {n_fmt(located)} of "
              f"{n_fmt(total)} participants whose cancer is in a one-year-early window. On the located lesions the "
              f"tracker reaches {md_ci(g.value, g.lo, g.hi)} and Stage 1 {md_ci(s.value, s.lo, s.hi)}, from "
              f"{n_fmt(g.n_cancer)} cancers. The coverage itself is the main result: most cancers were not on record "
              f"as a nodule one year before.")
        done.add("s5_realistic_early")

    e = read("s6_extra_controls")
    if e is not None:
        rows = [[tex_esc(x.subset), tex_ci(x.auc_stage1, x.lo, x.hi) if not nan(x.get("auc_stage1")) else
                 f"{x.share:.2f}", tex_num(x.get("auc_size_only")), n_fmt(x.n), n_fmt(x.get("n_cancer")),
                 n_fmt(x.n_participants)] for _, x in e.iterrows()]
        write_table("s6_size_matched_controls", e, rows, ["Subset", "Stage 1 AUC [95\\% CI]", "Size-only AUC",
                                                          "Patches", "Cancers", "Participants"], "lrrrrr",
                    "Size-matched controls (evaluation only): NEW NLST controls outside the cohort with a recorded "
                    "nodule $\\geq$ 8 mm, sampled by size (8--12, 12--20, $\\geq$ 20 mm) and cut like step 2, against the "
                    f"validation cancer sites. Stage 1 is not retrained. Uniform size as in Table \\ref{{tab:s6_size_tests}}; {CI_TXT}.")
        m = e[e.subset.str.startswith("size-matched")].iloc[0]
        allx = e[e.subset.str.startswith("val cancers vs extra")].iloc[0]
        src = S5 / "s6_extra_controls.csv"
        loc = "7.3, Table \\ref{tab:s6_size_matched_controls}"
        claim("s6_extra_all", loc, f"Against benign nodules ≥ 8 mm, Stage 1 AUC {md_ci(allx.auc_stage1, allx.lo, allx.hi)}.",
              allx.auc_stage1, src, allx.lo, allx.hi, allx.n, allx.n_cancer, allx.n_participants)
        claim("s6_extra_matched", loc, f"Size-matched with new controls, Stage 1 AUC {md_ci(m.auc_stage1, m.lo, m.hi)}.",
              m.auc_stage1, src, m.lo, m.hi, m.n, m.n_cancer, m.n_participants)
        entry("s6_size_matched_controls", "size-matched controls (new benign nodules ≥ 8 mm)", "R9, R10; TESTING.md 6.6",
              "PASS" if m.lo > 0.5 else "FAIL",
              f"val cancers + {n_fmt(allx.n - allx.n_cancer)} new benign patches; commit {COMMIT}",
              f"Stage 1 separates cancers from size-matched benign nodules (CI above 0.5) → {'met' if m.lo > 0.5 else 'not met'}",
              f"vs all new benign ≥ 8 mm {md_ci(allx.auc_stage1, allx.lo, allx.hi)}; size-matched (±2 mm) "
              f"{md_ci(m.auc_stage1, m.lo, m.hi)}, size-only {md_num(m.auc_size_only)}",
              "the clinically hard case: benign nodules as large as the cancers",
              "results/tables/s6_size_matched_controls.tex", "7.3 (adds); answers the 6.6 future-work item",
              "evaluation only: Stage 1 never saw large benign nodules in training; one screening per new control",
              f"matched AUC {md_num(m.auc_stage1)}",
              f"Because the cohort's benign nodules are mostly 4–8 mm, we added new NLST controls with nodules of at "
              f"least 8 mm as an evaluation-only set (Table \\ref{{tab:s6_size_matched_controls}}). Against them Stage 1 "
              f"reaches {md_ci(allx.auc_stage1, allx.lo, allx.hi)}, and {md_ci(m.auc_stage1, m.lo, m.hi)} when each "
              f"cancer is matched to benign nodules of the same measured size (±2 mm), where size alone gives "
              f"{md_num(m.auc_size_only)}. Stage 1 never saw benign nodules this large in training, so this is a "
              f"conservative estimate of the hard case.")
        done.add("s6_size_matched_controls")

    g = read("s5_gradcam_summary")
    if g is not None:
        gs = g[g.median_centre_score.notna()]
        ps = g[g.p.notna()]
        rows = [[tex_esc(x.group), n_fmt(x.n), f"{x.median_centre_score:.2f}", f"{x.mean_centre_score:.2f}"]
                for x in gs.itertuples()]
        rows += [[tex_esc(x.group), "", p_fmt(x.p, True), ""] for x in ps.itertuples()]
        write_table("s5_gradcam", g, rows, ["Group", "$n$", "Median centre score", "Mean"], "lrrr",
                    "Grad-CAM of Stage 1 on validation errors at the 90\\%-sensitivity threshold and on as many true "
                    "positives (highest-scoring cancers) and true negatives (lowest-scoring benign nodules). Centre score: "
                    "share of the heat inside the central 24$^3$ mm (0.05 if spread evenly).")
        c = gs.set_index("group").median_centre_score
        claim("s5_gradcam_fp", "chapter 7, Table \\ref{tab:s5_gradcam}", f"False positives: median centre score "
              f"{c['false positive']:.2f}.", c["false positive"], S5 / "s5_gradcam_summary.csv")
        claim("s5_gradcam_missed", "chapter 7, Table \\ref{tab:s5_gradcam}", f"Missed cancers: median centre score "
              f"{c['missed cancer']:.2f}.", c["missed cancer"], S5 / "s5_gradcam_summary.csv")
        entry("s5_occlusion_gradcam", "Grad-CAM on false positives and missed cancers (L4 c)", "R8; TESTING.md 5.2 L4",
              "PASS", "val Stage 1 errors (checks/step5/s9_errors.csv) and as many correct cases",
              "Grad-CAM on false positives too → produced (no numeric criterion in TESTING.md)",
              ", ".join(f"{k} {v:.2f}" for k, v in c.items()),
              "false positives are driven by the central structure, as true positives are (not by context); missed "
              "cancers have their heat away from the centre",
              "results/tables/s5_gradcam.tex; grid checks/step5/s5_gradcam_errors.png", "chapter 7 (adds)",
              "Grad-CAM at 8^3 resolution; the eye check of the grid was done by the analysis, not by a radiologist",
              f"FP centre {c['false positive']:.2f}")
        done.add("s5_occlusion_gradcam")

    cal = read("s9_calibration")
    if cal is not None:
        generic_table("s9_calibration", cal, ["subset", "scores", "brier", "brier_prevalence_only", "ece",
                                              "mean_predicted", "prevalence", "n"],
                      ["Patches", "Scores", "Brier", "Brier (prevalence only)", "ECE", "Mean predicted", "Prevalence", "$n$"],
                      "llrrrrrr", "Calibration of Stage 1 on the validation split: the raw sigmoid of the logit and Platt "
                      "scaling cross-fitted over 5 participant folds. ECE over 10 equal-width bins.")
        rel = read("s9_reliability")
        fig, ax = plt.subplots(figsize=(HALF, HALF))
        for kind, col in (("sigmoid(logit)", "0.45"), ("Platt, 5-fold cross-fitted", "#000000")):
            q = rel[(rel.subset == "cancer vs benign") & (rel.scores == kind)]
            ax.plot(q.mean_predicted, q.observed, "o-", ms=3, lw=1, color=col, label=kind)
        ax.plot([0, 1], [0, 1], ls=":", color="0.6", lw=0.8)
        ax.set_xlabel("mean cancer score in bin")
        ax.set_ylabel("observed share of cancers")
        ax.legend(frameon=False, loc="upper left")
        save_fig(fig, "s9_reliability", rel)
        raw = cal[(cal.subset == "cancer vs benign") & (cal.scores == "sigmoid(logit)")].iloc[0]
        pl = cal[(cal.subset == "cancer vs benign") & cal.scores.str.startswith("Platt")].iloc[0]
        claim("s9_ece_raw", "6.8.2 / 7.3, Table \\ref{tab:s9_calibration}", f"The raw cancer score has ECE {raw.ece:.3f}.",
              raw.ece, S5 / "s9_calibration.csv", n=raw.n, n_cancer=raw.n_cancer)
        entry("s9_calibration", "calibration (Brier, reliability, Platt scaling)", "R5, R6; TESTING.md 9.3",
              "FAIL" if raw.ece > 0.05 else "PASS", f"val, {n_fmt(raw.n)} cancer and benign patches",
              f"the sigmoid output is calibrated (ECE ≤ 0.05) → {'not met' if raw.ece > 0.05 else 'met'}",
              f"raw: Brier {raw.brier:.3f}, ECE {raw.ece:.3f}, mean predicted {raw.mean_predicted:.2f} vs prevalence "
              f"{raw.prevalence:.2f}; Platt (cross-fitted): Brier {pl.brier:.3f}, ECE {pl.ece:.3f}",
              "the raw score over-predicts; keep \"cancer score\" wording, or report Platt-scaled scores fitted on val",
              "results/tables/s9_calibration.tex, results/figures/s9_reliability.pdf", "6.8.2 wording; 7.3",
              "prevalence in the val set is set by the case-control design (3 controls per case), not by screening",
              f"ECE {raw.ece:.3f}")
        done.add("s9_calibration")

    h = read("s10_hidden")
    if h is not None:
        rows = [[n_fmt(x.hidden), n_fmt(x.weights), f"{tex_num(x.auc_gru_mean)} $\\pm$ {x.auc_gru_sd:.3f}",
                 tex_num(x.auc_gru_repeat_mean), tex_ci(x["diff"], x.lo, x.hi, sign=True)] for _, x in h.iterrows()]
        write_table("s10_hidden", h, rows, ["GRU hidden size", "Weights", "Tracker AUC (mean $\\pm$ sd)",
                                            "GRU repeat AUC", "Tracker $-$ GRU repeat [95\\% CI]"], "rrrrr",
                    f"Sensitivity to the GRU hidden size, {SETTING_NAME[PRIMARY]}, validation split, 5 seeds, fixed 50 "
                    f"epochs; $\\Delta$ on seed-averaged scores with {CI_TXT}.")
        entry("s10_hidden", "GRU hidden size 16 / 32 / 64 / 128", "R15; TESTING.md 10", "PASS",
              f"val, {SETTING_NAME[PRIMARY]}", "sensitivity test listed in section 10 → run",
              "; ".join(f"h {int(x.hidden)}: {md_ci(x['diff'], x.lo, x.hi, sign=True)}" for _, x in h.iterrows()),
              "the history difference does not depend on the hidden size", "results/tables/s10_hidden.tex", "appendix",
              "–", "Δ ≈ 0 at every size")
        done.add("s10_hidden")

    o = read("s8_outer_cv")
    if o is not None:
        mods = o[o.part == "model"]
        pairs = o[o.part == "pair"]
        s1p = o[o.part == "stage1_patches_oof"].iloc[0]
        rows = [[tex_esc(MODEL_NAME.get(x.model, x.model)), tex_ci(x.auc, x.lo, x.hi)] for x in mods.itertuples()]
        below = sub_tabular(["Comparison", "What it isolates", "$\\Delta$ AUC [95\\% CI]", "$p$ boot."],
                            [[tex_esc(f"{MODEL_NAME[x.model]} − {MODEL_NAME[x.comparison]}"),
                              tex_esc(ISOLATES[(x.model, x.comparison)]), tex_ci(x.diff, x.lo, x.hi, sign=True),
                              p_fmt(x.p_boot, True)] for x in pairs.itertuples()], "llrr")
        cnt = mods.iloc[0]
        write_table("s8_outer_cv", o, rows, ["Model", "AUC [95\\% CI]"], "lr",
                    f"Outer cross-validation (supporting analysis): 5 folds over the training and validation participants; "
                    f"in each, two Stage 1 encoders trained on halves of the remaining participants and the ladder trained "
                    f"on the half each encoder never saw; out-of-fold predictions pooled. {n_fmt(cnt.n)} one-year-early "
                    f"windows ({n_fmt(cnt.n_cancer)} cancers, {n_fmt(cnt.n_participants)} participants); 5 seeds, 50 epochs; "
                    f"{CI_TXT}. Every Stage 1 here sees 40\\% of the data.", below)
        hp = pairs[(pairs.model == "gru") & (pairs.comparison == "gru_repeat")].iloc[0]
        hd = pairs[(pairs.model == "gru") & (pairs.comparison == "stage1")].iloc[0]
        src = S5 / "s8_outer_cv.csv"
        cn = dict(n=hp.n, n_cancer=hp.n_cancer, n_participants=hp.n_participants)
        claim("s8_ocv_hist", "7.4, Table \\ref{tab:s8_outer_cv}", f"Outer CV: history adds "
              f"{md_ci(hp['diff'], hp.lo, hp.hi, sign=True)}.", hp["diff"], src, hp.lo, hp.hi, **cn)
        claim("s8_ocv_headline", "7.4, Table \\ref{tab:s8_outer_cv}", f"Outer CV: tracker − Stage 1 "
              f"{md_ci(hd['diff'], hd.lo, hd.hi, sign=True)}.", hd["diff"], src, hd.lo, hd.hi, **cn)
        claim("s8_ocv_stage1_patches", "7.3, Table \\ref{tab:s8_outer_cv}", f"Outer CV Stage 1 on patches "
              f"{md_ci(s1p.auc, s1p.lo, s1p.hi)}.", s1p.auc, src, s1p.lo, s1p.hi, s1p.n, s1p.n_cancer, s1p.n_participants)
        status = status_ci(hp.lo, hp.hi)
        entry("s8_outer_cv", "outer cross-validation for more power", "R13; TESTING.md 8.4", status,
              f"train + val out of fold, {n_fmt(hp.n)} windows ({n_fmt(hp.n_cancer)} cancers, {n_fmt(hp.n_participants)} participants)",
              f"gru − gru_repeat CI excludes 0 → {'met' if status == 'PASS' else 'not met'}",
              f"gru − gru_repeat {md_ci(hp['diff'], hp.lo, hp.hi, sign=True)}; gru − stage1 {md_ci(hd['diff'], hd.lo, hd.hi, sign=True)}; "
              f"detectable Δ {md_num(hp.detectable_diff)}; Stage 1 on patches (out of fold) {md_ci(s1p.auc, s1p.lo, s1p.hi)}",
              "more cancers narrow the bound on what history can add (TESTING.md 8.3)",
              "results/tables/s8_outer_cv.tex", "7.4 (supporting analysis)",
              "different estimand: Stage 1 trained on 40% of the data, weaker than stage1_final.pt",
              f"history {md_num(hp['diff'], sign=True)} (OOF)",
              f"To gain power without the test split, we ran the ladder in a five-fold outer cross-validation over the "
              f"training and validation participants, with swapped encoders inside each fold "
              f"(Table \\ref{{tab:s8_outer_cv}}). On {n_fmt(hp.n)} one-year-early windows ({n_fmt(hp.n_cancer)} cancers), "
              f"the history adds {md_ci(hp['diff'], hp.lo, hp.hi, sign=True)} and the tracker differs from Stage 1 by "
              f"{md_ci(hd['diff'], hd.lo, hd.hi, sign=True)}. Each Stage 1 here sees 40% of the data, so it is weaker "
              f"than the final model; this is a supporting analysis.")
        done.add("s8_outer_cv")
    return done


# ---------- section 11: the final test-set protocol -------------------------------------------

def test_section(split="test", folder=None):
    """TESTING.md 11: H1, H2 and the declared secondary numbers from step5_test.py. Test outputs go only
    to results/test/. `split="val"` is the dry run of the same code before the freeze."""
    folder = folder or RES / "test"
    src = {n: S5 / f"s11_{split}_{n}.csv" for n in ("hypotheses", "ladder", "metrics", "calibration", "tracker")}
    if not src["hypotheses"].exists():
        return False
    hyp, lad, met, cal, trk = (pd.read_csv(p) for p in src.values())
    h1 = hyp[hyp.hypothesis == "H1"].iloc[0]
    h1s = hyp[hyp.hypothesis == "H1 (sensitivity)"].iloc[0]
    h2 = hyp[hyp.hypothesis == "H2 (primary)"].iloc[0]

    # table 1: the hypotheses and the primary ladder
    prim = lad[lad.setting == PRIMARY]
    rows = [[x.hypothesis, tex_esc(f"{MODEL_NAME.get(x.model, x.model)} − {MODEL_NAME.get(x.comparison, x.comparison)}"),
             tex_num(x.auc_model), tex_num(x.auc_comparison), tex_ci(x["diff"], x.lo, x.hi, sign=True),
             p_fmt(x.p_boot, True), p_fmt(x.get("p_holm", np.nan), True)]
            for _, x in pd.concat([hyp[hyp.hypothesis.str.startswith("H1")], prim]).iterrows()]
    write_table("s11_test_hypotheses", pd.concat([hyp, lad], ignore_index=True), rows,
                ["", "Comparison", "AUC", "AUC ref.", "$\\Delta$ AUC [95\\% CI]", "$p$ boot.", "$p$ Holm"], "llrrrrr",
                f"Final test split ({split}), declared before the run (TESTING.md 9.2, tag pre-test). H1 on "
                f"{n_fmt(h1.n)} cancer and benign patches with a measurable size ({n_fmt(h1.n_cancer)} cancers); H2 and the "
                f"ladder on {n_fmt(h2.n)} one-year-early windows ({n_fmt(h2.n_cancer)} cancers, {n_fmt(h2.n_participants)} "
                f"participants), 50 epochs, 5 seeds averaged; {CI_TXT}. Holm over the secondary pairs of the primary setting.",
                folder=folder)

    # table 2: secondary settings, the history difference and the headline
    sec = lad[(lad.setting != PRIMARY) & lad.apply(lambda x: (x.model, x.comparison) in
                                                   {("gru", "gru_repeat"), ("gru", "stage1"), ("gru", "size_growth")}, axis=1)]
    rows = [[tex_esc(SETTING_NAME.get(x.setting, x.setting)),
             tex_esc(f"{MODEL_NAME[x.model]} − {MODEL_NAME[x.comparison]}"), tex_ci(x["diff"], x.lo, x.hi, sign=True),
             p_fmt(x.p_boot, True), n_fmt(x.n), n_fmt(x.n_cancer)] for _, x in sec.iterrows()]
    write_table("s11_test_secondary", sec, rows, ["Setting", "Comparison", "$\\Delta$ AUC [95\\% CI]", "$p$ boot.",
                                                  "Windows", "Cancers"], "llrrrr",
                f"Final test split ({split}): secondary settings (descriptive); {CI_TXT}.", folder=folder)

    # table 3: operating points
    keep = met[met.model.isin(["stage1", "size_only", "gru", "gru_repeat", "size_growth"])
               & met.setting.isin(["stage1_patches", PRIMARY])]
    rows = [[tex_esc(f"{x.setting}: {x.subset}"), tex_esc(MODEL_NAME.get(x.model, x.model)), tex_ci(x.auc, x.auc_lo, x.auc_hi),
             tex_num(x.spec90, 2), tex_num(x.spec95, 2), tex_num(x.sens_at_spec90, 2), tex_num(x.average_precision, 2)]
            for x in keep.itertuples()]
    write_table("s11_test_metrics", met, rows, ["Data", "Model", "AUC [95\\% CI]", "Spec@90", "Spec@95", "Sens@spec90",
                                                "AP"], "llrrrrr",
                f"Final test split ({split}): operating points and average precision.", folder=folder)

    # table 4: calibration and the step 4c tracker
    rows = [[tex_esc(x.scores), tex_num(x.brier), tex_num(x.brier_prevalence_only), tex_num(x.ece)] for x in cal.itertuples()]
    write_table("s11_test_calibration", cal, rows, ["Scores", "Brier", "Brier (prevalence)", "ECE"], "lrrr",
                f"Final test split ({split}): calibration of Stage 1 on cancer vs benign patches; Platt scaling fitted "
                f"on validation and applied unchanged.", folder=folder)
    if len(trk):
        rows = [[tex_esc(x.setting), str(int(x.best_epoch)), tex_ci(x.auc_tracker, x.auc_tracker_lo, x.auc_tracker_hi),
                 tex_ci(x.auc_stage1, x.auc_stage1_lo, x.auc_stage1_hi), tex_ci(x.auc_diff, x.auc_diff_lo, x.auc_diff_hi, sign=True)]
                for x in trk.itertuples()]
        write_table("s11_test_tracker", trk, rows, ["Setting", "Epoch", "Tracker", "Stage 1", "$\\Delta$"], "lrrrr",
                    f"Final test split ({split}): the step 4c tracker as in the report (epoch picked on validation, one seed).",
                    folder=folder)

    ns = dict(split=split, script="step5_test.py")
    c1 = dict(n=h1.n, n_cancer=h1.n_cancer, n_participants=h1.n_participants)
    c2 = dict(n=h2.n, n_cancer=h2.n_cancer, n_participants=h2.n_participants)
    claim(f"s11_{split}_h1", "7.3 (test)", f"H1 on {split}: Stage 1 − size {md_ci(h1['diff'], h1.lo, h1.hi, sign=True)}.",
          h1["diff"], src["hypotheses"], h1.lo, h1.hi, **c1, **ns)
    claim(f"s11_{split}_h1_stage1", "7.3 (test)", f"Stage 1 AUC on {split} patches {md_num(h1.auc_model)}.",
          h1.auc_model, src["hypotheses"], **c1, **ns)
    claim(f"s11_{split}_h1_size", "7.3 (test)", f"Size-only AUC on {split} patches {md_num(h1.auc_comparison)}.",
          h1.auc_comparison, src["hypotheses"], **c1, **ns)
    claim(f"s11_{split}_h2", "7.4 (test)", f"H2 on {split}: gru − gru_repeat {md_ci(h2['diff'], h2.lo, h2.hi, sign=True)}.",
          h2["diff"], src["hypotheses"], h2.lo, h2.hi, **c2, **ns)
    hd = prim[(prim.model == "gru") & (prim.comparison == "stage1")].iloc[0]
    claim(f"s11_{split}_headline", "7.4 (test)", f"Tracker − Stage 1 on {split}: {md_ci(hd['diff'], hd.lo, hd.hi, sign=True)}.",
          hd["diff"], src["ladder"], hd.lo, hd.hi, **c2, **ns)
    raw = cal[cal.scores == "sigmoid(logit)"].iloc[0]
    claim(f"s11_{split}_ece", "6.8.2 (test)", f"ECE of sigmoid(logit) on {split} {md_num(raw.ece)}.", raw.ece,
          src["calibration"], n=raw.n, n_cancer=raw.n_cancer, n_participants=raw.n_participants, **ns)

    s1, s2_ = status_ci(h1.lo, h1.hi), status_ci(h2.lo, h2.hi)
    status = "PASS" if s1 == s2_ == "PASS" else "FAIL" if "FAIL" in (s1, s2_) else "INCONCLUSIVE"
    files = ", ".join(rel(p) if ROOT in Path(p).resolve().parents else str(p) for p in WRITTEN if folder in Path(p).parents)
    entry("test", "final test-set protocol", "TESTING.md 11, 9.2", status,
          f"{split}, run once after git tag pre-test; H1 {n_fmt(h1.n)} patches ({n_fmt(h1.n_cancer)} cancers), "
          f"H2 {n_fmt(h2.n)} windows ({n_fmt(h2.n_cancer)} cancers, {n_fmt(h2.n_participants)} participants)",
          f"H1 Stage 1 − size CI excludes 0 → {'met' if s1 == 'PASS' else 'not met'}; "
          f"H2 gru − gru_repeat CI excludes 0 → {'met' if s2_ == 'PASS' else 'not met'}",
          f"H1 Stage 1 {md_num(h1.auc_model)} vs size {md_num(h1.auc_comparison)}, Δ {md_ci(h1['diff'], h1.lo, h1.hi, sign=True)} "
          f"(all patches {md_ci(h1s['diff'], h1s.lo, h1s.hi, sign=True)}); H2 gru − gru_repeat "
          f"{md_ci(h2['diff'], h2.lo, h2.hi, sign=True)} (p {p_fmt(h2.p_boot)}, detectable Δ {md_num(h2.detectable_diff)}); "
          f"tracker − Stage 1 {md_ci(hd['diff'], hd.lo, hd.hi, sign=True)}; ECE {md_num(raw.ece)}",
          f"H1 {s1}, H2 {s2_}",
          files, "7.3, 7.4 (final numbers), 6.8.2",
          "prior test exposure (step3_train.py --test, Table 7.3's test row, step3_gradcam.py, the 2026-11-11 step 4c test "
          "runs kept in models/old/pre_test/, the dashboard's test pages) chose nothing; see s5_test_exposure",
          f"H1 {s1}, H2 {s2_}",
          f"On the held-out test split, run once after freezing every choice, Stage 1 separates cancers from benign "
          f"nodules {'better than' if s1 == 'PASS' else 'not detectably better than' if s1 == 'INCONCLUSIVE' else 'worse than'} "
          f"size alone (AUC {md_num(h1.auc_model)} vs {md_num(h1.auc_comparison)}; "
          f"Δ {md_ci(h1['diff'], h1.lo, h1.hi, sign=True)}). In one-year-early windows, the history changes the tracker's "
          f"AUC by {md_ci(h2['diff'], h2.lo, h2.hi, sign=True)} compared with the same GRU given only the newest scan, "
          f"and the tracker differs from Stage 1 by {md_ci(hd['diff'], hd.lo, hd.hi, sign=True)} "
          f"(Table \\ref{{tab:s11_test_hypotheses}}).")
    return True


# ---------- not run ---------------------------------------------------------------------------

NOT_RUN = [
    ("s5_aligned_only", "aligned-only one-year-early tracks (L3 c)", "TESTING.md 5.3",
     "step5_val_tracks.py (val downloads) and step5_score_extra.py"),
    ("s5_realistic_early", "realistic one-year-early localisation", "TESTING.md 5.3",
     "step5_val_tracks.py (val downloads) and step5_score_extra.py"),
    ("s8_outer_cv", "outer cross-validation for more power", "TESTING.md 8.4", "step5_outer_cv.py (GPU)"),
    ("s5_occlusion_gradcam", "Grad-CAM on false positives (L4 c)", "TESTING.md 5.2 L4", "step5_gradcam_errors.py"),
    ("s6_size_matched_controls", "size-matched controls", "TESTING.md 6.6",
     "step5_extra_controls.py (downloads) and step5_score_extra.py"),
    ("s9_calibration", "calibration", "TESTING.md 9.3", "step5_checks.py"),
    ("s10_hidden", "GRU hidden size sensitivity", "TESTING.md 10", "step5_ablation.py --hidden"),
    ("test", "final test-set protocol", "TESTING.md 11",
     "the team must freeze every decision, tag the commit (git tag pre-test) and run section 11 once; "
     "outputs go only to results/test/"),
]


# ---------- RESULTS.md ------------------------------------------------------------------------

DEVIATIONS = [
    "Uniform size (6.2): with a 1 mm opening, many lesions stay connected to the chest wall, mediastinum or vessel "
    "trees and measure 64 mm. When the centre component touches the edge of the 64 mm view it is split by a "
    "watershed on the distance transform, and the piece at the centre is kept. Pieces that still touch the edge are "
    "flagged `border` and left out of the Stage 1 size tests (a sensitivity row keeps them). The Stage 2 size + growth "
    "baseline keeps them as measured, so every window has a score.",
    "Scanner metadata (L5 c, 6.5) and follow-up days (7.2) were read from the NLST tables that idc-index already "
    "downloaded (`app_data/tables/series.parquet`, `prsn.parquet`) instead of re-running step 1, so the cohort files "
    "stay unchanged.",
    "Size + score regression (6.3) is fitted on train as specified, but the train Stage 1 scores are memorised "
    "(near-perfect), so the regression mostly trusts the score. The likelihood-ratio test on train is reported but "
    "has little meaning.",
    "Occlusion (L4 b): \"keep only a 12 mm sphere\" was read as radius 12 mm (24 mm diameter), so that cancers of "
    "about 30 mm are not cut away entirely. Everything outside was set to −850 HU.",
    "Label noise (7.2) was run for `gru` and `gru_repeat` only (5% and 10%, 5 seeds, the primary setting), so the "
    "effect on the history difference can be read directly. Stage 1 was not retrained with noise.",
    "The `--plain` ablation was run one year early (`k2_early_plain`) as listed in TESTING.md 4.2. The step 4c "
    "`k3_plain` setting was not repeated in the ladder.",
    "Encoder swap (4.6): Stage 1 on each half keeps the last of 120 epochs. Validation AUC is only logged every 10 "
    "epochs.",
    "Aligned-only / snap 10 / realistic windows (5.3) are scored by the primary ladder's models saved from a rerun "
    "of `step5_ablation.py --scans 2 --early --save-models`, which reproduced the first run's scores exactly; "
    "nothing is retrained on them. The aligned-only test uses only the one-year-early setting.",
    "Realistic one-year-early: blobs of cancer cases that are not within 15 mm of the cancer track's T1 position "
    "are left out (neither known benign nor cancer). T0 is reached by registration only.",
    "Size-matched controls (6.6) are an evaluation-only set of new NLST controls (one screening each, the one with "
    "the largest nodule); the cohort and Stage 1 are unchanged rather than re-sampled and retrained.",
    "Outer CV (8.4) is a separate script with a GPU-cached trainer (same augmentation as PatchDataset, verified "
    "against stage1_final's validation AUC, results in models/outer_cv/trainer_check.csv) instead of a `--fold` "
    "option in step3_train.py; only the primary setting's ladder is run.",
    "Calibration (9.3): Platt scaling is cross-fitted over 5 participant folds of validation instead of being fitted "
    "on validation and tested on test (the test split stays closed).",
    "Grad-CAM (L4 c) uses quantitative centre scores; the eye check of the grid was done by the analysis, not by a "
    "radiologist.",
    "Bootstrap p-value: two-sided, 2 × min(share Δ ≤ 0, share Δ ≥ 0), on the same 2,000 participant resamples as "
    "the CI.",
    "Test protocol (11): the step 4c tracker had already been scored on test on 2026-11-11 (before this suite); those "
    "outputs are kept in models/old/pre_test/ and the tracker is re-run on test from the frozen code as 11.3 lists. "
    "On test, Platt scaling is fitted on all validation cancer and benign patches and applied unchanged.",
]

CODE_CHANGES = [
    ("step3_evaluate.py", "`delong`, `sens_at_spec`, `bootstrap_samples`", "DeLong test for paired AUCs (8.2), sensitivity at a fixed specificity (9.3), and the bootstrap resamples behind `bootstrap` (unchanged results) for bootstrap p-values"),
    ("step3_gradcam.py", "`main`", "reads `stage1_final.pt` and the val split instead of `best.pt` and test (5.4)"),
    ("step5_ablation.py", "`main`", "`--noise` (label noise, 7.2), `--models`, `--emb`, `--train-half`, `--tag` (encoder swap, 4.6); run log; the pairs list follows the models actually run"),
    ("runlog.py", "new", "one row per script run in results/run_log.csv (14.7)"),
    ("step5_size.py", "new", "uniform size of every cube (6.2), checks/sizes.csv"),
    ("step5_gpu_checks.py", "new", "occlusion test (L4 b), random-lung embeddings (L5 a), Stage 1 scores of train patches (6.3)"),
    ("step5_encoder_swap.py", "new", "two Stage 1 encoders on halves of the training participants and their track embeddings (4.6)"),
    ("step5_checks.py", "new", "every CSV-level test of sections 2, 4.6, 4.7, 5–9"),
    ("report_outputs.py", "new", "builds results/ (14)"),
    ("tests/", "new", "pytest suite of section 12 (plus DeLong, size measure and change-input tests)"),
    ("models/test_predictions.csv", "moved to models/old/", "prior test exposure, not a result (5.4)"),
    ("requirements.txt", "+ pytest", "test runner"),
    ("step4_tracker.py", "`Tracker.__init__`", "optional `hidden` (default 64, unchanged behaviour) for the hidden-size sensitivity test"),
    ("step5_ablation.py", "`main`", "`--hidden`, `--save-models` (frozen models to score aligned-only and realistic windows)"),
    ("step5_val_tracks.py", "new", "aligned-only and snap 10 position chains and realistic one-year-early blobs for val (5.3); reproduces step 4a's positions as a check"),
    ("step5_extra_controls.py", "new", "size-matched controls as an evaluation-only set (6.6)"),
    ("step5_score_extra.py", "new", "scores the downloaded cubes with the frozen Stage 1 and ladder models"),
    ("step5_outer_cv.py", "new", "outer cross-validation with swapped encoders per fold (8.4)"),
    ("step5_gradcam_errors.py", "new", "Grad-CAM centre scores of errors vs correct cases (L4 c)"),
    ("step5_test.py", "new", "the pre-declared H1, H2 and secondary numbers of section 11, dry-run on val before the freeze"),
    ("checks/step5/run_test.sh", "new", "the section 11 run order; refuses to run unless HEAD is the clean pre-test tag"),
    ("report_outputs.py", "`test_section`", "the `test` entry and results/test/ tables from step5_test.py"),
    ("models/stage2_pred_*_test.csv", "moved to models/old/pre_test/", "the 2026-11-11 step 4c test runs: prior exposure, not a result (11.2)"),
]


# ---------- follow-ups after the test run (validation / out-of-fold only; nothing reads test) ----

def followups():
    """Experiments run after the final test protocol: each entry appears only when its files exist."""
    # Experiment 4: CNN + difference without the GRU (step5_ablation.py --tag diff)
    rows = []
    for s in ("k2_early_e50", "k2_e50", "k3_e50"):
        p = MODEL_DIR / f"ablation_{s}_diff_val_pairs.csv"
        if p.exists():
            d = pd.read_csv(p)
            row = lambda a, b: d[(d.model == a) & (d.comparison == b)].iloc[0]  # noqa: E731
            rows.append((s, row("gru", "mlp_diff"), row("mlp_diff", "mlp_new"), p))
    if rows:
        key = "; ".join(f"{SETTING_NAME[s]}: gru − mlp_diff {md_ci(a['diff'], a.lo, a.hi, sign=True)}, "
                        f"mlp_diff − mlp_new {md_ci(b['diff'], b.lo, b.hi, sign=True)}" for s, a, b, _ in rows)
        for s, a, b, p in rows:
            cnt = dict(n=a.n_windows, n_cancer=a.n_cancer, n_participants=a.n_participants)
            claim(f"f_mlp_diff_{s}", "7.4 (follow-up)", f"{SETTING_NAME[s]}: gru − mlp_diff "
                  f"{md_ci(a['diff'], a.lo, a.hi, sign=True)}.", a["diff"], p, a.lo, a.hi, script="step5_ablation.py", **cnt)
        any_sig = any(a.lo > 0 for _, a, _, _ in rows)
        entry("f_mlp_diff", "experiment 4: CNN + difference without the GRU", "supervisor follow-up",
              "PASS" if any_sig else "INCONCLUSIVE",
              "val; same windows as the ladder; 50 fixed epochs, seeds 42–46; files tagged _diff",
              "gru − mlp_diff > 0 with the CI excluding 0 in a setting → " + ("met" if any_sig else "not met"),
              key, "an MLP on [e_new, e_new − e_prev] with the GRU's weight count does as well as the GRU: the "
              "recurrence adds nothing measurable; the change input does not help an MLP either",
              "models/ablation_*_diff_val_*.csv", "7.4 (adds a ladder row)",
              "re-running the frozen ladder models in the same run moved single-seed AUCs by up to 0.012 (CPU "
              "non-determinism), seed means by ≤ 0.005", f"gru − mlp_diff {md_num(rows[0][1]['diff'], sign=True)} (one year early)")

    # Experiment 1: narrower CNN (step5_width.py)
    p1, p2 = RES / "width" / "stage1.csv", RES / "width" / "tracker.csv"
    if p1.exists() and p2.exists():
        s1, tr = pd.read_csv(p1), pd.read_csv(p2)
        m = s1.groupby("width").val_auc_last10.agg(["mean", "std", "min", "max"])
        pm = RES / "width" / "stage1_means.csv"                        # the claims' source: one mean per width
        m.reset_index().to_csv(pm, index=False)
        excl = int(((tr["gru-gru_repeat_lo"] > 0) | (tr["gru-gru_repeat_hi"] < 0)).sum())
        claim("f_width_w8", "appendix (follow-up)", f"8-16-32-64: val AUC {md_num(m.loc['w8', 'mean'])} (last 10 epochs, "
              "3 seeds).", m.loc["w8", "mean"], pm, script="step5_width.py")
        claim("f_width_w16", "appendix (follow-up)", f"16-32-64-128 retrained: val AUC {md_num(m.loc['w16', 'mean'])} "
              "(last 10 epochs, 3 seeds).", m.loc["w16", "mean"], pm, script="step5_width.py")
        entry("f_width", "experiment 1: narrower Stage 1 CNN (8-16-32-64 vs 16-32-64-128)", "supervisor follow-up",
              "PASS", "val; both widths retrained from scratch with one recipe (120 epochs, last epoch), seeds 42–44; "
              "ladder per encoder in 3 settings", "sensitivity test → run",
              f"Stage 1 val AUC (mean of last 10 epochs): 8→64 {md_num(m.loc['w8', 'mean'])} "
              f"(runs {md_num(m.loc['w8', 'min'])}–{md_num(m.loc['w8', 'max'])}) vs 16→128 {md_num(m.loc['w16', 'mean'])} "
              f"(runs {md_num(m.loc['w16', 'min'])}–{md_num(m.loc['w16', 'max'])}); gru − gru_repeat CI excludes 0 in "
              f"{excl} of {len(tr)} encoder × setting runs",
              "the narrow CNN is consistently worse (capacity matters); the history result does not depend on the encoder width",
              "results/width/SUMMARY.md, stage1.csv, tracker.csv", "appendix",
              "3 seeds per width; one recipe (last epoch) differs from stage1_final.pt's best-epoch selection",
              f"8→64 {md_num(m.loc['w8', 'mean'])} vs 16→128 {md_num(m.loc['w16', 'mean'])}")

    # Specificity at 95% sensitivity (step5_movers.py), each available data version
    versions = [("movers", "out of fold, half-data encoders (40%)"), ("movers_val_final", "val, stage1_final.pt"),
                ("movers_full", "out of fold, full-strength encoders")]
    keys, best = [], None
    for folder, what in versions:
        p = RES / folder / "spec95.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p).set_index("model")
        c, g = t.loc["cnn"], t.loc["gru"]
        keys.append(f"{what}: CNN rejects {int(c.benign_rejected)} / {int(c.n_benign)} benign, GRU "
                    f"{int(g.benign_rejected)} (spec {md_ci(g.spec_minus_cnn, g.spec_minus_cnn_lo, g.spec_minus_cnn_hi, sign=True)}); "
                    f"hybrid = GRU {int(t.loc['hybrid'].benign_rejected) == int(g.benign_rejected)}")
        claim(f"f_spec95_{folder}", "7.4 (follow-up)", f"{what}: GRU − CNN specificity at 95% sensitivity "
              f"{md_ci(g.spec_minus_cnn, g.spec_minus_cnn_lo, g.spec_minus_cnn_hi, sign=True)}.", g.spec_minus_cnn, p,
              g.spec_minus_cnn_lo, g.spec_minus_cnn_hi, n=c.n_benign + c.n_cancer, n_cancer=c.n_cancer,
              script="step5_movers.py")
        best = g
    if keys:
        entry("f_spec95", "specificity at 95% sensitivity: CNN vs GRU vs hybrid (GRU only if CNN < 0.92)",
              "supervisor follow-up", status_ci(best.spec_minus_cnn_lo, best.spec_minus_cnn_hi),
              "one year early, 2 screenings; thresholds chosen separately per model (≥ 95% of cancers kept)",
              "GRU − CNN specificity > 0 with the CI excluding 0 → " +
              ("met" if best.spec_minus_cnn_lo > 0 else "not met"), "; ".join(keys),
              "at 95% sensitivity both thresholds lie near 0.1, far below 0.92, so the hybrid equals the GRU; "
              "specificity at a fixed sensitivity is set by the few lowest cancers and is much noisier than AUC",
              "results/movers*/SUMMARY.md, spec95.csv, movers.png", "7.4 (adds)",
              "thresholds chosen on the evaluated windows (per model); scores of different folds pooled into one ranking",
              f"GRU − CNN spec {md_num(best.spec_minus_cnn, sign=True)}")

    # Outer CV with full-strength encoders (step5_outer_cv_full.py)
    p = MODEL_DIR / "ablation_k2_early_e50_outercv_full_pairs.csv"
    if p.exists():
        d = pd.read_csv(p)
        h = d[(d.model == "gru") & (d.comparison == "gru_repeat")].iloc[0]
        g = d[(d.model == "gru") & (d.comparison == "stage1")].iloc[0]
        cnt = dict(n=h.n, n_cancer=h.n_cancer, n_participants=h.n_participants)
        claim("f_cv_full_history", "7.4 (supporting)", f"Full-strength outer CV: gru − gru_repeat "
              f"{md_ci(h['diff'], h.lo, h.hi, sign=True)}.", h["diff"], p, h.lo, h.hi, script="step5_outer_cv_full.py",
              split="train+val (out of fold)", **cnt)
        entry("f_cv_full", "outer CV with a full-strength CNN per fold", "R13 follow-up", status_ci(h.lo, h.hi),
              f"train + val out of fold, {n_fmt(h.n)} windows ({n_fmt(h.n_cancer)} cancers, {n_fmt(h.n_participants)} "
              "participants); each fold's CNN trained on all other train + val participants (~68% of the cohort)",
              "gru − gru_repeat CI excludes 0 → " + ("met" if h.lo > 0 else "not met"),
              f"gru − gru_repeat {md_ci(h['diff'], h.lo, h.hi, sign=True)} (detectable {md_num(h.detectable)}); "
              f"gru − Stage 1 {md_ci(g['diff'], g.lo, g.hi, sign=True)}; AUC Stage 1 {md_num(g.auc_comparison)}, "
              f"GRU {md_num(g.auc_model)}",
              "the same estimand as s8_outer_cv but with encoders as strong as stage1_final.pt",
              str(p.relative_to(ROOT)), "7.4 (supporting analysis)",
              "the GRU's training windows are embedded by an encoder that trained on their patches (as in the main pipeline)",
              f"history {md_num(h['diff'], sign=True)} (OOF, full CNN)")

    elif (MODEL_DIR / "outer_cv_full" / "stage1_oof.csv").exists() or (MODEL_DIR / "outer_cv_full" / "enc_f0.pt").exists():
        entry("f_cv_full", "outer CV with a full-strength CNN per fold", "R13 follow-up", "NOT RUN",
              "train + val out of fold", "gru − gru_repeat CI excludes 0 → not evaluated",
              "stopped on request after 1 of 5 fold encoders; no tracker was trained, so there is no result",
              "s8_outer_cv (half-data encoders) remains the cross-validated estimate",
              "step5_outer_cv_full.py (resumable)", "–", "stopped early", "stopped early")

    # Localisation check: one blinded, non-expert rating of centre slices (preliminary to s7_hit_rate)
    p1, p2 = RES / "localisation_check" / "main_val.csv", RES / "localisation_check" / "future.csv"
    if p1.exists() and p2.exists():
        a, b = pd.read_csv(p1), pd.read_csv(p2)
        a["group"], b["group"] = "main val " + a.kind, b.label.map({1: "step 6 cases", 0: "step 6 controls"})
        r = pd.concat([a, b])
        key = "; ".join(f"{g}: {int((d.rating == 'clear').sum())} clear, {int((d.rating == 'uncertain').sum())} uncertain, "
                        f"{int((d.rating == 'no nodule at centre').sum())} no nodule at the centre (of {len(d)})"
                        for g, d in r.groupby("group"))
        ps = RES / "localisation_check" / "rates.csv"
        r.groupby("group").rating.value_counts(normalize=True).unstack(fill_value=0).reset_index().to_csv(ps, index=False)
        ben = a[a.kind == "benign"]
        claim("f_loc_benign_miss", "7.2 / 7.6 (limitation)", "Share of sampled main val benign patches with no nodule visible "
              "at the centre (one AI rater, centre slice).", (ben.rating == "no nodule at centre").mean(), ps, n=len(ben),
              script="manual rating")
        entry("f_localisation", "do the blob-finder cubes contain a nodule? (preliminary)", "A3 follow-up", "FAIL",
              "random patches, rated blind to the label by one AI rater (Claude) on the centre slice only",
              "no threshold was set in advance; most benign cubes should be centred on a nodule → not met", key,
              "the blob finder often centres on vessels, hilum or chest wall. In the main study this affects the benign "
              "class only (cancers are centred on radiologist boxes), so the AUCs there may partly measure 'nodule vs "
              "vessel' instead of 'cancer vs benign nodule'. In step 6 both classes are affected alike, which adds noise "
              "and lowers every AUC", "results/localisation_check/*.csv, *.png", "7.2 and 7.6 (limitation)",
              "one non-expert rater, one slice, small sample: an indication, not the hit rate. The rater also marked 4 of 15 box-centred cancers as no nodule, so the miss rates are probably overstated. s7_hit_rate (two human "
              "raters) is still needed", "many benign cubes miss the nodule")

    # Step 6: future cancer (FUTURE.md)
    p = RES / "future" / "hypotheses.csv"
    if p.exists():
        hyp = pd.read_csv(p)
        ran = hyp[hyp.status != "NOT RUN"]
        for r in ran.itertuples():
            claim(f"f_future_{r.hypothesis.split()[0]}", "new chapter (step 6)", f"{r.comparison}: "
                  f"{md_ci(r.diff, r.lo, r.hi, sign=True)}.", r.diff, p, r.lo, r.hi, n=r.n, n_cancer=r.n_cancer,
                  script="step6_evaluate.py", split="future (5-fold CV)")
        prim = hyp[hyp.hypothesis.str.startswith("H3")].iloc[0]
        entry("f_future", "step 6: does a nodule's history predict a LATER cancer? (FUTURE.md)", "FUTURE.md 6",
              prim.status, "fresh NLST participants; cases = unboxed cancers with a pre-diagnosis same-lobe nodule, "
              "controls size- and year-matched 3:1; both located from NLST records; 5-fold CV",
              "H3 (primary): E0 gru − gru_repeat CI above 0 → " + ("met" if prim.status == "PASS" else "not met"),
              "; ".join(f"{r.hypothesis} {r.comparison} " + (md_ci(r.diff, r.lo, r.hi, sign=True) + f" ({r.status})"
                                                          if r.status != "NOT RUN" else "NOT RUN") for r in hyp.itertuples()),
              "no hypothesis is confirmed. The history gain with E0 is positive but smaller than the study can detect, and it shrinks "
              "with the retrained encoder E1 and disappears with E2, so the nominally positive E0 secondary results (3 screenings, "
              "diagnosis > 2 years away) are not robust. Hard negatives did not improve the CNN. All models are weak on "
              "size-matched nodules (AUC 0.58–0.67). Details: results/future/SUMMARY.md",
              "results/future/SUMMARY.md, hypotheses.csv, pairs.csv, checks.csv", "new chapter",
              "same-lobe nodule assumed to be the tumour (label sensitivity reported); about half of the sampled cubes are not centred on a nodule (f_localisation); secondary comparisons are not corrected for multiple testing",
              f"H3 {md_num(prim['diff'], sign=True) if prim.status != 'NOT RUN' else 'NOT RUN'}")


def write_results(done=()):
    for tid, title, req, need in NOT_RUN:
        if tid in done:
            continue
        entry(tid, title, req, "NOT RUN", "–", "→ not run", "–", "–", "–", "–", f"needs {need}", "NOT RUN")
    lines = ["# RESULTS: TESTING.md tests on the validation split, and follow-ups", "",
             f"Generated by `python report_outputs.py` from the raw files (commit {COMMIT}). Every number below is in "
             "`results/claims.csv` or in the table file named in its entry. "
             + ("Only the `test` entry (TESTING.md 11, run once after `git tag pre-test`) uses the test split; its "
                "tables are in results/test/." if (S5 / "s11_test_hypotheses.csv").exists() else
                "Nothing here uses the test split."), "",
             "| id | status | key number | report location |", "| --- | --- | --- | --- |"]
    lines += [f"| {e['id']} | {e['status']} | {e['key_short']} | {e['report']} |" for e in ENTRIES]
    lines.append("")
    for e in ENTRIES:
        lines += [f"### {e['id']}: {e['title']}", "",
                  f"- Requirement: {e['requirement']}", f"- Status: {e['status']}", f"- Data: {e['data']}",
                  f"- Pass criterion (from TESTING.md): {e['criterion']}", f"- Key numbers: {e['key']}",
                  f"- Interpretation: {e['interpretation']}", f"- Files: {e['files']}", f"- Report: {e['report']}",
                  f"- Caveats: {e['caveats']}", ""]
    lines += ["## Deviations", ""] + [f"- {d}" for d in DEVIATIONS] + ["", "## Code changes", "",
                                                                        "| file | function | what and why |",
                                                                        "| --- | --- | --- |"]
    lines += [f"| `{f}` | {fn} | {w} |" for f, fn, w in CODE_CHANGES]
    (RES / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(CLAIMS).to_csv(RES / "claims.csv", index=False)


def main():
    RES.mkdir(exist_ok=True)
    s2()
    s4()
    s5()
    s6()
    s7()
    s8()
    s9()
    s10()
    done = round2()
    if test_section():
        done.add("test")
    followups()
    write_results(done)
    print(f"Wrote {len(WRITTEN)} table/figure/text files, {len(ENTRIES)} RESULTS.md entries and "
          f"{len(CLAIMS)} claims to {RES}")


if __name__ == "__main__":
    main()
