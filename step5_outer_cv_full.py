"""
Step 5 - Outer cross-validation with a FULL-STRENGTH CNN per fold (the strongest CNN, option A).

step5_outer_cv.py trains each fold's CNN on only half of the other participants (40% of train + val),
so every encoder is weaker than stage1_final.pt. Here, per fold, the CNN is trained on ALL train + val
participants outside the fold (~68% of the cohort, as much as stage1_final.pt's 70%), with the same
recipe (120 epochs, LAST epoch kept, nothing chosen on held-out data). Then, as in the main pipeline,
the GRU is trained on the windows of those same participants (embedded by the encoder that trained on
their patches) and scores the held-out fold. Out-of-fold scores of the 5 folds are pooled.

Same folds as step5_outer_cv.py (models/outer_cv/folds.csv). The test split is not used.
GRU and gru_repeat: the tracker recipe of step5_ablation.py (50 fixed epochs, 5 seeds).

Writes: models/outer_cv_full/enc_f<f>.pt, emb_f<f>.npz, stage1_oof.csv,
        models/ablation_k2_early_e50_outercv_full_scores.csv
Run   : python step5_outer_cv_full.py        (~2-2.5 h on an RTX 4090)
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from config import MODEL_DIR, PATCH_DIR, SEED, TRACK_DIR
from runlog import RunLog
from step3_model import PatchCNN
from step4_tracker import Tracker, make_windows
from step5_outer_cv import DEV, embed, load_cubes, logits, train_encoder
from step5_ablation import fit, predict, view

OUT = MODEL_DIR / "outer_cv_full"
SEEDS, TRACKER_EPOCHS = 5, 50


def encoders(pat):
    index = pd.read_csv(PATCH_DIR / "index.csv")
    index = index[index.split.isin(["train", "val"])].reset_index(drop=True)
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    tr_rows = np.flatnonzero(tracks.split.isin(["train", "val"]))
    t0 = time.time()
    pcache = load_cubes([PATCH_DIR / f for f in index.file])
    tcache = load_cubes([TRACK_DIR / f for f in tracks.file.values[tr_rows]])
    print(f"cached {len(index)} patches and {len(tr_rows)} track cubes in {time.time() - t0:.0f} s", flush=True)
    fold_of = index.pid.map(pat.set_index("pid")["fold"])
    oof = []
    for f in range(5):
        t0 = time.time()
        held, train = np.flatnonzero(fold_of == f), np.flatnonzero(fold_of != f)
        if (OUT / f"enc_f{f}.pt").exists():
            model = PatchCNN().to(DEV)
            model.load_state_dict(torch.load(OUT / f"enc_f{f}.pt"))
        else:
            model = train_encoder(pcache, train, index.label.values[train])
            torch.save(model.state_dict(), OUT / f"enc_f{f}.pt")
        score = logits(model, pcache, held)
        auc = roc_auc_score(index.label.values[held], score)
        if not (OUT / f"emb_f{f}.npz").exists():
            torch.manual_seed(SEED)
            cen, aug, lg = embed(model, tcache, np.arange(len(tr_rows)))
            np.savez(OUT / f"emb_f{f}.npz", rows=tr_rows, centre=cen, aug=aug, logit=lg)
        print(f"fold {f}: CNN on {len(train)} patches, held-out patch AUC {auc:.3f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        oof.append(index.iloc[held][["file", "pid", "kind", "label"]].assign(fold=f, score=score))
    pd.concat(oof).to_csv(OUT / "stage1_oof.csv", index=False)


def trackers(pat):
    torch.set_num_threads(8)
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    win, rows = make_windows(tracks, 2, True)
    win["fold"] = win.pid.map(pat.set_index("pid")["fold"])
    keep = win.fold.notna().to_numpy()                                # train + val participants only
    win, rows = win[keep].reset_index(drop=True), rows[keep]
    pooled = []
    for f in range(5):
        e = np.load(OUT / f"emb_f{f}.npz")
        pos = {r: i for i, r in enumerate(e["rows"])}
        to_npz = np.vectorize(pos.__getitem__)
        tr, ev = np.flatnonzero(win.fold != f), np.flatnonzero(win.fold == f)
        x_tr = torch.tensor(e["aug"])[torch.tensor(to_npz(rows[tr]))]
        x_ev = torch.tensor(e["centre"])[torch.tensor(to_npz(rows[ev]))]
        y_tr = torch.tensor(win.label.values[tr], dtype=torch.float32)[:, None]
        out = win.iloc[ev][["track_id", "pid", "label", "anchor_yr", "newest_yr"]].reset_index(drop=True).assign(fold=f)
        out["stage1"] = e["logit"][to_npz(rows[ev, -1])]
        for name, how in (("gru", "full"), ("gru_repeat", "repeat")):
            s = []
            for seed in range(SEED, SEED + SEEDS):
                torch.manual_seed(seed)
                model, _ = fit(Tracker(), view(x_tr, how), y_tr, TRACKER_EPOCHS, view(x_ev, how), out["label"])
                s.append(predict(model, view(x_ev, how)))
            out[name] = np.mean(s, axis=0)
        print(f"fold {f}: GRU trained on {len(tr)} windows ({int(y_tr.sum())} cancer), scored {len(ev)} "
              f"({int(out.label.sum())} cancer); AUC CNN {roc_auc_score(out.label, out.stage1):.3f}, "
              f"GRU {roc_auc_score(out.label, out.gru):.3f}", flush=True)
        pooled.append(out)
    path = MODEL_DIR / "ablation_k2_early_e50_outercv_full_scores.csv"
    pd.concat(pooled).to_csv(path, index=False)
    return path


def summarize():
    """AUCs and paired differences (participant bootstrap) of the pooled out-of-fold scores."""
    from step3_evaluate import bootstrap, bootstrap_samples
    d = pd.read_csv(MODEL_DIR / "ablation_k2_early_e50_outercv_full_scores.csv")
    rows = []
    for a, b in (("gru", "gru_repeat"), ("gru", "stage1"), ("gru_repeat", "stage1")):
        stat = lambda s, a=a, b=b: roc_auc_score(s.label, s[a]) - roc_auc_score(s.label, s[b])  # noqa: E731
        vals = bootstrap_samples(d, stat)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append({"model": a, "comparison": b, "diff": stat(d), "lo": lo, "hi": hi,
                     "detectable": 2.8 * vals.std(), "auc_model": roc_auc_score(d.label, d[a]),
                     "auc_comparison": roc_auc_score(d.label, d[b]), "n": len(d), "n_cancer": int(d.label.sum()),
                     "n_participants": d.pid.nunique()})
    for m in ("stage1", "gru", "gru_repeat"):
        lo, hi = bootstrap(d, lambda s, m=m: roc_auc_score(s.label, s[m]))
        rows.append({"model": m, "comparison": "", "diff": np.nan, "lo": lo, "hi": hi,
                     "auc_model": roc_auc_score(d.label, d[m]), "n": len(d), "n_cancer": int(d.label.sum()),
                     "n_participants": d.pid.nunique()})
    path = MODEL_DIR / "ablation_k2_early_e50_outercv_full_pairs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    return path


def main():
    import sys
    if "--summary" in sys.argv:
        summarize()
        return
    run = RunLog(split="train+val (out of fold)", seeds=f"{SEED}-{SEED + SEEDS - 1}", epochs=TRACKER_EPOCHS)
    OUT.mkdir(parents=True, exist_ok=True)
    pat = pd.read_csv(MODEL_DIR / "outer_cv" / "folds.csv")
    encoders(pat)
    path = trackers(pat)
    run.done([str(path), str(OUT / "stage1_oof.csv"), str(summarize())], notes="full-strength CNN per fold")
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
