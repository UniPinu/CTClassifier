"""
Step 5 - Is the GRU really learning temporal information? (the supervisor's ablation ladder)

Every model is scored on EXACTLY the windows of step 4c (k screenings, oldest first), is trained
with the tracker's recipe (BCE with pos_weight, Adam lr 1e-3, weight decay 1e-4, batch 64, a
random one of the 8 augmented embeddings per screening every epoch) for a FIXED number of epochs
(nothing is picked on the evaluation split), and is repeated over several seeds. Each MLP gets
about as many weights as the GRU it is compared with.

  model          input, oldest first          question
  stage1         newest Stage 1 logit         the current baseline (not retrained)
  linear_new     e_new                        does re-fitting a linear head on track windows help?
  mlp_new        e_new                        nonlinear capacity, no history
  gru_repeat     [e_new, ..., e_new]          the GRU architecture, no history
  gru            [e_old, ..., e_new]          the proposed model
  gru_reversed   [e_new, ..., e_old]          trained and tested in reversed order
  mlp_concat     concat(e_old, ..., e_new)    is recurrence necessary?
  mlp_diff       [e_new, e_new - e_prev]      CNN + difference, no GRU (added after the test run;
                                              validation only, own files via --tag diff)
Probes of the trained `gru` (same weights, only the evaluation input changes):
  gru@reversed   the sequence reversed        does the trained model depend on the order?
  gru@shuffled   history from another window  does it use the history's content at all?

Run   : python step5_ablation.py --scans 2 --early     one year early (where history seemed to help)
        python step5_ablation.py --scans 2             at the anchor
        python step5_ablation.py --scans 3 --plain     three screenings, no change input
        add --test ONCE at the very end
Reads : tracks/tracks.csv, tracks/embeddings.npz
Writes, in models/ (all unrounded; TESTING.md section 14 turns them into report tables):
        ablation_<setting>_<split>.csv          one row per model and seed: AUC
        ablation_<setting>_<split>_summary.csv  per model: weights, AUC mean/sd, AUC + spec@90 of avg score
        ablation_<setting>_<split>_pairs.csv    the paired differences with 95% CI, and the counts
        ablation_<setting>_<split>_scores.csv   seed-averaged score per window (for plots, DeLong)
        ablation_<setting>_<split>_curves.csv   train loss and evaluation AUC per epoch (plot only)
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from config import MODEL_DIR, N_AUG, SEED, TRACK_DIR, TRACKER_BATCH, TRACKER_LR
from step3_evaluate import bootstrap, spec_at_sens
from runlog import RunLog
from step4_tracker import Tracker, make_windows

# (better, worse, what the difference measures): paired, on the seed-averaged scores
PAIRS = [("linear_new", "stage1", "re-fitted head vs Stage 1's own head"),
         ("mlp_new", "linear_new", "nonlinear capacity"),
         ("gru_repeat", "mlp_new", "GRU architecture without history"),
         ("gru", "gru_repeat", "HISTORY, same architecture"),
         ("gru", "mlp_concat", "recurrence vs concatenation"),
         ("gru", "mlp_diff", "recurrence vs [e_new, e_new - e_prev]"),
         ("mlp_diff", "mlp_new", "the change input, no recurrence"),
         ("gru", "gru_reversed", "time order (retrained)"),
         ("gru", "gru@reversed", "time order (same weights)"),
         ("gru", "gru@shuffled", "uses the history's content"),
         ("gru", "stage1", "headline: tracker vs Stage 1")]


class MLP(nn.Module):
    """Dropout -> Linear(d_in, h) -> ReLU -> Linear(h, 1). h = 0 gives a linear model."""
    def __init__(self, d_in, h):
        super().__init__()
        hidden = [nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, 1)] if h else [nn.Linear(d_in, 1)]
        self.net = nn.Sequential(nn.Dropout(0.2), *hidden)

    def forward(self, e):                          # e: (batch, k, 128): the screenings side by side
        return self.net(e.flatten(1))


class MLPDiff(MLP):
    """MLP on [e_new, e_new - e_prev]: the GRU's input at its last step, without the recurrence."""
    def __init__(self, h, d=128):
        super().__init__(2 * d, h)

    def forward(self, e):                          # e: (batch, k, 128), oldest first
        return self.net(torch.cat([e[:, -1], e[:, -1] - e[:, -2]], dim=1))


def n_weights(model):
    return sum(p.numel() for p in model.parameters())


def matched_width(d_in, target):
    """Hidden width h for an MLP with about `target` weights: h * (d_in + 2) + 1."""
    return round((target - 1) / (d_in + 2))


def view(x, how):
    """Rearrange the screenings (axis 1) of x, shape (n, k, ...)."""
    if how == "new":
        return x[:, -1:]
    if how == "repeat":                            # newest k times; in training every copy still
        return x[:, -1:].repeat(1, x.shape[1], *[1] * (x.dim() - 2))   # draws its own augmentation
    if how == "reversed":
        return x.flip(1)
    return x


def fit(model, x_aug, y, epochs, x_ev, y_ev):
    """Train for exactly `epochs` epochs. x_aug: (n, k, N_AUG, 128). The evaluation AUC of every
    epoch is only LOGGED (for the curve figure); it never chooses anything."""
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / y.sum()).reshape(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=TRACKER_LR, weight_decay=1e-4)
    n, k = x_aug.shape[:2]
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        pick = torch.randint(0, N_AUG, (n, k))                        # one augmentation per screening
        x = x_aug[torch.arange(n)[:, None], torch.arange(k), pick]    # (n, k, 128)
        total = 0.0
        for batch in torch.randperm(n).split(TRACKER_BATCH):
            loss = loss_fn(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        curve.append({"epoch": epoch, "train_loss": total / n,
                      "eval_auc": roc_auc_score(y_ev, predict(model, x_ev))})
    return model, curve


@torch.no_grad()
def predict(model, x):
    model.eval()
    return model(x).numpy().ravel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scans", type=int, default=2)
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--plain", action="store_true", help="GRUs without the change input")
    parser.add_argument("--epochs", type=int, default=50, help="FIXED; declare it before running")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="flip this share of the TRAINING window labels, both directions (TESTING.md 7.2)")
    parser.add_argument("--models", default=None, help="comma-separated subset, e.g. gru,gru_repeat")
    parser.add_argument("--emb", default="embeddings.npz",
                        help="embeddings file in tracks/ (the encoder swap of TESTING.md 4.6 uses others)")
    parser.add_argument("--tag", default="", help="extra suffix for the output names")
    parser.add_argument("--hidden", type=int, default=64, help="GRU hidden size (sensitivity test, TESTING.md 10)")
    parser.add_argument("--save-models", action="store_true",
                        help="keep every trained model in models/ablation_models/<setting>/ (to score new windows)")
    parser.add_argument("--train-half", choices=["A", "B"], default=None,
                        help="train only on windows of this half of the training participants "
                             "(models/swap/halves.csv, the encoder swap of TESTING.md 4.6)")
    args = parser.parse_args()
    assert args.scans >= 2, "the ladder needs a history: use --scans 2 or 3"
    split = "test" if args.test else "val"
    run = RunLog(split=split, seeds=f"{SEED}-{SEED + args.seeds - 1}", epochs=args.epochs)
    name = (f"k{args.scans}" + "_early" * args.early + "_plain" * args.plain + f"_e{args.epochs}"
            + (f"_noise{round(100 * args.noise)}" if args.noise else "") + (f"_h{args.hidden}" if args.hidden != 64 else "")
            + (f"_{args.tag}" if args.tag else ""))

    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    emb = np.load(TRACK_DIR / args.emb)
    assert (emb["files"] == tracks["file"].to_numpy(dtype=str)).all(), "run step4_embed.py again"
    win, rows = make_windows(tracks, args.scans, args.early)
    is_train = win["split"] == "train"
    if args.train_half:
        halves = pd.read_csv(MODEL_DIR / "swap" / "halves.csv")
        is_train &= win["pid"].isin(halves.loc[halves["half"] == args.train_half, "pid"])
    tr, ev = np.flatnonzero(is_train), np.flatnonzero(win["split"] == split)
    rows_t = torch.tensor(rows)
    x_tr = torch.tensor(emb["aug"])[rows_t[tr]]                       # (n_tr, k, 8, 128)
    x_ev = torch.tensor(emb["centre"])[rows_t[ev]]                    # (n_ev, k, 128)
    y_clean = torch.tensor(win["label"].values[tr], dtype=torch.float32)[:, None]
    y_tr = y_clean
    out =win.iloc[ev][["track_id", "pid", "label", "anchor_yr"]].reset_index(drop=True)
    out["stage1"] = emb["logit"][rows[ev, -1]]                        # newest cube in the window

    d = x_ev.shape[-1]                                                # embedding size: 128 (64 in step5_width.py)
    target = n_weights(Tracker(args.plain, args.hidden, d))
    k = args.scans
    models = {"linear_new": ("new", lambda: MLP(d, 0)),
              "mlp_new": ("new", lambda: MLP(d, matched_width(d, target))),
              "gru_repeat": ("repeat", lambda: Tracker(args.plain, args.hidden, d)),
              "gru": ("full", lambda: Tracker(args.plain, args.hidden, d)),
              "gru_reversed": ("reversed", lambda: Tracker(args.plain, args.hidden, d)),
              "mlp_concat": ("full", lambda: MLP(d * k, matched_width(d * k, target))),
              "mlp_diff": ("full", lambda: MLPDiff(matched_width(2 * d, target), d))}
    if args.models:
        models = {m: models[m] for m in args.models.split(",")}
    print(f"Setting {name}: train {len(tr)} windows ({int(y_tr.sum())} cancer), "
          f"{split} {len(ev)} ({int(out['label'].sum())} cancer), {args.epochs} epochs, {args.seeds} seeds")

    scores, log, curves = {}, [], []
    for seed in range(SEED, SEED + args.seeds):
        if args.noise:                                                # the same flipped labels for every model
            flip = np.random.default_rng(seed).choice(len(y_clean), round(args.noise * len(y_clean)),
                                                      replace=False)
            y_tr = y_clean.clone()
            y_tr[flip] = 1 - y_tr[flip]
        for model_name, (how, build) in models.items():
            torch.manual_seed(seed)                                 # same start for every model
            model, curve = fit(build(), view(x_tr, how), y_tr, args.epochs, view(x_ev, how), out["label"])
            curves += [{"model": model_name, "seed": seed, **c} for c in curve]
            if args.save_models:
                folder = MODEL_DIR / "ablation_models" / name
                folder.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), folder / f"{model_name}_s{seed}.pt")
            probes = {model_name: view(x_ev, how)}
            if model_name == "gru":
                shuffled = x_ev.clone()
                perm = torch.randperm(len(x_ev), generator=torch.Generator().manual_seed(seed))
                shuffled[:, :-1] = x_ev[perm, :-1]                    # someone else's history
                probes.update({"gru@reversed": view(x_ev, "reversed"), "gru@shuffled": shuffled})
            for probe, x in probes.items():
                s = predict(model, x)
                scores.setdefault(probe, []).append(s)
                log.append({"model": probe, "seed": seed, "weights": n_weights(model),
                            "auc": roc_auc_score(out["label"], s)})
        print(f"  seed {seed} done", flush=True)

    for probe, s in scores.items():
        out[probe] = np.mean(s, axis=0)                               # seed-averaged score
    log = pd.DataFrame(log)
    summary = log.groupby("model", sort=False).agg(weights=("weights", "first"),
                                                   auc_mean=("auc", "mean"), auc_sd=("auc", "std"))
    summary.loc["stage1"] = [0, roc_auc_score(out["label"], out["stage1"]), 0.0]
    summary["weights"] = summary["weights"].astype(int)
    summary["auc_avg_score"] = [roc_auc_score(out["label"], out[m]) for m in summary.index]
    summary["spec90_avg_score"] = [spec_at_sens(out["label"], out[m]) for m in summary.index]
    print(f"\n{'model':14s} {'weights':>8s} {'AUC mean ± sd over seeds':>26s} {'AUC of avg score':>17s}")
    for m, r in summary.iterrows():
        print(f"{m:14s} {int(r.weights):8d} {r.auc_mean:16.3f} ± {r.auc_sd:.3f} {r.auc_avg_score:17.3f}")

    pair_list = [p for p in PAIRS if p[0] in out and p[1] in out]   # all of PAIRS unless --models
    stat = lambda d: [roc_auc_score(d["label"], d[a]) - roc_auc_score(d["label"], d[b]) for a, b, _ in pair_list]
    point, (lo, hi) = stat(out), bootstrap(out, stat)
    print(f"\nPaired differences on the seed-averaged scores, 95% CI from resampling patients:")
    for (a, b, what), p, l, h in zip(pair_list, point, lo, hi):
        flag = "  <- CI excludes 0" if l > 0 or h < 0 else ""
        print(f"  {a:12s} - {b:12s} {p:+.3f} [{l:+.3f}, {h:+.3f}]  {what}{flag}")

    # Everything the report needs, unrounded (TESTING.md section 14 builds the tables from these)
    meta = {"setting": name, "split": split, "epochs": args.epochs, "seeds": args.seeds,
            "noise": args.noise, "emb": args.emb,
            "n_train_windows": len(tr), "n_train_cancer": int(y_clean.sum()),
            "n_windows": len(out), "n_cancer": int(out["label"].sum()),
            "n_participants": out["pid"].nunique(),
            "n_cancer_participants": out.loc[out["label"] == 1, "pid"].nunique()}
    pairs = pd.DataFrame([{"model": a, "comparison": b, "measures": what, "diff": p, "lo": l, "hi": h}
                          for (a, b, what), p, l, h in zip(pair_list, point, lo, hi)])
    stem = MODEL_DIR / f"ablation_{name}_{split}"
    log.to_csv(f"{stem}.csv", index=False)
    out.to_csv(f"{stem}_scores.csv", index=False)
    summary.rename_axis("model").reset_index().assign(**meta).to_csv(f"{stem}_summary.csv", index=False)
    pairs.assign(**meta).to_csv(f"{stem}_pairs.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{stem}_curves.csv", index=False)
    run.done([f"{stem}{s}.csv" for s in ("", "_scores", "_summary", "_pairs", "_curves")],
             notes=f"{len(out)} windows, {int(out['label'].sum())} cancer")
    print(f"\nSaved {stem.name}.csv, _scores.csv, _summary.csv, _pairs.csv and _curves.csv in models/")


if __name__ == "__main__":
    main()
