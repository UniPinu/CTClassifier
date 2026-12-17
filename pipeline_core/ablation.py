"""
Is the gain of the tracker really due to the history? One change at a time.

The tracker differs from the CNN in more than the history: it has a new final layer, more weights,
and it is a GRU. So six models are scored on exactly the same windows:

  name         input                  what it adds
  1 cnn        newest scan            the CNN's own score, not trained further
  2 linear     newest scan            a new final layer                        (129 weights)
  3 mlp        newest scan            a bigger network                         (61,881 weights)
  4 gru_repeat newest scan, k times   the tracker without history              (61,889 weights)
  5 gru        all k scans            the tracker with history                 (61,889 weights)
  6 mlp_concat all k scans            the history without a GRU                (61,921 weights)

Model 5 minus model 4 measures the history alone: same network, same weights, same training.

Models 2-6 are trained like the tracker in gru.py, with one difference: a FIXED number of epochs,
and the weights after the last epoch are used. Nothing is picked on the data that is reported.
This is done with five seeds; the five scores (logits) of every window are averaged before the AUC.

Run   : python ablation.py --scans 2 --early    one screening before the newest
        python ablation.py --scans 2            at the newest screening; also --scans 3
        add --test ONCE, at the very end
Reads : tracks/tracks.csv, tracks/embeddings.npz
Writes: models/ablation_<setting>_<split>.csv          one row per model
        models/ablation_<setting>_<split>_diffs.csv    the differences with their 95% CI
        models/ablation_<setting>_<split>_scores.csv   the averaged score of every window
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from config import (ABLATION_EPOCHS, ABLATION_SEEDS, MODEL_DIR, N_AUG, SEED, TRACK_DIR,
                    TRACKER_BATCH, TRACKER_LR)
from evaluate_cnn import bootstrap
from gru import Tracker, make_windows, predict

DIFFERENCES = [("gru", "gru_repeat", "the history alone"),
               ("gru", "cnn", "tracker vs CNN"),
               ("linear", "cnn", "a new final layer")]


class MLP(nn.Module):
    """Dropout -> Linear(d_in, h) -> ReLU -> Linear(h, 1). h = 0 gives one linear layer."""
    def __init__(self, d_in, h):
        super().__init__()
        layers = [nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, 1)] if h else [nn.Linear(d_in, 1)]
        self.net = nn.Sequential(nn.Dropout(0.2), *layers)

    def forward(self, e):                          # e: (batch, scans, 128)
        return self.net(e.flatten(1))              # the scans side by side


def n_weights(model):
    return sum(p.numel() for p in model.parameters())


def matched_width(d_in, target):
    """Hidden width h for an MLP with about `target` weights: it has h * (d_in + 2) + 1 of them."""
    return round((target - 1) / (d_in + 2))


def choose_scans(x, how):
    """Which scans a model sees. x: (windows, scans, ...), oldest first."""
    if how == "newest":
        return x[:, -1:]
    if how == "repeat":                            # in training, every copy draws its own augmentation
        return x[:, -1:].repeat(1, x.shape[1], *[1] * (x.dim() - 2))
    return x


def fit(model, x_aug, y):
    """Train for exactly ABLATION_EPOCHS epochs. x_aug: (windows, scans, 8, 128)."""
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / y.sum()).reshape(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=TRACKER_LR, weight_decay=1e-4)
    n, k = x_aug.shape[:2]
    for _ in range(ABLATION_EPOCHS):
        model.train()
        pick = torch.randint(0, N_AUG, (n, k))                        # one augmentation per scan
        x = x_aug[torch.arange(n)[:, None], torch.arange(k), pick]    # (windows, scans, 128)
        for batch in torch.randperm(n).split(TRACKER_BATCH):
            loss = loss_fn(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scans", type=int, default=2, help="k: screenings per window, 2 or 3")
    parser.add_argument("--early", action="store_true", help="windows end one screening before the anchor")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    k, split = args.scans, "test" if args.test else "val"
    assert k >= 2, "a history needs at least two screenings"

    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    emb = np.load(TRACK_DIR / "embeddings.npz")
    assert (emb["files"] == tracks["file"].to_numpy(dtype=str)).all(), "embeddings.npz is out of date: run embed.py"
    win, rows = make_windows(tracks, k, args.early)
    tr, ev = np.flatnonzero(win["split"] == "train"), np.flatnonzero(win["split"] == split)
    x_tr = torch.tensor(emb["aug"])[torch.tensor(rows[tr])]           # (windows, k, 8, 128)
    x_ev = torch.tensor(emb["centre"])[torch.tensor(rows[ev])]        # (windows, k, 128)
    y_tr = torch.tensor(win["label"].values[tr], dtype=torch.float32)[:, None]
    out = win.iloc[ev][["track_id", "pid", "label", "anchor_yr"]].reset_index(drop=True)
    out["cnn"] = emb["logit"][rows[ev, -1]]                           # newest cube in the window

    target = n_weights(Tracker())                                     # both MLPs get about this many
    h_new, h_all = matched_width(128, target), matched_width(128 * k, target)
    models = {"linear": ("newest", lambda: MLP(128, 0)),
              "mlp": ("newest", lambda: MLP(128, h_new)),
              "gru_repeat": ("repeat", Tracker),
              "gru": ("all", Tracker),
              "mlp_concat": ("all", lambda: MLP(128 * k, h_all))}
    print(f"The last {k} screenings up to {'one screening before ' if args.early else ''}the anchor: "
          f"train {len(tr)} windows ({int(y_tr.sum())} cancer), {split} {len(ev)} ({out['label'].sum()} cancer). "
          f"{ABLATION_EPOCHS} epochs, {ABLATION_SEEDS} seeds")

    table = [{"model": "cnn", "weights": 0}]
    for name, (how, build) in models.items():
        scores = []
        for seed in range(SEED, SEED + ABLATION_SEEDS):
            torch.manual_seed(seed)                                   # the same start for every model
            model = fit(build(), choose_scans(x_tr, how), y_tr)
            scores.append(predict(model, choose_scans(x_ev, how)))
        out[name] = np.mean(scores, axis=0)                           # average the five scores ...
        table.append({"model": name, "weights": n_weights(model)})
        print(f"  {name} trained", flush=True)

    table = pd.DataFrame(table)
    table["auc"] = [roc_auc_score(out["label"], out[m]) for m in table["model"]]   # ... then the AUC
    print("\n" + table.to_string(index=False, formatters={"auc": "{:.3f}".format}))

    stat = lambda d: [roc_auc_score(d["label"], d[a]) - roc_auc_score(d["label"], d[b])
                      for a, b, _ in DIFFERENCES]
    point, (lo, hi) = stat(out), bootstrap(out, stat)
    print("\nDifferences in AUC, 95% CI from resampling patients:")
    for (a, b, what), p, l, h in zip(DIFFERENCES, point, lo, hi):
        print(f"  {a:7s} - {b:11s} {p:+.3f} [{l:+.3f}, {h:+.3f}]   {what}")

    MODEL_DIR.mkdir(exist_ok=True)
    stem = f"ablation_k{k}{'_early' * args.early}_{split}"
    table.to_csv(MODEL_DIR / f"{stem}.csv", index=False)
    out.to_csv(MODEL_DIR / f"{stem}_scores.csv", index=False)
    pd.DataFrame([{"model": a, "minus": b, "measures": w, "diff": p, "lo": l, "hi": h}
                  for (a, b, w), p, l, h in zip(DIFFERENCES, point, lo, hi)]
                 ).to_csv(MODEL_DIR / f"{stem}_diffs.csv", index=False)
    print(f"\nSaved models/{stem}.csv, _diffs.csv and _scores.csv")


if __name__ == "__main__":
    main()
