"""
Step 5 - Experiment 1: a narrower Stage 1 CNN (8-16-32-64 channels instead of 16-32-64-128).

Both widths are trained from scratch with the SAME recipe and the same seeds, so the comparison is
width only, not "new recipe vs stage1_final.pt":
  - step3_train.py's recipe (Adam lr 1e-3, batch 32, pos_weight, Stage 1 augmentation), 120 epochs
  - the LAST epoch is kept (as step5_encoder_swap.py); val AUC is logged every epoch but chooses
    nothing. Best-epoch and last-10 values are reported only for comparison with stage1_final.pt.
  - seeds 42, 43, 44 for each width
Then for each trained encoder:
  - embed every track cube (as step4_embed.py): tracks/embeddings_<run>.npz (64 or 128 numbers)
  - the full ablation ladder (step5_ablation.py, 50 fixed epochs, 5 tracker seeds) on VALIDATION
    in the three settings: 2 scans one year early, 2 scans, 3 scans. The GRU keeps hidden size 64;
    its input is 2 x 64 = 128 (narrow) or 2 x 128 = 256 (current). Every MLP is matched to it.

Validation only: the test split was used once (TESTING.md 11) and is not touched here.
Resumable: every step is skipped when its output exists.

Writes: models/width/<run>.pt, models/width/<run>_log.csv   (run = w8_s42, w16_s42, ...)
        tracks/embeddings_<run>.npz                          (git-ignored, rebuilt from the .pt)
        models/ablation_<setting>_width_<run>_val*.csv       (step5_ablation.py)
        results/width/stage1.csv, results/width/tracker.csv, results/width/SUMMARY.md
Run   : python step5_width.py               (~3-4 h on an RTX 4090)
        python step5_width.py --summary     (only rebuild the summary from the files)
"""
import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config import BATCH_SIZE, LEARNING_RATE, MODEL_DIR, N_AUG, ROOT, SEED, TRACK_DIR
from runlog import RunLog
from step3_model import PatchCNN, PatchDataset
from step3_train import DEVICE, predict, train_one_epoch
from step4_embed import TrackPatches, embed

EPOCHS = 120
WORKERS = 10
SEEDS = (42, 43, 44)
WIDTHS = {"w16": (16, 32, 64, 128), "w8": (8, 16, 32, 64)}          # w16 = the current design
SETTINGS = {"k2_early_e50": ["--scans", "2", "--early"], "k2_e50": ["--scans", "2"], "k3_e50": ["--scans", "3"]}
WIDTH_DIR = MODEL_DIR / "width"
OUT_DIR = ROOT / "results" / "width"
# (better, worse) pairs reported per encoder; all are in step5_ablation.py's PAIRS
PAIRS = [("gru", "gru_repeat"), ("gru", "stage1"), ("gru", "mlp_concat"), ("gru", "mlp_diff"),
         ("linear_new", "stage1"), ("gru", "gru@reversed")]


def runs():
    return [(w, s) for s in SEEDS for w in WIDTHS]                     # alternate widths: balanced if stopped


def train(width, seed):
    name = f"{width}_s{seed}"
    path = WIDTH_DIR / f"{name}.pt"
    if path.exists():
        return
    log_run = RunLog(split="val", seeds=str(seed), epochs=EPOCHS)
    t0 = time.time()
    torch.manual_seed(seed)
    train_ds, val_ds = PatchDataset("train", augment=True), PatchDataset("val", augment=False)
    n_pos = int(train_ds.df["label"].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_ds) - n_pos) / n_pos], device=DEVICE))
    model = PatchCNN(WIDTHS[width]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Workers stay alive between epochs: on Windows, starting them anew every epoch (step3_train.py)
    # costs more than the training itself. Loading speed only; the recipe is unchanged.
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS,
                          persistent_workers=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=WORKERS // 2, persistent_workers=True)
    n_w = sum(p.numel() for p in model.parameters())
    print(f"\n=== {name}: channels {WIDTHS[width]}, {n_w:,} weights, {len(train_ds)} patches "
          f"({n_pos} cancer), {EPOCHS} epochs, last epoch kept", flush=True)
    log = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_dl, loss_fn, optimizer)
        logits, labels = predict(model, val_dl)                       # logged only, never used to choose
        log.append({"epoch": epoch, "train_loss": loss, "val_auc": roc_auc_score(labels.numpy(), logits.numpy())})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train loss {loss:.3f}  val AUC {log[-1]['val_auc']:.3f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    WIDTH_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).assign(weights=n_w, minutes=(time.time() - t0) / 60).to_csv(
        WIDTH_DIR / f"{name}_log.csv", index=False)
    torch.save(model.state_dict(), path)                              # saved last: marks the run as done
    log_run.done([str(path), str(WIDTH_DIR / f"{name}_log.csv")], notes=f"experiment 1, {WIDTHS[width]}")


def embed_tracks(width, seed):
    name = f"{width}_s{seed}"
    path = TRACK_DIR / f"embeddings_{name}.npz"
    if path.exists():
        return
    model = PatchCNN(WIDTHS[width]).to(DEVICE)
    model.load_state_dict(torch.load(WIDTH_DIR / f"{name}.pt", map_location=DEVICE))
    model.eval()
    torch.manual_seed(SEED)
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    centre, logit = embed(model, TrackPatches(tracks, augment=False))
    aug = np.stack([embed(model, TrackPatches(tracks, augment=True))[0] for _ in range(N_AUG)], axis=1)
    np.savez(path, files=tracks["file"].to_numpy(dtype=str), centre=centre, aug=aug, logit=logit,
             score=1 / (1 + np.exp(-logit)))
    print(f"Saved {path.name}: centre {centre.shape}", flush=True)


def ablation(width, seed):
    name = f"{width}_s{seed}"
    for setting, flags in SETTINGS.items():
        if (MODEL_DIR / f"ablation_{setting}_width_{name}_val_pairs.csv").exists():
            continue
        print(f"--- ablation {setting} with {name}", flush=True)
        subprocess.run([sys.executable, "step5_ablation.py", *flags, "--emb", f"embeddings_{name}.npz",
                        "--tag", f"width_{name}"], cwd=ROOT, check=True)


def summary():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s1 = []
    for width, seed in runs():
        f = WIDTH_DIR / f"{width}_s{seed}_log.csv"
        if not f.exists():
            continue
        log = pd.read_csv(f)
        s1.append({"width": width, "channels": "-".join(map(str, WIDTHS[width])), "seed": seed,
                   "weights": int(log["weights"].iloc[0]), "val_auc_last": log["val_auc"].iloc[-1],
                   "val_auc_last10": log["val_auc"].tail(10).mean(), "val_auc_best": log["val_auc"].max(),
                   "best_epoch": int(log.loc[log["val_auc"].idxmax(), "epoch"]),
                   "minutes": log["minutes"].iloc[0]})
    s1 = pd.DataFrame(s1)
    s1.to_csv(OUT_DIR / "stage1.csv", index=False)

    tr = []
    for width, seed in runs():
        for setting in SETTINGS:
            stem = MODEL_DIR / f"ablation_{setting}_width_{width}_s{seed}_val"
            if not (stem.parent / f"{stem.name}_pairs.csv").exists():
                continue
            summ = pd.read_csv(f"{stem}_summary.csv").set_index("model")
            pairs = pd.read_csv(f"{stem}_pairs.csv").set_index(["model", "comparison"])
            row = {"width": width, "seed": seed, "setting": setting,
                   "n_windows": int(summ["n_windows"].iloc[0]), "n_cancer": int(summ["n_cancer"].iloc[0])}
            for m in ["stage1", "linear_new", "mlp_new", "gru_repeat", "gru", "mlp_concat", "mlp_diff"]:
                row[f"auc_{m}"] = summ.loc[m, "auc_avg_score"]
            for a, b in PAIRS:
                p = pairs.loc[(a, b)]
                row[f"{a}-{b}"], row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = p["diff"], p["lo"], p["hi"]
            tr.append(row)
    tr = pd.DataFrame(tr)
    tr.to_csv(OUT_DIR / "tracker.csv", index=False)
    write_markdown(s1, tr)
    print(f"Saved results/width/stage1.csv, tracker.csv and SUMMARY.md")


def write_markdown(s1, tr):
    f = lambda x: f"{x:.3f}"
    sd = lambda x: f"{x.mean():.3f} ± {x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
    lines = ["# Experiment 1: narrower Stage 1 CNN (8-16-32-64 vs 16-32-64-128)", "",
             "Generated by `python step5_width.py --summary`. Validation split only. Both widths trained "
             f"from scratch with the same recipe ({EPOCHS} epochs, last epoch kept, nothing chosen on "
             "validation) and seeds 42-44. `stage1_final.pt` (best-epoch selection) is NOT in these numbers.", "",
             "## Stage 1: validation AUC (all val patches)", "",
             "| width | channels | weights | runs | last epoch | mean of last 10 | best epoch (optimistic) | minutes/run |",
             "|---|---|---|---|---|---|---|---|"]
    for w, g in s1.groupby("width", sort=False):
        lines.append(f"| {w} | {g['channels'].iloc[0]} | {g['weights'].iloc[0]:,} | {len(g)} | {sd(g['val_auc_last'])} | "
                     f"{sd(g['val_auc_last10'])} | {sd(g['val_auc_best'])} | {g['minutes'].mean():.0f} |")
    lines += ["", "Per run:", "", "| run | last epoch | last 10 | best (epoch) |", "|---|---|---|---|"]
    for _, r in s1.iterrows():
        lines.append(f"| {r['width']}_s{r['seed']} | {f(r['val_auc_last'])} | {f(r['val_auc_last10'])} | "
                     f"{f(r['val_auc_best'])} ({r['best_epoch']}) |")
    if len(tr):
        lines += ["", "## Tracker ladder per encoder (validation, 50 fixed epochs, 5 tracker seeds)", "",
                  "AUC of the seed-averaged score, mean ± sd over the 3 encoders of each width:", ""]
        cols = ["stage1", "linear_new", "mlp_new", "gru_repeat", "gru", "mlp_concat", "mlp_diff"]
        lines += ["| setting | width | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (st, w), g in tr.groupby(["setting", "width"], sort=False):
            lines.append(f"| {st} | {w} | " + " | ".join(sd(g[f'auc_{c}']) for c in cols) + " |")
        lines += ["", "Paired differences per encoder, 95% CI from resampling patients:", "",
                  "| setting | run | " + " | ".join(f"{a} − {b}" for a, b in PAIRS) + " |",
                  "|---|---|" + "---|" * len(PAIRS)]
        for _, r in tr.iterrows():
            cells = [f"{r[f'{a}-{b}']:+.3f} [{r[f'{a}-{b}_lo']:+.3f}, {r[f'{a}-{b}_hi']:+.3f}]" for a, b in PAIRS]
            lines.append(f"| {r['setting']} | {r['width']}_s{r['seed']} | " + " | ".join(cells) + " |")
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not args.summary:
        for width, seed in runs():
            train(width, seed)
            embed_tracks(width, seed)
            ablation(width, seed)
            summary()                                                  # partial results after every run
    summary()


if __name__ == "__main__":
    main()
