"""
Step 5 - Encoder swap: is the tracker trained on embeddings Stage 1 has memorised? (TESTING.md 4.6)

stage1_final.pt was trained on every training participant's patches, and the anchor cubes of the
training tracks ARE those patches. So the tracker learns from embeddings Stage 1 has memorised
(the newest cube alone separates the classes almost perfectly) and is evaluated on embeddings it
has never seen. The swap removes that gap:

  1. split the TRAINING participants into halves A and B (by participant, stratified by label)
  2. train Stage 1 from scratch on A's patches and on B's (same recipe as step3_train.py,
     120 epochs, the LAST epoch is kept: nothing is chosen on validation)
  3. embed every track cube with each encoder: tracks/embeddings_A.npz, tracks/embeddings_B.npz
  4. step5_ablation.py with --emb embeddings_A.npz --train-half B (tracker trained on windows
     encoder A has never seen) and the mirror image; step5_checks.py averages the two val scores
     per window (and the two encoders' Stage 1 logits for the baseline).
Embeddings of different encoders are never mixed inside one tracker.

Writes: models/swap/halves.csv, models/swap/stage1_<half>.pt (+ _log.csv),
        tracks/embeddings_<half>.npz
Run   : python step5_encoder_swap.py            (both halves, ~1 h on the GPU)
        python step5_encoder_swap.py --embed-only
then  : python step5_ablation.py --scans 2 --early --emb embeddings_A.npz --train-half B --tag swapA
        python step5_ablation.py --scans 2 --early --emb embeddings_B.npz --train-half A --tag swapB
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from config import BATCH_SIZE, LEARNING_RATE, MODEL_DIR, N_AUG, PATCH_DIR, SEED, TRACK_DIR
from runlog import RunLog
from step3_model import PatchCNN, PatchDataset
from step3_train import DEVICE, predict, train_one_epoch
from step4_embed import TrackPatches, embed

SWAP_DIR = MODEL_DIR / "swap"
EPOCHS = 120                     # as stage1_final.pt


def halves():
    """Training participants split 50/50, stratified by label. Saved so step 5 can reuse it."""
    path = SWAP_DIR / "halves.csv"
    if path.exists():
        return pd.read_csv(path)
    patients = pd.read_csv(PATCH_DIR / "index.csv").query("split == 'train'").groupby("pid")["label"].max()
    a, b = train_test_split(patients.index, test_size=0.5, stratify=patients, random_state=SEED)
    df = pd.concat([pd.DataFrame({"pid": a, "half": "A"}), pd.DataFrame({"pid": b, "half": "B"})])
    SWAP_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def train_half(half, pids):
    torch.manual_seed(SEED)
    train_ds = PatchDataset("train", augment=True)
    train_ds.df = train_ds.df[train_ds.df["pid"].isin(pids)].reset_index(drop=True)
    val_ds = PatchDataset("val", augment=False)
    n_pos = int(train_ds.df["label"].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_ds) - n_pos) / n_pos], device=DEVICE))
    model = PatchCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=4)
    print(f"Half {half}: {len(train_ds)} patches ({n_pos} cancer), {EPOCHS} epochs, last epoch kept", flush=True)
    log = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_dl, loss_fn, optimizer)
        row = {"epoch": epoch, "train_loss": loss}
        if epoch % 10 == 0 or epoch == EPOCHS:       # logged only, never used to choose
            logits, labels = predict(model, val_dl)
            row["val_auc"] = roc_auc_score(labels.numpy(), logits.numpy())
            print(f"  epoch {epoch:3d}  train loss {loss:.3f}  val AUC {row['val_auc']:.3f}", flush=True)
        log.append(row)
    torch.save(model.state_dict(), SWAP_DIR / f"stage1_{half}.pt")
    pd.DataFrame(log).to_csv(SWAP_DIR / f"stage1_{half}_log.csv", index=False)


def embed_half(half):
    model = PatchCNN().to(DEVICE)
    model.load_state_dict(torch.load(SWAP_DIR / f"stage1_{half}.pt", map_location=DEVICE))
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    torch.manual_seed(SEED)
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    centre, logit = embed(model, TrackPatches(tracks, augment=False))
    aug = np.stack([embed(model, TrackPatches(tracks, augment=True))[0] for _ in range(N_AUG)], axis=1)
    path = TRACK_DIR / f"embeddings_{half}.npz"
    np.savez(path, files=tracks["file"].to_numpy(dtype=str), centre=centre, aug=aug, logit=logit,
             score=1 / (1 + np.exp(-logit)))
    print(f"Saved {path.name}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-only", action="store_true")
    args = parser.parse_args()
    run = RunLog(split="train halves / val", seeds=str(SEED), epochs=EPOCHS)
    h = halves()
    outputs = [SWAP_DIR / "halves.csv"]
    for half in ("A", "B"):
        if not args.embed_only:
            train_half(half, set(h.loc[h["half"] == half, "pid"]))
            outputs += [SWAP_DIR / f"stage1_{half}.pt", SWAP_DIR / f"stage1_{half}_log.csv"]
        outputs.append(embed_half(half))
    run.done(outputs, notes="encoder swap, TESTING.md 4.6")


if __name__ == "__main__":
    main()
