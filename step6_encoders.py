"""
Step 6c - Encoders for the future cohort (FUTURE.md section 4), on the GPU.

  E0    stage1_final.pt, frozen                                       (embed only)
  E1    the same recipe from scratch, main TRAIN split only           (step5_outer_cv's GPU trainer)
  E2_f  E1's recipe + the step 6 anchor cubes of the other 4 folds (cases 1, controls 0), each
        repeated HN_REPEAT times: hard negatives (and pre-diagnosis cancers) in training.
E1 and E2_f differ only in the added cubes, so E2 - E1 is the effect of the hard negatives.
Every encoder embeds every step 6 cube (centre crop + N_AUG augmented crops), in the row order of
future/tracks.csv. Sanity: each encoder's AUC on the main VALIDATION patches (clean for all of them).

Writes: future/encoders/E1.pt, E2_f<f>.pt, log.csv; future/emb_E0.npz, emb_E1.npz, emb_E2_f<f>.npz
Run   : python step6_encoders.py        (~2.5 h on an RTX 4090; resumable per encoder)
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from config import PATCH_DIR, SEED, STAGE1_MODEL
from runlog import RunLog
from step3_model import PatchCNN
from step5_outer_cv import DEV, embed, load_cubes, logits, train_encoder
from step6_cohort import OUT
from step6_tracks import CUBES

ENC = OUT / "encoders"
HN_REPEAT = 5
FOLDS = 5


def save_embedding(model, cache, rows, files, name):
    path = OUT / f"emb_{name}.npz"
    if path.exists():
        return
    torch.manual_seed(SEED)
    cen, aug, lg = embed(model, cache, rows)
    np.savez(path, files=files, centre=cen, aug=aug, logit=lg)
    print(f"  saved {path.name}", flush=True)


def main():
    run = RunLog(split="future", seeds=str(SEED), epochs=120)
    ENC.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(PATCH_DIR / "index.csv")
    main_tr = index[index.split == "train"].reset_index(drop=True)
    main_va = index[index.split == "val"].reset_index(drop=True)
    tracks = pd.read_csv(OUT / "tracks.csv")
    anchor = tracks[tracks.study_yr == tracks.anchor_yr]
    t0 = time.time()
    cache = load_cubes([PATCH_DIR / f for f in main_tr.file] + [PATCH_DIR / f for f in main_va.file]
                       + [CUBES / f for f in tracks.file])
    n_tr, n_va = len(main_tr), len(main_va)
    tr_idx, va_idx = np.arange(n_tr), np.arange(n_tr, n_tr + n_va)
    fut_rows = n_tr + n_va + np.arange(len(tracks))                   # every step 6 cube
    anc_rows = n_tr + n_va + anchor.index.to_numpy()
    files = tracks.file.to_numpy(dtype=str)
    print(f"cached {n_tr} main train, {n_va} main val and {len(tracks)} step 6 cubes in {time.time() - t0:.0f} s",
          flush=True)

    log_path = ENC / "log.csv"
    log = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
    done = {r["name"] for r in log}

    def record(name, fold, model, minutes):
        if name in done:
            return
        held = anchor if fold is None else anchor[anchor.fold == fold]
        held_rows = n_tr + n_va + held.index.to_numpy()
        log.append({"name": name, "fold": fold, "main_val_auc": roc_auc_score(main_va.label, logits(model, cache, va_idx)),
                    "future_anchor_auc": roc_auc_score(held.label, logits(model, cache, held_rows)),
                    "n_future_scored": len(held), "minutes": minutes})
        pd.DataFrame(log).to_csv(log_path, index=False)
        print(f"  {name}: main val AUC {log[-1]['main_val_auc']:.3f}, step 6 anchor AUC "
              f"{log[-1]['future_anchor_auc']:.3f} on {len(held)} ({minutes:.1f} min)", flush=True)

    # E0: the frozen model
    e0 = PatchCNN().to(DEV)
    e0.load_state_dict(torch.load(STAGE1_MODEL, map_location=DEV))
    e0.eval()
    record("E0", None, e0, 0.0)
    save_embedding(e0, cache, fut_rows, files, "E0")

    # E1 and E2_f
    labels_tr = main_tr.label.to_numpy()
    specs = [("E1", None)] + [(f"E2_f{f}", f) for f in range(FOLDS)]
    for name, fold in specs:
        path = ENC / f"{name}.pt"
        t0 = time.time()
        model = PatchCNN().to(DEV)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=DEV))
            model.eval()
        else:
            idx, lab = tr_idx, labels_tr
            if fold is not None:
                add = anchor[anchor.fold != fold]
                idx = np.concatenate([idx] + [n_tr + n_va + add.index.to_numpy()] * HN_REPEAT)
                lab = np.concatenate([lab] + [add.label.to_numpy()] * HN_REPEAT)
            print(f"{name}: training on {len(idx)} cubes ({int(lab.sum())} positive)", flush=True)
            model = train_encoder(cache, idx, lab, seed=SEED)
            torch.save(model.state_dict(), path)
        record(name, fold, model, (time.time() - t0) / 60)
        save_embedding(model, cache, fut_rows, files, name)
    run.done([str(log_path)] + [str(OUT / f"emb_{n}.npz") for n in ["E0", "E1"] + [s[0] for s in specs[1:]]],
             notes="step 6 encoders")


if __name__ == "__main__":
    main()
