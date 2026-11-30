"""
Step 5 - Outer cross-validation for more statistical power (TESTING.md 8.4).

Evaluates the ladder on ~4x more one-year-early cancers than validation alone, without the test split:

  5 outer folds over the train + val participants (by participant, stratified by label).
  In each fold, the remaining participants are split into halves A and B (the encoder swap of 4.6):
    Stage 1 trained from scratch on A's patches (120 epochs, LAST epoch kept) -> encoder A,
    the same on B -> encoder B.
    Ladder with encoder A: trained on B's windows (never seen by encoder A), predicts the fold;
    the same mirrored; the two predictions are averaged. Stage 1 baseline = mean of the two
    encoders' logits on the newest cube.
  The out-of-fold predictions of the 5 folds are pooled.

Estimand note: every Stage 1 here sees 40% of the train + val data, so it is weaker than
stage1_final.pt and the history may help more. A supporting analysis, not the main result.

Speed: all cubes are cached in GPU memory and augmented there with the same augmentation as
PatchDataset (shift up to +-4 mm per axis, flips p = 0.5 per axis, axial 90 degree turns).
`--check` first trains one encoder on the full training split and reports its val AUC, to show
this trainer reproduces step3_train.py.

Writes: models/outer_cv/folds.csv, enc_f<f>_<h>.pt, emb_f<f>_<h>.npz, stage1_oof.csv,
        models/ablation_k2_early_e50_outercv_scores.csv (+ .csv per model and seed)
Run   : python step5_outer_cv.py --check       (~5 min)
        python step5_outer_cv.py               (encoders on the GPU, then trackers on the CPU)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import (BATCH_SIZE, COHORT_DIR, LEARNING_RATE, MODEL_DIR, N_AUG, PATCH, PATCH_DIR, SEED, STORE,
                    TRACK_DIR)
from runlog import RunLog
from step3_model import PatchCNN
from step4_tracker import Tracker, make_windows

OUT = MODEL_DIR / "outer_cv"
DEV = "cuda"
EPOCHS = 120
SLACK = STORE - PATCH


# ---------- GPU cache and augmentation --------------------------------------------------------

def load_cubes(paths):
    cache = torch.empty((len(paths), STORE, STORE, STORE), dtype=torch.int16, device=DEV)
    for i, p in enumerate(paths):
        cache[i] = torch.from_numpy(np.load(p)).to(DEV)
    return cache


def to_unit(x):
    return (x.float().clamp(-1000, 400) + 1000) / 1400


AR = torch.arange(PATCH, device=DEV)


def augment(cubes, draws=None):
    """Per cube what PatchDataset(augment=True) does (random shift of up to +-4 mm per axis, a flip
    per axis with p = 0.5, a random axial 90-degree turn), vectorised on the GPU: shifts and flips
    are one gather, the turns one rot90 per group. `draws` = (offsets, flips, turns) for tests."""
    n = len(cubes)
    off, flip, k = draws if draws is not None else (torch.randint(0, SLACK + 1, (n, 3), device=DEV),
                                                     torch.rand(n, 3, device=DEV) < 0.5,
                                                     torch.randint(0, 4, (n,), device=DEV))
    idx = [torch.where(flip[:, a, None], PATCH - 1 - AR, AR) + off[:, a, None] for a in range(3)]
    b = torch.arange(n, device=DEV)[:, None, None, None]
    out = cubes[b, idx[0][:, :, None, None], idx[1][:, None, :, None], idx[2][:, None, None, :]]
    for t in range(1, 4):
        sel = k == t
        if sel.any():
            out[sel] = torch.rot90(out[sel], t, dims=(2, 3))
    return to_unit(out).unsqueeze(1)


def augment_reference(cube, off, flip, k):
    """The per-cube version, step by step as PatchDataset (used by the test)."""
    z, y, x = off.tolist()
    c = cube[z:z + PATCH, y:y + PATCH, x:x + PATCH]
    for axis in range(3):
        if flip[axis]:
            c = c.flip(axis)
    return to_unit(torch.rot90(c, int(k), dims=(1, 2)))


def centre(cubes):
    c = SLACK // 2
    return to_unit(cubes[:, c:c + PATCH, c:c + PATCH, c:c + PATCH]).unsqueeze(1)


def train_encoder(cache, idx, labels, seed=SEED, log_every=0, val=None):
    torch.manual_seed(seed)
    model = PatchCNN().to(DEV)
    y = torch.tensor(labels, dtype=torch.float32, device=DEV)[:, None]
    n_pos = float(y.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - n_pos) / n_pos], device=DEV))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    idx = torch.as_tensor(idx, device=DEV)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for b in torch.randperm(len(idx), device=DEV).split(BATCH_SIZE):
            loss = loss_fn(model(augment(cache[idx[b]])), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if log_every and epoch % log_every == 0 and val is not None:
            print(f"  epoch {epoch}: val AUC {roc_auc_score(val[2], logits(model, val[0], val[1])):.3f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def logits(model, cache, idx):
    model.eval()                     # train_encoder switches back to train() at the next epoch
    return torch.cat([model(centre(cache[torch.as_tensor(b, device=DEV)])).cpu()
                      for b in np.array_split(idx, max(1, len(idx) // 128))]).numpy().ravel()


@torch.no_grad()
def embed(model, cache, idx):
    """centre (n, 128), aug (n, 8, 128), logit (n,) of cubes idx, as step4_embed.py."""
    model.eval()
    cen, aug, lg = [], [], []
    for b in np.array_split(idx, max(1, len(idx) // 128)):
        cubes = cache[torch.as_tensor(b, device=DEV)]
        e = model.encoder(centre(cubes))
        cen.append(e.cpu())
        lg.append(model.head(e).cpu())
        aug.append(torch.stack([model.encoder(augment(cubes)).cpu() for _ in range(N_AUG)], 1))
    return torch.cat(cen).numpy(), torch.cat(aug).numpy(), torch.cat(lg).numpy().ravel()


# ---------- phases ----------------------------------------------------------------------------

def check():
    """Full training split, 120 epochs: the val AUC should match stage1_final's last-10 mean."""
    index = pd.read_csv(PATCH_DIR / "index.csv")
    index = index[index.split.isin(["train", "val"])].reset_index(drop=True)
    t0 = time.time()
    cache = load_cubes([PATCH_DIR / f for f in index.file])
    tr, va = np.flatnonzero(index.split == "train"), np.flatnonzero(index.split == "val")
    print(f"cached {len(index)} patches in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    model = train_encoder(cache, tr, index.label.values[tr], log_every=20, val=(cache, va, index.label.values[va]))
    auc = roc_auc_score(index.label.values[va], logits(model, cache, va))
    ref = pd.read_csv(MODEL_DIR / "stage1_final_log.csv")["val_auc"]
    print(f"GPU trainer: val AUC {auc:.3f} after {EPOCHS} epochs ({(time.time() - t0) / 60:.1f} min). "
          f"stage1_final: last epoch {ref.iloc[-1]:.3f}, last-10 mean {ref.tail(10).mean():.3f}")
    pd.DataFrame([{"gpu_trainer_val_auc": auc, "stage1_final_last": ref.iloc[-1],
                   "stage1_final_last10": ref.tail(10).mean(), "minutes": (time.time() - t0) / 60}]) \
        .to_csv(OUT / "trainer_check.csv", index=False)


def folds():
    pat = pd.read_csv(COHORT_DIR / "patients.csv")
    pat = pat[pat.split.isin(["train", "val"])].reset_index(drop=True)
    pat["fold"] = -1
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(pat, pat.label)):
        pat.loc[te, "fold"] = f
    rows = []
    for f in range(5):
        rest = pat[pat.fold != f]
        a, b = train_test_split(rest.pid, test_size=0.5, stratify=rest.label, random_state=SEED)
        rows += [{"fold": f, "pid": p, "half": "A"} for p in a] + [{"fold": f, "pid": p, "half": "B"} for p in b]
    halves = pd.DataFrame(rows)
    pat[["pid", "label", "split", "fold"]].to_csv(OUT / "folds.csv", index=False)
    halves.to_csv(OUT / "halves.csv", index=False)
    return pat, halves


def encoders():
    pat, halves = folds()
    index = pd.read_csv(PATCH_DIR / "index.csv")
    index = index[index.split.isin(["train", "val"])].reset_index(drop=True)
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    tr_rows = np.flatnonzero(tracks.split.isin(["train", "val"]))
    t0 = time.time()
    pcache = load_cubes([PATCH_DIR / f for f in index.file])
    tcache = load_cubes([TRACK_DIR / f for f in tracks.file.values[tr_rows]])
    print(f"cached {len(index)} patches and {len(tr_rows)} track cubes in {time.time() - t0:.0f} s", flush=True)
    fold_of = pat.set_index("pid")["fold"]
    oof = []
    for f in range(5):
        fold_idx = np.flatnonzero(index.pid.map(fold_of) == f)
        fold_logits = []
        for h in ("A", "B"):
            path = OUT / f"emb_f{f}_{h}.npz"
            pids = set(halves[(halves.fold == f) & (halves.half == h)].pid)
            idx = np.flatnonzero(index.pid.isin(pids))
            t0 = time.time()
            if (OUT / f"enc_f{f}_{h}.pt").exists():
                model = PatchCNN().to(DEV)
                model.load_state_dict(torch.load(OUT / f"enc_f{f}_{h}.pt"))
                model.eval()
            else:
                model = train_encoder(cache=pcache, idx=idx, labels=index.label.values[idx])
                torch.save(model.state_dict(), OUT / f"enc_f{f}_{h}.pt")
            fold_logits.append(logits(model, pcache, fold_idx))
            if not path.exists():
                torch.manual_seed(SEED)
                cen, aug, lg = embed(model, tcache, np.arange(len(tr_rows)))
                np.savez(path, rows=tr_rows, centre=cen, aug=aug, logit=lg)
            print(f"fold {f} half {h}: {len(idx)} patches, {(time.time() - t0) / 60:.1f} min", flush=True)
        oof.append(index.iloc[fold_idx][["file", "pid", "kind", "label"]].assign(
            fold=f, score=np.mean(fold_logits, axis=0)))
    pd.concat(oof).to_csv(OUT / "stage1_oof.csv", index=False)


def trackers(seeds=5, epochs=50):
    """The step 5 ladder (one year early, 2 screenings) per fold and encoder, pooled out of fold."""
    from step5_ablation import MLP, fit, matched_width, n_weights, predict, view
    torch.set_num_threads(8)
    pat = pd.read_csv(OUT / "folds.csv")
    halves = pd.read_csv(OUT / "halves.csv")
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    win, rows = make_windows(tracks, 2, True)
    win["fold"] = win.pid.map(pat.set_index("pid")["fold"])
    target = n_weights(Tracker())
    models = {"linear_new": ("new", lambda: MLP(128, 0)),
              "mlp_new": ("new", lambda: MLP(128, matched_width(128, target))),
              "gru_repeat": ("repeat", lambda: Tracker()), "gru": ("full", lambda: Tracker()),
              "gru_reversed": ("reversed", lambda: Tracker()),
              "mlp_concat": ("full", lambda: MLP(256, matched_width(256, target)))}
    pooled, log = [], []
    for f in range(5):
        ev = np.flatnonzero(win.fold == f)
        out = win.iloc[ev][["track_id", "pid", "label", "anchor_yr", "newest_yr"]].reset_index(drop=True).assign(fold=f)
        per_enc = []
        for h, other in (("A", "B"), ("B", "A")):
            e = np.load(OUT / f"emb_f{f}_{h}.npz")
            pos = {r: i for i, r in enumerate(e["rows"])}                 # tracks row -> npz row
            train_pids = set(halves[(halves.fold == f) & (halves.half == other)].pid)
            tr = np.flatnonzero(win.pid.isin(train_pids))
            map_rows = lambda r: np.vectorize(pos.__getitem__)(r)
            x_tr = torch.tensor(e["aug"])[torch.tensor(map_rows(rows[tr]))]
            x_ev = torch.tensor(e["centre"])[torch.tensor(map_rows(rows[ev]))]
            y_tr = torch.tensor(win.label.values[tr], dtype=torch.float32)[:, None]
            sc = {"stage1": e["logit"][map_rows(rows[ev, -1])]}
            for seed in range(SEED, SEED + seeds):
                for name, (how, build) in models.items():
                    torch.manual_seed(seed)
                    model, _ = fit(build(), view(x_tr, how), y_tr, epochs, view(x_ev, how), out["label"])
                    probes = {name: view(x_ev, how)}
                    if name == "gru":
                        sh = x_ev.clone()
                        perm = torch.randperm(len(x_ev), generator=torch.Generator().manual_seed(seed))
                        sh[:, :-1] = x_ev[perm, :-1]
                        probes.update({"gru@reversed": view(x_ev, "reversed"), "gru@shuffled": sh})
                    for p, x in probes.items():
                        s = predict(model, x)
                        sc.setdefault(p, []).append(s)
                        log.append({"fold": f, "encoder": h, "model": p, "seed": seed,
                                    "auc": roc_auc_score(out.label, s)})
            per_enc.append({k: np.mean(v, axis=0) if isinstance(v, list) else v for k, v in sc.items()})
            print(f"fold {f} encoder {h}: trained on {len(tr)} windows ({int(y_tr.sum())} cancer), "
                  f"evaluated on {len(ev)} ({int(out.label.sum())} cancer)", flush=True)
        for k in per_enc[0]:
            out[k] = (per_enc[0][k] + per_enc[1][k]) / 2
        pooled.append(out)
    stem = MODEL_DIR / "ablation_k2_early_e50_outercv"
    pd.concat(pooled).to_csv(f"{stem}_scores.csv", index=False)
    pd.DataFrame(log).to_csv(f"{stem}.csv", index=False)
    return [f"{stem}_scores.csv", f"{stem}.csv"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--trackers-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run = RunLog(split="train+val (out of fold)", seeds="42-46", epochs="120 (Stage 1) / 50 (ladder)")
    if args.check:
        check()
        run.done([OUT / "trainer_check.csv"], notes="GPU trainer check")
        return
    if not args.trackers_only:
        encoders()
    outputs = trackers()
    run.done([OUT / "folds.csv", OUT / "stage1_oof.csv", *outputs], notes="outer CV, TESTING.md 8.4")


if __name__ == "__main__":
    main()
