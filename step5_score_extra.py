"""
Step 5 - Score the cubes of step5_val_tracks.py and step5_extra_controls.py with the FROZEN models.

  aligned-only / snap 10 (TESTING.md 5.3, 10): the one-year-early val windows of the primary
      setting, with T0 and T1 cut from the alternative position chains. Stage 1 (newest cube)
      and every ladder model saved by `step5_ablation.py --scans 2 --early --save-models`
      (trained on the usual step 4a windows, 5 seeds, seed-averaged) score them. Nothing is
      retrained, as TESTING.md 5.3 asks ("score the existing tracker and Stage 1").
  realistic one-year-early (5.3): windows [T0, T1] of blobs found at T1 by the blob finder on
      NLST records; label 0 for controls' blobs, 1 for a case's blob within SNAP_MM of its
      cancer track's T1 position; other blobs of cases are left out.
  size-matched controls (6.6): Stage 1 score and uniform size of the extra benign patches.

Writes: models/ablation_k2_early_e50_snap0_val_scores.csv, ..._snap10_val_scores.csv,
        models/ablation_k2_early_e50_realistic_val_scores.csv, models/step5_extra_controls_scores.csv,
        checks/step5/s5_realistic_coverage.csv
Run   : python step5_score_extra.py
"""
import numpy as np
import pandas as pd
import torch

from config import CHECK_DIR, MODEL_DIR, PATCH, PATCH_DIR, SEED, SNAP_MM, STORE, TRACK_DIR
from runlog import RunLog
from step3_evaluate import load_stage1
from step3_model import pick_device, to_unit
from step4_tracker import Tracker, make_windows
from step5_ablation import MLP, matched_width, n_weights, predict, view
from step5_size import measure_file

SETTING = "k2_early_e50"
C = (STORE - PATCH) // 2
OUT = CHECK_DIR / "step5"


@torch.no_grad()
def embed_files(model, paths, device):
    emb, lg = [], []
    for i in range(0, len(paths), 64):
        x = np.stack([np.load(p)[C:C + PATCH, C:C + PATCH, C:C + PATCH] for p in paths[i:i + 64]])
        x = torch.from_numpy(to_unit(x).astype(np.float32))[:, None].to(device)
        e = model.encoder(x)
        emb.append(e.cpu())
        lg.append(model.head(e).cpu())
    return torch.cat(emb), torch.cat(lg).numpy().ravel()


def ladder_models():
    target = n_weights(Tracker())
    build = {"linear_new": ("new", lambda: MLP(128, 0)),
             "mlp_new": ("new", lambda: MLP(128, matched_width(128, target))),
             "gru_repeat": ("repeat", Tracker), "gru": ("full", Tracker), "gru_reversed": ("reversed", Tracker),
             "mlp_concat": ("full", lambda: MLP(256, matched_width(256, target)))}
    folder = MODEL_DIR / "ablation_models" / SETTING
    out = {}
    for name, (how, make) in build.items():
        nets = []
        for seed in range(SEED, SEED + 5):
            m = make()
            m.load_state_dict(torch.load(folder / f"{name}_s{seed}.pt"))
            nets.append(m)
        out[name] = (how, nets)
    return out


def score_windows(models, x, base):
    """Seed-averaged scores of every ladder model (and the reversed-input probe) on x (n, 2, 128)."""
    out = base.copy()
    for name, (how, nets) in models.items():
        out[name] = np.mean([predict(m, view(x, how)) for m in nets], axis=0)
        if name == "gru":
            out["gru@reversed"] = np.mean([predict(m, view(x, "reversed")) for m in nets], axis=0)
    return out


def main():
    run = RunLog(split="val + extra")
    device = pick_device()
    stage1 = load_stage1(device)
    models = ladder_models()
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")
    emb = np.load(TRACK_DIR / "embeddings.npz")
    win, rows = make_windows(tracks, 2, True)
    val = np.flatnonzero(win.split == "val")
    win, rows = win.iloc[val].reset_index(drop=True), rows[val]
    outputs = []

    # aligned-only and snap 10
    alt = pd.read_csv(TRACK_DIR / "val_extra" / "alt.csv")
    for snap in (0, 10):
        a = alt[alt.snap == snap].set_index(["track_id", "study_yr"])
        files = [[a.loc[(t, y), "file"] if (t, y) in a.index else None
                  for y in tracks.study_yr.values[r]] for t, r in zip(win.track_id, rows)]
        ok = np.array([all(f is not None for f in fs) for fs in files])
        flat = [f for fs, k in zip(files, ok) if k for f in fs]
        e, lg = embed_files(stage1, [TRACK_DIR / f for f in flat], device)
        x = e.reshape(-1, 2, 128)
        base = win.loc[ok, ["track_id", "pid", "label", "anchor_yr"]].reset_index(drop=True)
        base["stage1"] = lg.reshape(-1, 2)[:, -1]
        base["newest_source"] = [a.loc[(t, y), "source"] for t, y in zip(base.track_id, win.loc[ok, "newest_yr"])]
        path = MODEL_DIR / f"ablation_{SETTING}_snap{snap}_val_scores.csv"
        score_windows(models, x, base).to_csv(path, index=False)
        outputs.append(path)
        print(f"snap {snap}: {ok.sum()} of {len(win)} windows ({int(base.label.sum())} cancers)", flush=True)

    # reference: the same frozen models on the ORIGINAL windows (must equal step5_ablation's scores)
    x0 = torch.tensor(emb["centre"])[torch.tensor(rows)]
    ref = score_windows(models, x0, win[["track_id", "pid", "label", "anchor_yr"]].assign(stage1=emb["logit"][rows[:, -1]]))
    orig = pd.read_csv(MODEL_DIR / f"ablation_{SETTING}_val_scores.csv")
    assert np.allclose(ref.set_index("track_id").loc[orig.track_id, "gru"].values, orig.gru.values, atol=1e-5), \
        "saved models do not reproduce the ablation scores"

    # realistic one-year-early
    real = pd.read_csv(TRACK_DIR / "val_extra" / "realistic.csv")
    real["label"] = np.where(real.case == 0, 0, np.where(real.dist_to_cancer_mm <= SNAP_MM, 1, -1))
    usable = real[real.found & real.has_t0.fillna(False).astype(bool) & (real.label >= 0)].reset_index(drop=True)
    flat = [f for r in usable.itertuples() for f in (r.file_t0, r.file_t1)]
    e, lg = embed_files(stage1, [TRACK_DIR / f for f in flat], device)
    base = usable[["pid", "label", "record", "long_dia"]].assign(track_id=[f"{p}_real{k}" for p, k in
                                                                         zip(usable.pid, usable.record)])
    base["stage1"] = lg.reshape(-1, 2)[:, -1]
    path = MODEL_DIR / f"ablation_{SETTING}_realistic_val_scores.csv"
    score_windows(models, e.reshape(-1, 2, 128), base).to_csv(path, index=False)
    outputs.append(path)

    cancers = win[win.label == 1]
    located = set(real.loc[(real.case == 1) & (real.dist_to_cancer_mm <= SNAP_MM), "pid"])
    with_rec = set(real.loc[real.case == 1, "pid"])
    found_any = set(real.loc[(real.case == 1) & real.found, "pid"])
    cov = pd.DataFrame([{"one_year_early_cancer_windows": len(cancers),
                         "cancer_participants": cancers.pid.nunique(),
                         "with_a_T1_nodule_record": len(set(cancers.pid) & with_rec),
                         "blob_found_on_a_T1_record": len(set(cancers.pid) & found_any),
                         "blob_is_the_cancer": len(set(cancers.pid) & located),
                         "realistic_windows": len(usable), "realistic_cancer_windows": int(usable.label.sum()),
                         "case_blobs_left_out": int((real.label == -1).sum()),
                         "control_records": int((real.case == 0).sum()),
                         "control_blobs_found": int(((real.case == 0) & real.found).sum())}])
    cov.to_csv(OUT / "s5_realistic_coverage.csv", index=False)
    outputs.append(OUT / "s5_realistic_coverage.csv")
    print(cov.T, flush=True)

    # size-matched extra controls
    xi = PATCH_DIR / "extra" / "index.csv"
    if xi.exists():
        ex = pd.read_csv(xi)
        ex = ex[ex.kind == "benign"].reset_index(drop=True)
        _, ex["score"] = embed_files(stage1, [PATCH_DIR / "extra" / f for f in ex.file], device)
        m = pd.DataFrame([measure_file(PATCH_DIR / "extra" / f) for f in ex.file])
        ex = pd.concat([ex, m], axis=1)
        path = MODEL_DIR / "step5_extra_controls_scores.csv"
        ex.to_csv(path, index=False)
        outputs.append(path)
        print(f"extra controls: {len(ex)} benign patches from {ex.pid.nunique()} participants", flush=True)
    run.done(outputs, notes="aligned-only, snap 10, realistic one-year-early, extra controls")


if __name__ == "__main__":
    main()
