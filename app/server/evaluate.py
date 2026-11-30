"""Stage 1 evaluation service: run catalogue, predictions, AUC + bootstrap CI, ROC, breakdown, Grad-CAM.

Runs come from three places, all read-only except app_data/stage1/<run>/ where results are cached:
  stage1_final                 models/stage1_final.pt + models/stage1_final_log.csv
  legacy-<yyyymmdd_hhmmss>     dashboard/runs/<id>/ (the old dashboard's retrains)
  <yyyymmdd-hhmmss>-train1     runs/<id>/ (training jobs started by this app)
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from . import paths
from .registry import clean

KINDS = ["cancer", "benign", "random"]
MID = 36


# ---------- 1. The run catalogue ---------------------------------------------------------------

def _read_json(f):
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except ValueError:
        return None


def list_runs() -> list[dict]:
    runs = []
    if paths.STAGE1_MODEL.exists():
        log = paths.MODEL_DIR / "stage1_final_log.csv"
        curve = pd.read_csv(log) if log.exists() else None
        runs.append({"id": "stage1_final", "source": "frozen", "weights": str(paths.STAGE1_MODEL),
                     "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(paths.STAGE1_MODEL.stat().st_mtime)),
                     "epochs": len(curve) if curve is not None else None,
                     "best_val_auc": float(curve["val_auc"].max()) if curve is not None else None,
                     "last10": float(curve["val_auc"].tail(10).mean()) if curve is not None else None,
                     "n_train": 7562, "n_train_cancer": 704, "status": "done"})
    for h in _read_json(paths.LEGACY_RUNS / "history.json") or []:
        d = paths.LEGACY_RUNS / h["run"]
        res = _read_json(d / "result.json") or {}
        curve = res.get("curve", [])
        aucs = [c["val_auc"] for c in curve]
        runs.append({"id": f"legacy-{h['run']}", "source": "dashboard", "weights": str(d / "best.pt"),
                     "date": h.get("finished"), "epochs": len(curve) or h.get("epochs"),
                     "n_train": h.get("n_train"), "n_train_cancer": h.get("n_train_cancer"),
                     "scans_done": h.get("scans_done"), "best_val_auc": h.get("best_val_auc"),
                     "last10": float(np.mean(aucs[-10:])) if aucs else None, "minutes": h.get("minutes"),
                     "centre": h.get("centre"), "status": "done"})
    for d in sorted(paths.RUNS.glob("*-train1")):
        meta = _read_json(d / "meta.json") or {}
        log = d / "log.csv"
        curve = pd.read_csv(log) if log.exists() else None
        m = meta.get("metrics", {})
        runs.append({"id": d.name, "source": "app", "weights": str(d / "best.pt"),
                     "date": meta.get("start"), "status": meta.get("status"), "env": meta.get("env", {}),
                     "epochs": len(curve) if curve is not None else m.get("epoch"),
                     "n_train": m.get("n_train"), "n_train_cancer": m.get("n_train_cancer"),
                     "best_val_auc": float(curve["val_auc"].max()) if curve is not None and len(curve) else
                     m.get("best_val_auc"),
                     "last10": float(curve["val_auc"].tail(10).mean()) if curve is not None and len(curve) else None,
                     "minutes": round((meta["end_ts"] - meta["start_ts"]) / 60, 1) if meta.get("end_ts") else None})
    for r in runs:
        r["has_weights"] = (paths.ROOT / r["weights"]).exists() if r.get("weights") else False
        r["has_metrics"] = (paths.STAGE1_EVAL / r["id"] / "val_metrics.json").exists()
        r["has_gradcam"] = (paths.STAGE1_EVAL / r["id"] / "gradcam.json").exists()
    return clean(runs)


def find_run(run_id) -> dict | None:
    return next((r for r in list_runs() if r["id"] == run_id), None)


def run_curve(run_id) -> list[dict]:
    if run_id == "stage1_final":
        f = paths.MODEL_DIR / "stage1_final_log.csv"
        return clean(pd.read_csv(f).to_dict("records")) if f.exists() else []
    if run_id.startswith("legacy-"):
        d = paths.LEGACY_RUNS / run_id[7:]
        res = _read_json(d / "result.json") or _read_json(d / "curve.json") or {}
        return clean(res.get("curve", []))
    d = paths.RUNS / run_id
    meta = _read_json(d / "meta.json") or {}
    if (d / "log.csv").exists():
        return clean(pd.read_csv(d / "log.csv").to_dict("records"))
    return clean(meta.get("curve", []))      # live: parsed from the job's output


# ---------- 2. Predictions and metrics ----------------------------------------------------------

def predict_split(weights, split, cache=None) -> pd.DataFrame:
    """file, pid, kind, label, size_mm, study_yr, prob (+ logit, centre_hu). Cached as CSV."""
    if cache is not None and cache.exists():
        return pd.read_csv(cache)
    import torch
    from torch.utils.data import DataLoader

    from step3_model import PatchCNN, PatchDataset, pick_device
    device = pick_device()
    model = PatchCNN().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    ds = PatchDataset(split, augment=False)
    ds.df = ds.df[ds.df["file"].map(lambda f: (paths.PATCH_DIR / f).exists())].reset_index(drop=True)
    with torch.no_grad():
        logits = [model(x.to(device)).cpu() for x, _ in DataLoader(ds, batch_size=64, num_workers=0)]
    logit = torch.cat(logits).numpy().ravel()
    df = ds.df[["file", "pid", "kind", "label", "size_mm", "study_yr"]].assign(
        logit=logit, prob=1 / (1 + np.exp(-logit)))
    df["centre_hu"] = [np.load(paths.PATCH_DIR / f)[MID - 2:MID + 2, MID - 2:MID + 2, MID - 2:MID + 2].mean()
                       for f in df["file"]]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def auc_ci(df, n=None, col="prob"):
    from config import N_BOOTSTRAP
    from step3_evaluate import bootstrap
    if df["label"].nunique() < 2:
        return None, None, None
    lo, hi = bootstrap(df, lambda d: roc_auc_score(d["label"], d[col]), n=n or N_BOOTSTRAP)
    return float(roc_auc_score(df["label"], df[col])), float(lo), float(hi)


def specificity_at(y, score, sens=0.9):
    from step3_evaluate import spec_at_sens
    return spec_at_sens(y, score, sens)


def roc_points(df, col="prob", n=200):
    if df["label"].nunique() < 2:
        return []
    fpr, tpr, _ = roc_curve(df["label"], df[col])
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).round().astype(int))
    return [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in keep]


def groups(df) -> dict:
    cancer, benign, rnd = (df[df["kind"] == k] for k in KINDS)
    newest = cancer.groupby("pid")["study_yr"].max()
    precursor = cancer["study_yr"] < cancer["pid"].map(newest)
    solid = cancer["centre_hu"] > -400
    return {
        "all": df, "vs_benign": pd.concat([cancer, benign]), "vs_random": pd.concat([cancer, rnd]),
        "newest_vs_benign": pd.concat([cancer[~precursor], benign]),
        "precursor_vs_benign": pd.concat([cancer[precursor], benign]),
        "solid_vs_benign": pd.concat([cancer[solid], benign]),
        "subsolid_vs_benign": pd.concat([cancer[~solid], benign]),
    }


def last10_mean(log_csv) -> float | None:
    if not log_csv.exists():
        return None
    return float(pd.read_csv(log_csv)["val_auc"].tail(10).mean())


def metrics(df, split, log=print) -> dict:
    out = {"split": split, "n": len(df), "n_cancer": int(df["label"].sum()), "groups": {}, "roc": {}, "hist": {}}
    for name, g in groups(df).items():
        auc, lo, hi = auc_ci(g)
        out["groups"][name] = {"n": len(g), "n_cancer": int(g["label"].sum()), "auc": auc, "lo": lo, "hi": hi,
                               "spec90": specificity_at(g["label"], g["prob"]) if auc is not None else None}
        log(f"{name:20s} AUC {auc if auc is None else round(auc, 3)} [{lo and round(lo, 3)}, {hi and round(hi, 3)}]")
        if name in ("all", "vs_benign", "vs_random"):
            out["roc"][name] = roc_points(g)
    bins = np.linspace(0, 1, 21)
    for k in KINDS:
        s = df.loc[df["kind"] == k, "prob"]
        out["hist"][k] = np.histogram(s, bins=bins)[0].tolist()
    out["bins"] = bins.tolist()
    return clean(out)


def evaluate_run(run_id, split="val", log=print) -> dict:
    run = find_run(run_id)
    if run is None:
        raise ValueError(f"unknown run {run_id}")
    folder = paths.STAGE1_EVAL / run_id
    cache = folder / f"{split}_predictions.csv"
    if run_id == "stage1_final" and split == "val" and not cache.exists():
        ref = paths.MODEL_DIR / "stage1_val_predictions.csv"     # step3_evaluate.py already scored it
        if ref.exists():
            d = pd.read_csv(ref)
            d = d[["file", "pid", "kind", "label", "size_mm", "study_yr", "centre_hu"]].assign(
                logit=d["score"], prob=1 / (1 + np.exp(-d["score"])))
            folder.mkdir(parents=True, exist_ok=True)
            d.to_csv(cache, index=False)
    log(f"Predicting {split} with {run['weights']}")
    df = predict_split(run["weights"], split, cache)
    log(f"{len(df)} patches, {int(df['label'].sum())} cancer. Bootstrapping CIs ...")
    m = metrics(df, split, log)
    m["run"] = run_id
    m["last10"] = run.get("last10")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{split}_metrics.json").write_text(json.dumps(m))
    return m


def load_metrics(run_id, split="val"):
    return _read_json(paths.STAGE1_EVAL / run_id / f"{split}_metrics.json")


# ---------- 3. Grad-CAM on a fixed set of 16 validation cancers ---------------------------------

def gradcam_files() -> list[str]:
    if paths.GRADCAM_PATCHES.exists():
        return json.loads(paths.GRADCAM_PATCHES.read_text())
    index = pd.read_csv(paths.PATCH_DIR / "index.csv")
    c = index[(index["split"] == "val") & (index["kind"] == "cancer")]
    c = c[c["file"].map(lambda f: (paths.PATCH_DIR / f).exists())]
    files = c.sample(min(16, len(c)), random_state=0)["file"].tolist()
    paths.GRADCAM_PATCHES.write_text(json.dumps(files))
    return files


def gradcam_run(run_id, log=print) -> dict:
    import torch

    from config import PATCH
    from step3_gradcam import grad_cam
    from step3_model import PatchCNN, to_unit

    from .images import overlay_png
    run = find_run(run_id)
    model = PatchCNN()
    model.load_state_dict(torch.load(run["weights"], map_location="cpu"))
    model.eval()
    files = gradcam_files()
    c = (72 - PATCH) // 2
    cubes = [np.load(paths.PATCH_DIR / f)[c:c + PATCH, c:c + PATCH, c:c + PATCH] for f in files]
    x = torch.stack([torch.from_numpy(to_unit(cb).astype(np.float32))[None] for cb in cubes])
    cam = grad_cam(model, x)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).ravel().numpy()
    lo, hi = PATCH // 2 - 12, PATCH // 2 + 12
    total = cam.sum(dim=(1, 2, 3))
    centre = (cam[:, lo:hi, lo:hi, lo:hi].sum(dim=(1, 2, 3)) / (total + 1e-8)).numpy()
    folder = paths.STAGE1_EVAL / run_id / "gradcam"
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, f in enumerate(files):
        (folder / f"{i}.png").write_bytes(overlay_png(cubes[i][PATCH // 2], cam[i, PATCH // 2].numpy(), size=160,
                                                      cross=True))
        tiles.append({"i": i, "file": f, "score": float(prob[i]), "centre": float(centre[i])})
    out = {"run": run_id, "tiles": tiles, "centre_mean": float(np.mean(centre))}
    (paths.STAGE1_EVAL / run_id / "gradcam.json").write_text(json.dumps(out))
    log(f"Grad-CAM for {run_id}: centre score {out['centre_mean']:.2f} on {len(files)} cancers")
    return out


def load_gradcam(run_id):
    return _read_json(paths.STAGE1_EVAL / run_id / "gradcam.json")
