"""
Step 5 - Grad-CAM on the errors (TESTING.md 5.2, L4 c).

Where does Stage 1 look when it is wrong? Grad-CAM (step3_gradcam.grad_cam, the frozen
stage1_final.pt) on the val patches of s9_errors.csv (missed cancers and the top false
positives at the 90%-sensitivity threshold) and, for comparison, the same number of true
positives (highest-scoring cancers) and true negatives (lowest-scoring benign nodules).

Centre score = share of the heat inside the central 24^3 mm (0.05 if spread evenly), as in
step3_gradcam.py. If false positives have their heat away from the centre, the model fires on
context (chest wall, vessels), not on the nodule.

Reads : checks/step5/s9_errors.csv, models/stage1_val_predictions.csv, patches/
Writes: checks/step5/s5_gradcam_errors.csv (+ .png grid for the eye check)
Run   : python step5_gradcam_errors.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import CHECK_DIR, MODEL_DIR, PATCH
from runlog import RunLog
from step3_evaluate import load_stage1
from step3_gradcam import grad_cam
from step3_model import PatchDataset

OUT = CHECK_DIR / "step5"


def main():
    run = RunLog(split="val")
    err = pd.read_csv(OUT / "s9_errors.csv")
    val = pd.read_csv(MODEL_DIR / "stage1_val_predictions.csv")
    val = val[val.kind != "random"]
    n = int((err.error == "false positive").sum())
    tp = val[val.label == 1].nlargest(n, "score").assign(error="true positive")
    tn = val[val.label == 0].nsmallest(n, "score").assign(error="true negative")
    rows = pd.concat([err[["file", "error", "score"]], tp[["file", "error", "score"]], tn[["file", "error", "score"]]],
                     ignore_index=True)
    ds = PatchDataset.__new__(PatchDataset)
    ds.df, ds.augment, ds.folder = rows.assign(label=0), False, PatchDataset.folder
    model = load_stage1("cpu")
    for p in model.parameters():                      # grad_cam needs gradients w.r.t. the maps only
        p.requires_grad = True
    x = torch.stack([ds[i][0] for i in range(len(rows))])
    cams = torch.cat([grad_cam(model, b) for b in x.split(16)])
    lo, hi = PATCH // 2 - 12, PATCH // 2 + 12
    total = cams.sum(dim=(1, 2, 3)).clamp_min(1e-8)
    rows["centre_score"] = (cams[:, lo:hi, lo:hi, lo:hi].sum(dim=(1, 2, 3)) / total).numpy()
    rows["heat_empty"] = (cams.sum(dim=(1, 2, 3)) == 0).numpy()
    rows.to_csv(OUT / "s5_gradcam_errors.csv", index=False)
    print(rows.groupby("error")["centre_score"].describe()[["count", "50%", "mean"]].round(3))

    groups = ["missed cancer", "false positive", "true positive", "true negative"]
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.5))
    mid = PATCH // 2
    for r, g in enumerate(groups):
        idx = rows.index[rows.error == g][:6]
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(x[i, 0, mid], cmap="gray", vmin=0, vmax=1)
            ax.imshow(cams[i, mid], cmap="jet", alpha=0.35, vmin=0, vmax=1)
            ax.set_title(f"{g}\nlogit {rows.score[i]:+.1f}, centre {rows.centre_score[i]:.2f}", fontsize=7)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "s5_gradcam_errors.png", dpi=90)
    run.done([OUT / "s5_gradcam_errors.csv", OUT / "s5_gradcam_errors.png"], notes="L4c")


if __name__ == "__main__":
    main()
