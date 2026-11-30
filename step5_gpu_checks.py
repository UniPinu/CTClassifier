"""
Step 5 - Two leakage checks that need the frozen Stage 1 model (TESTING.md 5.2).

L4 (b) Occlusion: does Stage 1 look at the lesion, or at what is around it?
       "occluded": a sphere of radius 8 mm at the centre is replaced by -850 HU (aerated lung)
       "centre only": everything further than 12 mm from the centre is replaced by -850 HU
       Pass: cancer scores drop sharply when the centre is removed; the AUC holds with the
       centre only.
L5 (a) Acquisition: can the scan (case scan vs control scan) be read from RANDOM-LUNG patches,
       where there is no lesion? The 128-number embeddings of train and val random-lung
       patches are saved here; step5_checks.py fits a linear probe on train, scores val.

Reads : models/stage1_final.pt, patches/
Writes: models/step5_occlusion_val.csv, models/step5_random_embeddings.npz
Run   : python step5_gpu_checks.py
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import COHORT_DIR, MODEL_DIR, PATCH, PATCH_DIR, SEED, STORE
from runlog import RunLog
from step3_evaluate import load_stage1
from step3_model import PatchDataset, pick_device, to_unit

C = (STORE - PATCH) // 2
_z, _y, _x = np.mgrid[:PATCH, :PATCH, :PATCH] - (PATCH // 2 - 0.5)
DIST = np.sqrt(_z ** 2 + _y ** 2 + _x ** 2)        # mm from the centre of the 64^3 view
LUNG_HU = -850


class Edited(PatchDataset):
    """Centre crop of a patch (as in evaluation) with an optional edit, applied in HU."""
    def __init__(self, df, edit=None):
        self.df, self.edit, self.augment = df.reset_index(drop=True), edit, False

    def __getitem__(self, i):
        row = self.df.iloc[i]
        hu = np.load(PATCH_DIR / row.file)[C:C + PATCH, C:C + PATCH, C:C + PATCH].astype(np.float32)
        if self.edit == "occluded":
            hu[DIST <= 8] = LUNG_HU
        elif self.edit == "centre_only":
            hu[DIST > 12] = LUNG_HU
        x = torch.from_numpy(to_unit(hu).astype(np.float32)).unsqueeze(0)
        return x, torch.tensor([float(row.label)])


@torch.no_grad()
def run(model, ds, device):
    emb, logit = [], []
    for x, _ in DataLoader(ds, batch_size=64, num_workers=4):
        e = model.encoder(x.to(device))
        emb.append(e.cpu())
        logit.append(model.head(e).cpu())
    return torch.cat(emb).numpy(), torch.cat(logit).numpy().ravel()


def main():
    log = RunLog(split="train+val", seeds=str(SEED))
    torch.manual_seed(SEED)
    device = pick_device()
    model = load_stage1(device)
    index = pd.read_csv(PATCH_DIR / "index.csv")

    # L4 (b): val cancer and benign patches, three versions each
    val = index[(index["split"] == "val") & (index["kind"] != "random")].reset_index(drop=True)
    out = val[["file", "pid", "study_yr", "kind", "label"]].copy()
    for edit in (None, "occluded", "centre_only"):
        out[f"score_{edit or 'original'}"] = run(model, Edited(val, edit), device)[1]
    occl = MODEL_DIR / "step5_occlusion_val.csv"
    out.to_csv(occl, index=False)

    # L5 (a): random-lung patches of train and val, labelled by the scan they come from
    rnd = index[(index["kind"] == "random") & index["split"].isin(["train", "val"])].reset_index(drop=True)
    case = pd.read_csv(COHORT_DIR / "patients.csv").set_index("pid")["label"]
    emb, logit = run(model, Edited(rnd), device)
    path = MODEL_DIR / "step5_random_embeddings.npz"
    np.savez(path, files=rnd["file"].to_numpy(dtype=str), pid=rnd["pid"].to_numpy(),
             split=rnd["split"].to_numpy(dtype=str), case_scan=rnd["pid"].map(case).to_numpy(),
             emb=emb, logit=logit)
    # Stage 1 scores of the TRAIN cancer and benign patches: the "size + score" regression of
    # TESTING.md 6.3 is fitted on train (these scores are memorised; step5_checks.py says so)
    tr = index[(index["split"] == "train") & (index["kind"] != "random")].reset_index(drop=True)
    train_scores = MODEL_DIR / "step5_stage1_train_scores.csv"
    tr[["file", "pid", "study_yr", "kind", "label"]].assign(score=run(model, Edited(tr), device)[1]) \
        .to_csv(train_scores, index=False)
    print(f"Saved {occl.name} ({len(out)} patches), {path.name} ({len(rnd)} random-lung patches) "
          f"and {train_scores.name} ({len(tr)} patches)")
    log.done([occl, path, train_scores], notes="L4b occlusion, L5a random-lung embeddings, train scores")


if __name__ == "__main__":
    main()
