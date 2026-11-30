"""
Step 5 - Measure lesion size the SAME way for every cube (TESTING.md section 6.2).

`size_mm` in patches/index.csv is the radiologists' box for cancers but the found blob for benign
nodules, so it cannot be compared between the classes. Here every cube (patches/ and tracks/)
gets one measurement, from the image only, in its central 64^3 (what the CNN sees):

  1. threshold > -400 HU (solid) and, separately, > -600 HU (also part-solid)
  2. binary opening with a ball of radius 1 mm (cuts thin vessels, like find_nodule)
  3. the connected component containing the centre voxel, or else the nearest one within 6 mm
     of it; none -> size 0 (no visible lesion at the centre)
  4. diam_long  longest extent in mm (bounding box, as find_nodule)
     volume_ml  voxel count / 1000 (1 voxel = 1 mm^3)
     diam_equiv (6 V / pi)^(1/3), the diameter of a sphere with the same volume
     border     the component touches the edge of the 64^3 view (merged with the chest wall or
                a vessel tree: the size is then a lower bound of "how much tissue", not a nodule)

Reads : patches/index.csv, tracks/tracks.csv and their .npy cubes
Writes: checks/sizes.csv  (file, folder, kind, label, and the measures at both thresholds)
        checks/step5/size_check_<kind>.png   20 random cubes per kind with the measured outline
Run   : python step5_size.py               (8 processes)
"""
import argparse
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from config import CHECK_DIR, PATCH, PATCH_DIR, STORE, TRACK_DIR
from runlog import RunLog

THRESHOLDS = (-400, -600)
NEAR_MM = 6
C = (STORE - PATCH) // 2                       # the centre crop the CNN sees: cube[4:68] per axis
MID = PATCH // 2
BALL1 = ndimage.generate_binary_structure(3, 1)   # ball of radius 1 voxel = 1 mm


def touches_border(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
                or mask[:, :, 0].any() or mask[:, :, -1].any())


def lesion_mask(view, threshold):
    """(mask, split) of the lesion component in a 64^3 HU view.

    Steps 1-3 of TESTING.md 6.2. Addition (a deviation): if the centre component touches the
    edge of the view, the lesion is attached to the chest wall, the mediastinum or a vessel tree
    and would measure 64 mm. It is then split by a watershed on the distance transform (the
    usual way to separate touching blobs) and the piece at the centre is kept (split = True)."""
    solid = ndimage.binary_opening(view > threshold, structure=BALL1)
    mask = centre_component(solid)
    if not touches_border(mask):
        return mask, False
    dist = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=3, labels=mask.astype(int), exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    pieces = watershed(-dist, markers, mask=mask)
    return centre_component(pieces > 0, labels=pieces), True


def centre_component(solid, labels=None):
    """The connected component (or watershed piece) at the centre voxel, or else the nearest
    one within NEAR_MM of it; empty if there is none."""
    labels, n = ndimage.label(solid) if labels is None else (labels, int(labels.max()))
    if n == 0:
        return np.zeros_like(solid)
    at_centre = labels[MID, MID, MID]
    if at_centre == 0:                          # nearest component within NEAR_MM of the centre
        lo, hi = MID - NEAR_MM, MID + NEAR_MM + 1
        near = labels[lo:hi, lo:hi, lo:hi]
        zz, yy, xx = np.nonzero(near)
        if len(zz) == 0:
            return np.zeros_like(solid)
        d = np.sqrt((zz - NEAR_MM) ** 2 + (yy - NEAR_MM) ** 2 + (xx - NEAR_MM) ** 2)
        if d.min() > NEAR_MM:
            return np.zeros_like(solid)
        at_centre = near[zz[d.argmin()], yy[d.argmin()], xx[d.argmin()]]
    return labels == at_centre


def measure(mask, split):
    if not mask.any():
        return {"diam_long": 0.0, "volume_ml": 0.0, "diam_equiv": 0.0, "border": False, "split": split}
    box = ndimage.find_objects(mask.astype(np.int8))[0]
    volume = float(mask.sum())                  # mm^3
    return {"diam_long": float(max(s.stop - s.start for s in box)),
            "volume_ml": volume / 1000,
            "diam_equiv": float((6 * volume / np.pi) ** (1 / 3)),
            "border": touches_border(mask), "split": split}


def measure_file(path):
    view = np.load(path)[C:C + PATCH, C:C + PATCH, C:C + PATCH]
    out = {}
    for t in THRESHOLDS:
        for key, value in measure(*lesion_mask(view, t)).items():
            out[f"{key}_{-t}"] = value
    return out


def check_grid(df, kind, path, n=20, seed=0):
    """Middle axial slice of n random cubes of one kind, with the -400 HU lesion outline."""
    rows = df[df["kind"] == kind].sample(min(n, (df["kind"] == kind).sum()), random_state=seed)
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
    for ax, row in zip(axes.ravel(), rows.itertuples()):
        folder = PATCH_DIR if row.folder == "patches" else TRACK_DIR
        view = np.load(folder / row.file)[C:C + PATCH, C:C + PATCH, C:C + PATCH]
        mask = lesion_mask(view, -400)[0]
        ax.imshow(view[MID], cmap="gray", vmin=-1000, vmax=400)
        if mask[MID].any():
            ax.contour(mask[MID], levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"{row.diam_equiv_400:.1f} mm eq. / {row.diam_long_400:.0f} long"
                     + (" B" if row.border_400 else ""), fontsize=7)
        ax.axis("off")
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    rows[["file", "folder", "kind", "diam_equiv_400", "diam_long_400", "border_400"]].to_csv(
        path.with_suffix(".csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run = RunLog(split="all")

    patches = pd.read_csv(PATCH_DIR / "index.csv")[["file", "pid", "study_yr", "kind", "label", "split"]]
    tracks = pd.read_csv(TRACK_DIR / "tracks.csv")[["file", "pid", "study_yr", "label", "split"]]
    tracks["kind"] = np.where(tracks["label"] == 1, "cancer", "benign")
    df = pd.concat([patches.assign(folder="patches"), tracks.assign(folder="tracks")], ignore_index=True)
    paths = [(PATCH_DIR if f == "patches" else TRACK_DIR) / name for name, f in zip(df["file"], df["folder"])]
    print(f"Measuring {len(df)} cubes with {args.workers} processes ...", flush=True)
    with Pool(args.workers) as pool:
        measures = pool.map(measure_file, paths, chunksize=64)
    df = pd.concat([df, pd.DataFrame(measures)], axis=1)
    out = CHECK_DIR / "sizes.csv"
    df.to_csv(out, index=False)

    print("\nUniform size (diam_equiv at -400 HU, mm) of the step 2 patches, median [p10, p90]:")
    for kind, g in df[df["folder"] == "patches"].groupby("kind"):
        q = g["diam_equiv_400"].quantile([0.1, 0.5, 0.9]).values
        print(f"  {kind:7s} {q[1]:5.1f} [{q[0]:.1f}, {q[2]:.1f}]   size 0: {(g['diam_equiv_400'] == 0).mean():.0%}"
              f"   touches the border: {g['border_400'].mean():.0%}")
    grids = []
    (CHECK_DIR / "step5").mkdir(parents=True, exist_ok=True)
    for kind in ("cancer", "benign", "random"):
        path = CHECK_DIR / "step5" / f"size_check_{kind}.png"
        check_grid(df[df["folder"] == "patches"], kind, path)
        grids.append(path)
    run.done([out, *grids], notes=f"{len(df)} cubes")
    print(f"\nSaved {out} and the eye-check grids in {CHECK_DIR / 'step5'}")


if __name__ == "__main__":
    main()
