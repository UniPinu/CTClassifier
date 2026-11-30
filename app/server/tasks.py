"""The app's own job types, run as a subprocess by jobs.py so they can be stopped and logged:

  python -m app.server.tasks registry '{}'
  python -m app.server.tasks eval1    '{"run": "stage1_final"}'
  python -m app.server.tasks gradcam  '{"run": "stage1_final"}'
  python -m app.server.tasks test1    '{}'                         (the frozen model, test split, once)
  python -m app.server.tasks preview  '{"pid": 100158, "yr": 1}'
"""
import json
import shutil
import sys

import numpy as np


def log(*a):
    print(*a, flush=True)


def task_registry(a):
    from . import registry
    registry.build_tables(log)
    registry.build(log)


def task_eval1(a):
    from . import evaluate
    m = evaluate.evaluate_run(a.get("run", "stage1_final"), a.get("split", "val"), log)
    g = m["groups"]
    log(f"Done: AUC all {g['all']['auc']:.3f}, vs benign {g['vs_benign']['auc']:.3f}, "
        f"vs random {g['vs_random']['auc']:.3f}")


def task_gradcam(a):
    from . import evaluate
    runs = a.get("runs") or [a.get("run", "stage1_final")]
    for r in runs:
        evaluate.gradcam_run(r, log)


def task_test1(a):
    """Stage 1 on the test split with the frozen model: the same metrics as the Evaluate tab."""
    from . import evaluate, paths
    log("Stage 1 TEST evaluation with models/stage1_final.pt. This is meant to happen once.")
    df = evaluate.predict_split(str(paths.STAGE1_MODEL), "test", paths.TEST_RESULTS / "stage1_test_predictions.csv")
    m = evaluate.metrics(df, "test", log)
    (paths.TEST_RESULTS / "stage1.json").write_text(json.dumps(m))
    log("Saved app_data/test/stage1.json")


def task_preview(a):
    """Download one series, render mid-slices (+ the nodule slices), delete the DICOM."""
    import logging

    import pandas as pd
    from idc_index import IDCClient
    from PIL import Image

    from step2_patches import download, read_series, to_1mm

    from . import images, paths, registry
    pid, yr = int(a["pid"]), int(a["yr"])
    chosen = registry.chosen_series()
    s = chosen[(chosen["pid"] == pid) & (chosen["study_yr"] == yr)]
    if s.empty:
        raise SystemExit(f"no usable series for {pid} T{yr}")
    uid = s["SeriesInstanceUID"].iloc[0]
    logging.disable(logging.INFO)
    client = IDCClient()
    folder = paths.TMP_DIR / "preview" / uid
    log(f"Downloading {uid} ({s['series_size_MB'].iloc[0]:.0f} MB)")
    try:
        download(client, uid, folder)
        vol, info = read_series(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        log("DICOM deleted")
    vol1 = to_1mm(vol, info["spacing"])
    out = paths.PREVIEWS
    for axis, name in ((0, "axial"), (1, "coronal"), (2, "sagittal")):
        sl = images.take(vol1, axis)
        if axis:
            sl = sl[::-1]
        Image.fromarray(images.gray(sl)).save(out / f"{pid}_T{yr}_{name}.png")
    rec = registry.records()
    rec = rec[(rec["pid"] == pid) & (rec["study_yr"] == yr)]
    for i, r in enumerate(rec.itertuples()):
        z = info["number_to_z"].get(int(r.sct_slice_num))
        if z is None:
            continue
        Image.fromarray(images.gray(vol[z])).save(out / f"{pid}_T{yr}_nodule{i}_slice{int(r.sct_slice_num)}.png")
    log(f"Saved previews for {pid} T{yr}: volume {vol1.shape} mm")


if __name__ == "__main__":
    name, args = sys.argv[1], json.loads(sys.argv[2] if len(sys.argv) > 2 else "{}")
    np.seterr(all="ignore")
    globals()[f"task_{name}"](args)
