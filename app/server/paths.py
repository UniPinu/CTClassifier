"""Every path the app uses, built from the pipeline's config.py.

P5_ROOT (optional) points the server at another project folder, e.g. a synthetic one for
offline development. It is applied to the in-process config module before any pipeline module
is imported, so `from config import PATCH_DIR` in step*.py sees the same folder.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # p5/
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import config  # noqa: E402

if os.environ.get("P5_ROOT"):
    _root = Path(os.environ["P5_ROOT"]).resolve()
    for name in ("ANNOTATIONS", "COHORT_DIR", "PATCH_DIR", "TMP_DIR", "CHECK_DIR", "MODEL_DIR",
                 "TRACK_DIR", "STAGE1_MODEL"):
        setattr(config, name, _root / getattr(config, name).relative_to(config.ROOT))
    config.ROOT = _root

ROOT: Path = config.ROOT
COHORT_DIR: Path = config.COHORT_DIR
PATCH_DIR: Path = config.PATCH_DIR
TRACK_DIR: Path = config.TRACK_DIR
MODEL_DIR: Path = config.MODEL_DIR
CHECK_DIR: Path = config.CHECK_DIR
TMP_DIR: Path = config.TMP_DIR
STAGE1_MODEL: Path = config.STAGE1_MODEL
ANNOTATIONS: Path = config.ANNOTATIONS
MAX_GB: float = config.MAX_GB

APP_DATA = ROOT / "app_data"
RUNS = ROOT / "runs"
LEGACY_RUNS = ROOT / "dashboard" / "runs"           # Stage 1 runs made by the old dashboard
WEB_DIST = REPO / "app" / "web" / "dist"

REGISTRY = APP_DATA / "registry.parquet"
TABLES = APP_DATA / "tables"                        # cached clinical tables + series list
PREVIEWS = APP_DATA / "previews"
EYECHECK = APP_DATA / "eyecheck"
STAGE1_EVAL = APP_DATA / "stage1"                    # per-run predictions, metrics, Grad-CAM
GRADCAM_PATCHES = APP_DATA / "gradcam_patches.json"
TEST_LOCKS = APP_DATA / "test_locks.json"
TEST_RESULTS = APP_DATA / "test"

for d in (APP_DATA, RUNS, TABLES, PREVIEWS, EYECHECK, STAGE1_EVAL, TEST_RESULTS):
    d.mkdir(parents=True, exist_ok=True)
