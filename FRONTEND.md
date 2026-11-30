# FRONTEND.md: P5 Pipeline Studio

A local web app that wraps the whole pipeline in `CONTEXT.md`. You can browse every NLST patient, prepare data and train Stage 1 and Stage 2, and **watch the full pipeline run on one test patient**, live, box by box.

This document is written for Claude Code. It assumes everything in `CONTEXT.md` exists: steps 1–4c, their output folders, and `models/stage1_final.pt`. Build it in the order given in section 12. Every section ends with something checkable.

---

## 0. Goals and non-goals

**Goals**

1. **Patients:** a table of all NLST CT patients, filtered by default to those **valid for the model**, with a rich detail view per patient.
2. **Stage 1:** prepare data (steps 1–2), train, monitor, evaluate and inspect Stage 1.
3. **Stage 2:** build tracks (4a), embed (4b), train and compare the tracker (4c).
4. **Run & Test:** pick a patient and run the entire pipeline on them. The **flow diagram fills in live**, from the first download to the final score and the true outcome. The page also hosts the one-time **test-set evaluation**.

**Non-goals**

- No changes to pipeline logic. The only pipeline edit allowed is the config override block in 3.3.
- Not multi-user, no authentication. The app binds to `127.0.0.1` on the school PC.
- No new ML. The app only runs and reads what the pipeline already does.

---

## 1. Stack, and why

| Layer         | Choice                                                              | Why                                                                                                                                                      |
| ------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend       | **FastAPI** (Python 3.11+) + **uvicorn**                            | Same Python environment as the pipeline: it can `import step2_patches`, `step3_model`, `step4_sequences` directly and launch the scripts as subprocesses |
| Live updates  | **Server-Sent Events (SSE)**                                        | One-way server → browser streams (job logs, epoch updates, pipeline-run events). Simpler than WebSockets, works through `fetch`/`EventSource`            |
| Frontend      | **React + TypeScript + Vite**                                       | Fast dev loop, typed API contracts                                                                                                                       |
| UI kit        | **shadcn/ui** + **Tailwind CSS**                                    | Clean, consistent components (cards, tables, tabs, sheets, dialogs) the group already knows                                                              |
| Tables        | **TanStack Table** + **TanStack Virtual**                           | 26,254 patients, sorted, filtered and virtualised client-side                                                                                            |
| Data fetching | **TanStack Query**                                                  | caching, refetch on job completion                                                                                                                       |
| Charts        | **shadcn charts (Recharts)**                                        | loss / AUC curves, ROC, histograms, bar charts with CIs                                                                                                  |
| Flow diagram  | **React Flow (`@xyflow/react`)**                                    | custom nodes with live values, animated edges, pan and zoom                                                                                              |
| Images        | **Pillow + NumPy** on the server, PNG over HTTP or base64 in events | patch slices, Grad-CAM overlays, track montages                                                                                                          |
| Storage       | plain files (CSV, Parquet, JSON) under `app_data/` and `runs/`      | no database; matches the pipeline's "plain files" philosophy                                                                                             |

New Python dependencies: `fastapi`, `uvicorn[standard]`, `pillow`, `pyarrow` (already present), `sse-starlette`.

---

## 2. Folder layout

```
p5/                              pipeline (from CONTEXT.md)
├── config.py                    + override block (3.3)
├── step1_cohort.py ... step4_tracker.py
├── cohort/  patches/  tracks/  models/  checks/
├── app/
│   ├── server/
│   │   ├── main.py              FastAPI app, routers, static files
│   │   ├── paths.py             project root, app_data, runs (Path objects)
│   │   ├── registry.py          builds + loads the patient registry (section 4)
│   │   ├── patient.py           per-patient detail assembly (section 5.3)
│   │   ├── jobs.py              job runner: lanes, subprocesses, log parsing (section 6)
│   │   ├── evaluate.py          metrics: AUC + bootstrap CI, ROC, spec@90 (section 7)
│   │   ├── engine.py            single-patient pipeline run, yields events (section 9)
│   │   ├── images.py            numpy -> PNG: slice, overlay, montage, strip
│   │   └── schemas.py           pydantic models for every response/event
│   └── web/                     Vite + React + TS + Tailwind + shadcn
│       └── src/
│           ├── main.tsx, App.tsx            router + layout
│           ├── lib/api.ts, lib/sse.ts, lib/types.ts, lib/colors.ts
│           ├── pages/Overview.tsx, Patients.tsx, PatientDetail.tsx,
│           │        Stage1.tsx, Stage2.tsx, Run.tsx
│           └── components/
│               ├── layout/  (Sidebar, TopBar, JobDock)
│               ├── charts/  (CurveChart, RocChart, CiBars, Histogram, EmbeddingScatter)
│               ├── patients/ (PatientTable, Filters, PatientHeader, Timeline, NoduleTable)
│               ├── images/  (PatchTile, PatchGrid, EyeCheckGrid, TrackStrip, ImageZoom)
│               ├── jobs/    (JobCard, LogView, RunHistoryTable)
│               └── flow/    (PipelineFlow, nodes/*, NodeInspector, EventLog)
├── app_data/                    generated by the app (registry, previews, eye-check marks, locks)
└── runs/                        one folder per job: log.txt, meta.json, artifacts
```

The server adds the project root to `sys.path` so it can import pipeline modules. Every path is built with `pathlib` from `paths.py`; nothing is hard-coded, and everything works on Windows.

---

## 3. Running the app

### 3.1 Development

```bash
# terminal 1 (project root, venv active)
uvicorn app.server.main:app --host 127.0.0.1 --port 8000 --reload
# terminal 2
cd app/web && npm install && npm run dev        # Vite on :5173, proxies /api -> :8000
```

### 3.2 Production (one process)

```bash
cd app/web && npm run build                      # -> app/web/dist
uvicorn app.server.main:app --host 127.0.0.1 --port 8000
```

FastAPI serves `app/web/dist` at `/`, with an SPA fallback to `index.html`.

### 3.3 The only pipeline change: config overrides

Append to the end of `config.py`, so jobs can override training settings per run without anyone editing the file:

```python
# ---------- per-run overrides (set by the app's job runner) ----------
import os
EPOCHS = int(os.environ.get("P5_EPOCHS", EPOCHS))
LEARNING_RATE = float(os.environ.get("P5_LEARNING_RATE", LEARNING_RATE))
BATCH_SIZE = int(os.environ.get("P5_BATCH_SIZE", BATCH_SIZE))
SEED = int(os.environ.get("P5_SEED", SEED))
TRACKER_EPOCHS = int(os.environ.get("P5_TRACKER_EPOCHS", TRACKER_EPOCHS))
```

✅ **Check:** `python -c "import config; print(config.EPOCHS)"` prints the file value, and with `P5_EPOCHS=5` it prints 5.

---

## 4. The patient registry

One table with one row per NLST CT patient (26,254), built once by `registry.py` and rebuilt by a button or after any data step. Stored as `app_data/registry.parquet`.

### 4.1 Sources

| Source                                              | Used for                                                                                                                                           |
| --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| IDC index (`idc-index`): CT series with `ct_index`  | screenings per patient, usable series per screening (same filters as step 1: no localizer, ≥ 50 slices, not JPEG), thickness, kernel, manufacturer |
| IDC index: `analysis_result_id == "nlst_sybil"`     | which screenings have radiologist boxes                                                                                                            |
| `nlst_prsn`, `nlst_ctab`, `nlst_ctabc`, `nlst_canc` | outcome, nodule records, growth flags, cancer details                                                                                              |
| `cohort/patients.csv`, `cohort/scans.csv`           | cohort role, split, chosen series                                                                                                                  |
| `patches/index.csv`                                 | patches extracted (step 2)                                                                                                                         |
| `tracks/tracks.csv`                                 | tracks built (step 4a)                                                                                                                             |
| `models/*predictions*.csv` (if present)             | latest model scores per patient                                                                                                                    |

### 4.2 Columns

| Column                  | Type | Definition                                                                     |
| ----------------------- | ---- | ------------------------------------------------------------------------------ |
| `pid`                   | int  | NLST participant id                                                            |
| `n_screens`             | int  | screenings with a usable series                                                |
| `years`                 | str  | e.g. `T0 T1 T2`                                                                |
| `cancer`                | bool | `can_scr > 0` (confirmed lung cancer)                                          |
| `dx_year`, `dx_days`    | int? | diagnosis year (`cancyr`) and day (`candx_days`)                               |
| `sybil_years`           | str  | screenings with radiologist boxes, e.g. `T1 T2`                                |
| `n_records`             | int  | `nlst_ctab` rows with `sct_ab_desc == 51`, a valid slice and a diameter        |
| `record_years`          | str  | screenings with such a record                                                  |
| `cohort_role`           | enum | `case` / `control` / `—`                                                       |
| `split`                 | enum | `train` / `val` / `test` / `—`                                                 |
| `n_patches`, `n_tracks` | int  | from step 2 / step 4a                                                          |
| `anchor_year`           | int? | newest screening with a locatable lesion (box or record)                       |
| **`stage1_valid`**      | bool | `n_screens ≥ 1` **and** (a Sybil box **or** a valid nodule record)             |
| **`stage2_valid`**      | bool | `stage1_valid` **and** ≥ 2 usable screenings up to and including `anchor_year` |
| `seen_in_training`      | bool | `split == "train"`: model scores on this patient are optimistic                |

"Valid to use on the model" means `stage1_valid` for single-scan scoring and `stage2_valid` for the full pipeline. The Patients page defaults to **`stage2_valid`**.

✅ **Check:** total = 26,254; cases with ≥ 2 screenings up to the newest box ≈ 315; every cohort patient appears with the right split.

---

## 5. Pages

Global layout: a **left sidebar** (Overview, Patients, Stage 1, Stage 2, Run & Test), a **top bar** (project name, disk gauge "x / 50 GB", light/dark toggle), and a **Job dock** pinned bottom-right. The dock shows running jobs as small cards with progress, and expands to a live log.

```
┌──────────┬───────────────────────────────────────────────────────────────┐
│ P5 Studio│  Overview                               Disk ▓▓▓░░░ 14/50 GB ◐ │
│          ├───────────────────────────────────────────────────────────────┤
│ Overview │  [Step 1 ✓] [Step 2 ✓] [Stage 1 ✓] [4a ⏳] [4b ·] [4c ·]      │
│ Patients │  ┌─ Stage 1 ─────────┐ ┌─ Stage 2 ─────────┐ ┌─ Data ───────┐ │
│ Stage 1  │  │ val AUC vs benign │ │ best Δ tracker−S1 │ │ 26,254 pts   │ │
│ Stage 2  │  │ 0.945 [0.92,0.96] │ │ +0.04 [−0.01,0.09]│ │ 2,058 valid  │ │
│ Run&Test │  └───────────────────┘ └───────────────────┘ └──────────────┘ │
│          │  Recent runs …                                     ┌ jobs ┐   │
└──────────┴────────────────────────────────────────────────────┴──────┴───┘
```

### 5.1 Overview (`/`)

- **Pipeline stepper:** steps 1, 2, 3, 4a, 4b, 4c. Status comes from file existence and timestamps (`cohort/patients.csv`, `patches/index.csv`, `models/stage1_final.pt`, `tracks/tracks.csv`, `tracks/embeddings.npz`, `models/stage2_results.csv`). Click → the page for that step.
- **Headline cards:** Stage 1 val AUC vs benign with CI; Stage 2 best Δ (tracker − Stage 1) with CI; dataset counts (total, `stage1_valid`, `stage2_valid`).
- **Recent runs:** the last 5 jobs, with status, duration and key metric.

### 5.2 Patients (`/patients`)

```
┌ Patients ─────────────────────────────────────────────────────────────────┐
│ [Search pid…]  Valid for: (●Stage 2) (○Stage 1) (○All)   Split ▾  Label ▾  │
│ Has boxes ▾  Screens ▾  Seen in training ▾     2,058 of 26,254   [Columns] │
├───────┬────────┬──────┬───────┬────────┬────────┬───────┬───────┬────────┤
│ pid   │ label  │split │screens│ boxes  │records │patches│tracks │ score  │
├───────┼────────┼──────┼───────┼────────┼────────┼───────┼───────┼────────┤
│100158 │●cancer │ test │T0T1T2 │ T1 T2  │   3    │   4   │   1   │ 0.91   │
│100402 │○control│ val  │T0T1T2 │   —    │   2    │   5   │   2   │ 0.12   │
│ …     virtualised rows                                                    │
└───────────────────────────────────────────────────────────────────────────┘
```

- The whole registry is fetched once from `GET /api/patients` (compact JSON, gzipped), then sorted, filtered and virtualised client-side.
- **Filters:**
     - validity (Stage 2 / Stage 1 / All);
     - split; label (cancer / control / not in cohort);
     - has boxes; number of screenings; seen in training;
     - free-text pid search.
- **Columns:** pid, label (coloured dot, cancer = `#2a78d6`), split badge, screenings (T0 T1 T2 chips; filled = usable), boxes years, number of records, patches, tracks, latest tracker score (if any), a ⚠ "seen in training" icon. Column visibility toggle.
- **Row click** → patient detail. **Row action ▸** → "Run pipeline" (`/run?pid=…`).

### 5.3 Patient detail (`/patients/:pid`)

```
┌ ← Patients   Participant 100158   ●cancer  test  ⚠ not seen in training ──┐
│ [Run pipeline on this patient ▸]                                          │
├─ Outcome ───────────────┬─ Timeline ─────────────────────────────────────┤
│ Lung cancer: yes        │   T0 ─────────── T1 ─────────── T2 ──── dx     │
│ Diagnosed: T2 + 143 d   │   2.5 mm GE      2.5 mm GE      2.0 mm SIE     │
│ Lobe: right upper       │   160 sl B30f    158 sl B30f    210 sl B45f    │
│ Histology, stage        │   records: 1     records: 1     box ▣ rec: 2   │
├─ Nodules recorded by the trial (nlst_ctab + comparison read) ────────────┤
│ year│slice│lobe│ size  │margins   │density    │pre-existing│ growth     │
│ T1  │ 84  │RUL │ 6×5   │smooth    │soft tissue│ —          │ —          │
│ T2  │ 102 │RUL │ 11×9  │spiculated│soft tissue│ yes        │ yes        │
├─ Radiologist boxes (Sybil) ─────────────────────────────────────────────┤
│ T1: 4 slices · T2: 7 slices · lesion 14 mm                              │
├─ Patches (step 2) ──────────────────┬─ Tracks (step 4a) ────────────────┤
│ [img][img][img][img]  kind · score  │ track 1:  [T0][T1][T2]  match .78 │
├─ Model scores ──────────────────────┴───────────────────────────────────┤
│ Stage 1 per screening: 0.18 → 0.41 → 0.91     Tracker (k=3): 0.95       │
└─────────────────────────────────────────────────────────────────────────┘
```

Assembled by `GET /api/patients/{pid}`:

- **Header:** pid, label, split, a "seen in training" warning, and **Run pipeline**.
- **Outcome card** (`nlst_prsn`, `nlst_canc`): cancer yes/no, diagnosis year and days after the last screening, lobe (`lc_topog`), histology (`de_type`), stage (`de_stag`), `canc_free_days` for controls.
- **Timeline:** one column per screening, with the chosen series (thickness, kernel, manufacturer and model, slice count, size) and markers for records and boxes. A diagnosis marker sits after the last screening if applicable.
- **Nodule table:** every `nlst_ctab` row with `sct_ab_desc == 51`, joined to `nlst_ctabc` on (pid, study_yr, sct_ab_num) for pre-existing / growth / density change. Codes are shown as words.
- **Sybil boxes:** per screening, number of annotated slices and lesions with their extent (only if `annotations.json` is present).
- **Patches:** tiles (middle axial slice, lung window, red +) for every step-2 patch, with kind, size and, if available, Stage 1 score. Click → `ImageZoom` (axial, coronal and sagittal slices of the cube).
- **Tracks:** one `TrackStrip` per track (T0 | T1 | T2 tiles with source and match), plus `nearest_mm` when a box existed.
- **Model scores:** Stage 1 score per cube and tracker score per track, read from the latest prediction files if they exist; otherwise "Run pipeline to compute".
- **Optional scan preview:** a "Load scan preview" button starts a `preview` job. It downloads one series, renders mid-slices and the nodule slice to `app_data/previews/{pid}_T{k}_*.png`, and deletes the DICOM.

✅ **Check:** for a synthetic or known patient, every number matches the CSVs, and a patient outside the cohort shows records but no patches or tracks.

### 5.4 Stage 1 (`/stage1`)

Three tabs: **Data**, **Train**, **Evaluate**.

**Data tab**

- **Step 1 card:**
     - shows cases and controls per split (a small table) and the cohort rules (static text);
     - **Run step 1** starts the `cohort` job;
     - last run time; a "files missing" state when not yet run.
- **Step 2 card:**
     - progress bar `[done / total scans]`, speed (scans/h), ETA, disk, patches by kind (stacked bar);
     - **Start / Stop** for the `extract` job (resumable).
- **Failures:** table of `failures.csv` grouped by reason (digits replaced by N, as in `step2_check.py`).
- **Density check:** median centre HU per kind, with the expected range shown as a band.
- **Eye check** (`EyeCheckGrid`):
     1. Shows 36 random patches of a kind with a red + at the centre.
     2. Click a tile to mark it ✓ / ✗.
     3. The **hit rate** is computed and saved to `app_data/eyecheck/{kind}.json`, with the files and marks.
     4. "New sample" draws another 36.
     5. The saved hit rates appear on the Overview page and are exportable.

**Train tab**

- **Settings form:**
     - epochs, learning rate, batch size, seed (sent as `P5_*` env);
     - an **Overfit check** button (`--overfit`) and a **Train** button.
- **Live monitor:** two charts, train loss and val AUC per epoch, for the current run. The **previous run is overlaid in grey**, compared at the _same epoch_. Below them: current epoch, best val AUC so far, **mean of the last 10 epochs**, and the loss baseline `ln2·2N−/N`.
- **Run history:** every `train1` run with date, settings, number of train patches (and cancers), best val AUC, last-10 mean, and duration.
     - Row click: that run's curves and Grad-CAM.
     - A **Freeze as Stage 1 final** action copies the run's `best.pt` to `models/stage1_final.pt`, after a confirmation dialog that names the run.
- Each finished training job copies `models/best.pt`, `models/log.csv` and `checks/training_curves.png` into `runs/{id}/`, so no run is ever overwritten.

**Evaluate tab** (validation only), for the selected run or `stage1_final`:

- **Metric cards:** AUC all / vs benign / vs random with bootstrap 95% CI, and specificity at 90% sensitivity.
- **ROC chart:** three curves (all, vs benign, vs random) in the fixed kind colours.
- **Breakdown table:** cancer patches by stage (precursor vs newest box) and density (solid vs subsolid, centre > −400 HU), each with AUC and CI.
- **Grad-CAM gallery:**
     - the same **16 validation cancer patches** for every run (a fixed list saved once to `app_data/gradcam_patches.json`);
     - overlay in a single-hue orange ramp (no rainbow), file name under each tile;
     - a **run slider** to compare checkpoints;
     - centre score per run as a small line chart.
- **Score distribution:** histograms of scores per kind.

### 5.5 Stage 2 (`/stage2`)

Three tabs: **Tracks**, **Embeddings**, **Tracker**.

**Tracks tab (4a)**

- Progress (patients done / total, tracks and cubes so far, disk), **Start / Stop** for `tracks`.
- **Alignment vs radiologist boxes:** histogram of `nearest_mm` for earlier cancer cubes that have their own box, with the median and the share within 10 / 15 mm. This is the headline accuracy of Stage 2.
- Match-score histogram, edge rate, and a stacked bar of `known` vs `aligned` per label.
- Tracks by label and number of screenings (small table).
- **Track viewer:** a paginated list of `TrackStrip`s, filterable by label, source and low match. Click → the patient.

**Embeddings tab (4b)**

- Status of `embeddings.npz` (number of cubes, date), **Run embed**.
- **Sanity card:** Stage 1 AUC on the anchor cubes of validation tracks next to the Stage 1 validation AUC. Warn if they differ by more than 0.05.
- **Headroom chart:** Stage 1 AUC (cancer vs benign) by `years_before = anchor_yr − study_yr` (0, 1, 2), with CIs.
- **Embedding explorer** (`EmbeddingScatter`):
     - x = Stage 1 logit (the cancer direction), y = PC1 of the embeddings;
     - points are the newest cubes; up to 30 tracks drawn as paths (oldest → newest, arrows);
     - cancer in blue, benign in grey; hover = pid and year; click = patient.

**Tracker tab (4c)**

- **Settings:** k (1/2/3), early, plain, tracker epochs, then **Overfit check** / **Train**.
- **Results table** (`models/stage2_results.csv`): setting, split, windows (cancers), AUC Stage 1 / trend / tracker, Δ with CI.
- **Δ chart:** one horizontal bar per setting, showing tracker − Stage 1 with its CI as a whisker, and a vertical line at 0. CI excludes 0 → solid bar; otherwise hatched.
- **Per anchor year:** small multiples (T1, T2) of AUC Stage 1 vs tracker.
- **Movers scatter:** Stage 1 score (x) against tracker score (y) per validation window, with the diagonal. Hover shows the track; click opens the patient.
- **Specificity at 90% sensitivity** for Stage 1, trend and tracker.

### 5.6 Run & Test (`/run`)

Two tabs: **Run on a patient** and **Final test evaluation**.

#### Run on a patient

```
┌ Run & Test ───────────────────────────────────────────────────────────────┐
│ Patient [100158 ▾]  ●cancer test ✓unseen   Track [1 ▾]   Mode: ○cached ●live│
│ Locate cancers from: (●trial records) (○Sybil boxes)   [▶ Run]  [■ Stop]  │
├──────────────────────────────────────────────────────────┬────────────────┤
│  ┌── Walk back: lung shift → match anatomy → snap ──┐    │ Inspector      │
│  [T0 scan]◄────────[T1 scan]◄────────[T2 scan]●anchor   │ (selected node)│
│     │ match .81       │ match .77       │ rec RUL 11mm   │  big images,   │
│  [cube img]        [cube img]        [cube img]         │  all values    │
│     │                 │                 │                ├────────────────┤
│  [Encoder ❄]       [Encoder ❄]       [Encoder ❄]        │ Event log      │
│     │                 │                 │                │ 12:01:03 T2 ↓  │
│  [▤▤▤▤ 128]        [▤▤▤▤ 128]        [▤▤▤▤ 128]  ─ ─ ┐  │ 12:01:11 nodule│
│     │                 │                 │            ╎   │ 12:01:19 T1 ↓  │
│  [GRU h0]────────► [GRU h1]────────► [GRU h2]        ╎   │ …              │
│                                         │            ╎   │                │
│                    [Stage 1: 0.91]  vs [Tracker 0.95]    │                │
│                    [Outcome: cancer at T2+143 d, lobe ✓] │                │
└──────────────────────────────────────────────────────────┴────────────────┘
```

**Controls**

- **Patient picker:** a searchable combobox over `stage2_valid` patients, with badges for label, split and seen-in-training. If opened from the table, the pid comes pre-filled. A "Random test patient" button picks from the test split.
- **Track:** when the patient has several locatable nodules, a selector for which track the diagram shows. All tracks are computed.
- **Mode:**
     - `cached` reuses step-2/4a cubes if they exist (instant);
     - `live` recomputes from DICOM, so downloads are real and take seconds per scan.
- **Locate cancers from:** `trial records` (realistic, the default) or `Sybil boxes`. This mirrors the realistic-evaluation discussion in `CONTEXT.md`.
- **Reveal outcome:** ground truth is hidden until the run finishes (toggle).

**The flow diagram** (`PipelineFlow`, React Flow, fixed layout matching the Stage 2 architecture figure)

- **Columns:** one per screening (T0 · T1 · T2), oldest left. With 2 screenings there are 2 columns.
- **Rows:** walk-back header → scan → cube → encoder → embedding → GRU, then Stage 1 score · tracker score · outcome.
- **Colours:**
     - grey: data nodes (scan, cube, Stage 1 score);
     - purple: frozen Stage 1 parts (encoder, embedding);
     - teal: trained Stage 2 parts (GRU, tracker score);
     - the outcome node turns blue (cancer) or grey (no cancer) when revealed.
- **Status per node:**
     - idle: outline only, muted;
     - running: pulsing outline and spinner;
     - done: filled, values shown;
     - failed: red outline, with the error in the inspector.
- **Edges:** animated (dashed, moving) while the data they carry is being computed; solid when done.
     - Walk-back edges run right-to-left between scan nodes. The GRU edges run left-to-right.
     - A dashed edge from the newest embedding leads to the Stage 1 score node.
- **Reveal order:** follows the real computation. Anchor scan first, then walk back year by year, then the encoders, then the GRU from left to right, then the scores and the outcome.

**What each node shows when done**

| Node                                  | Values shown in the node                                                                                                               | Extra in the inspector                                                                          |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| **Scan Tk**                           | series (short UID), slices, thickness, kernel, manufacturer, MB, seconds to download and read                                          | full series metadata                                                                            |
| **Anchor** (badge on the newest scan) | source (record / box), slice, lobe, recorded size, blob size found, centre (z, y, x)                                                   | the blob-finder stages for this nodule (4 small images: slice, lung side, solid, after opening) |
| **Walk-back edge Tk → Tk−1**          | lung shift (mm), match score, `edge` flag, snapped (yes/no, distance)                                                                  | the 48 mm template beside the best match region                                                 |
| **Cube Tk**                           | thumbnail (axial, lung window, red +), centre                                                                                          | axial, coronal and sagittal; HU at the centre                                                   |
| **Encoder Tk**                        | "frozen · same weights", ms per cube                                                                                                   | Grad-CAM overlay for this cube                                                                  |
| **Embedding Tk**                      | a 128-cell **heat strip** (sequential single hue; values ≥ 0), Stage 1 logit (w·e + b), change since the previous year ‖e*t − e*{t−1}‖ | top-10 dimensions, full vector                                                                  |
| **GRU Tk**                            | a 64-cell **heat strip** of h_t (diverging palette, −1…1, neutral at 0), mean update gate z̄_t                                          | full h_t, z_t, r_t                                                                              |
| **Stage 1 score**                     | newest-cube score (big), mini line of scores at T0…Tk                                                                                  |                                                                                                 |
| **Tracker score**                     | score (big), Δ vs Stage 1, which weights were used (`tracker_k3.pt`)                                                                   |                                                                                                 |
| **Outcome**                           | cancer yes/no, diagnosed at Tk + days, cancer lobe and whether it matches the tracked nodule's lobe, split, seen in training           | `nlst_canc` details                                                                             |

**Side panel:**

- **Inspector:** the selected node's details: larger images, all values, copy buttons.
- **Event log:** a timestamped list of every event, clickable to select the node it belongs to.

**Responsive:** below 900 px wide, the diagram becomes a vertical stepper. Same nodes, same events, one column.

#### Final test evaluation

- **Stage 1:** **Run test once** evaluates `models/stage1_final.pt` on the test split and shows the same cards and ROC as the Evaluate tab.
- **Stage 2:** the same, once per setting (k, early, plain).
- **Test-once lock:** the first run writes `app_data/test_locks.json` (setting, weights SHA-256, date). After that the button shows the stored result with "Locked: test already run on {date}". Re-running needs a typed confirmation ("I understand this invalidates the test set") and is logged.

✅ **Check (Run & Test):** in `cached` mode for a patient with 3 screenings, every node reaches _done_. The tracker score equals what `step4_tracker.py` would give for that window, and the Stage 1 score equals `embeddings.npz["score"]` for the newest cube.

---

## 6. Jobs

### 6.1 Lanes

Two queues, one job running in each at a time:

- **data lane:** `cohort`, `extract`, `check2`, `tracks`, `check4`, `preview`. CPU and network.
- **compute lane:** `overfit1`, `train1`, `eval1`, `gradcam`, `test1`, `embed`, `overfit2`, `train2`, `test2`. GPU.

Jobs run as subprocesses: `subprocess.Popen([sys.executable, script, *args], cwd=ROOT, env=env, stdout=PIPE, stderr=STDOUT, text=True, bufsize=1)`. No `shell=True`; this works on Windows. **Stop** sends terminate, then kill after 10 s. The extraction steps are resumable by design.

### 6.2 Job types

| Type                  | Command                                                                     | Parsed progress                                                                     |
| --------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cohort`              | `step1_cohort.py`                                                           | done/failed; split table printed at the end                                         |
| `extract`             | `step2_patches.py`                                                          | `^\[(\d+)/(\d+)\] pid (\d+) T(\d): (\d+) patches, (\d+) problems, ([\d.]+) GB used` |
| `check2`              | `step2_check.py`                                                            | counts, density lines, grids written to `checks/`                                   |
| `overfit1`            | `step3_train.py --overfit`                                                  | `^epoch\s+(\d+)\s+train loss ([\d.]+)$`, final "Overfit check: … OK / NOT OK"       |
| `train1`              | `step3_train.py` (env `P5_*`)                                               | `^epoch\s+(\d+)\s+train loss ([\d.]+)\s+val loss ([\d.]+)\s+val AUC ([\d.]+)`       |
| `eval1`               | in-process: `evaluate.py` on a run's weights, val split                     | metrics JSON                                                                        |
| `gradcam`             | in-process: `step3_gradcam.grad_cam` on the fixed 16 patches                | PNGs and centre score                                                               |
| `test1`               | in-process: like `eval1` on the test split with `stage1_final.pt`; **lock** | metrics JSON                                                                        |
| `tracks`              | `step4_sequences.py`                                                        | `^\[(\d+)/(\d+)\] pid (\d+): (\d+) tracks, (\d+) cubes, ([\d.]+) GB used`           |
| `check4`              | `step4_check.py`                                                            | alignment line `median ([\d.]+) mm, within 10 mm (\d+)%, within 15 mm (\d+)%`       |
| `embed`               | `step4_embed.py`                                                            | final shapes and the sanity AUC line                                                |
| `overfit2` / `train2` | `step4_tracker.py --scans k [--early] [--plain] [--overfit]`                | result lines `^\s+(stage1                                                           | trend | tracker)\s+([\d.]+)$`, Δ line `tracker - stage 1 = ([+-][\d.]+)\s+\(95% CI ([+-][\d.]+) to ([+-][\d.]+)\)`; the new row in `stage2_results.csv` is the source of truth |
| `test2`               | `step4_tracker.py … --test`; **lock per setting**                           | same                                                                                |
| `preview`             | in-process: download one series → PNGs → delete DICOM                       | done                                                                                |

Every job gets a folder `runs/{yyyymmdd-hhmmss}-{type}/` with `meta.json` (type, args, env overrides, start, end, status, parsed metrics, artifact paths) and `log.txt`. `runs/index.json` lists all runs. After `train1`, copy `models/best.pt`, `models/log.csv` and `checks/training_curves.png` into the run folder.

### 6.3 Job API

- `POST /api/jobs` with `{type, args, env}` → `{job_id}`. Returns 409 if the lane is busy (the UI then offers "queue").
- `GET /api/jobs` lists jobs. `GET /api/jobs/{id}` gives the meta. `POST /api/jobs/{id}/stop` stops it.
- `GET /api/jobs/{id}/events` is an **SSE** stream of `log` (raw line), `progress` (parsed fields) and `status` (`running | done | failed | stopped`) events.

---

## 7. Evaluation service (`evaluate.py`)

Pure functions, imported by the jobs and API:

- `predict_split(weights, split)`: loads a `PatchCNN`, runs `PatchDataset(split, augment=False)` and returns a DataFrame `file, pid, kind, label, size_mm, study_yr, prob`. It is cached as `runs/{id}/{split}_predictions.csv`.
- `auc_ci(df, n=2000)`: AUC with a bootstrap over **patients** (2.5 / 97.5 percentiles).
- `roc_points(df)`: down-sampled to ~200 points per curve.
- `specificity_at(y, score, 0.9)`.
- `breakdown(df)`:
     - stage: a cancer patch from an earlier year than the patient's newest cancer patch counts as precursor;
     - density: centre 4×4×4 mean > −400 HU is solid.
- `last10_mean(log_csv)`.

Endpoints:

- `GET /api/stage1/runs` lists runs; `GET /api/stage1/runs/{id}` gives curves, metrics and Grad-CAM;
- `POST /api/stage1/freeze/{id}`;
- `GET /api/stage1/data` gives step-1/2 summaries;
- `GET /api/stage1/eyecheck/{kind}?sample=n`, `POST /api/stage1/eyecheck/{kind}`;
- `GET /api/stage2/tracks/summary`, `GET /api/stage2/embeddings/summary`;
- `GET /api/stage2/headroom`, `GET /api/stage2/explorer`;
- `GET /api/stage2/results`, `GET /api/stage2/movers?setting=k3`.

---

## 8. Images (`images.py`)

All images are rendered on the server with NumPy and Pillow, not matplotlib, because it's faster and has no font issues:

- `slice_png(cube, axis, window=(-1000, 400), cross=True, size=160)`
- `overlay_png(cube_slice, heat, cmap="orange")`: single-hue alpha ramp `#eb6834`.
- `montage_png(tiles, cols)`.
- `strip_png(vec, kind="sequential" | "diverging")`: heat strips for embeddings and GRU states.

Routes:

- `GET /api/img/patch/{file}?axis=0`
- `GET /api/img/track/{file}?axis=0`
- `GET /api/img/preview/{name}`

Pipeline runs embed small PNGs as base64 in their events (≤ 15 kB each). The browser caches with `Cache-Control: max-age=3600`.

---

## 9. The pipeline-run engine (`engine.py`)

`run_patient(pid, track=None, mode="cached", locate="records", reveal=False)` is a **generator of events**, served by `GET /api/run/stream?pid=…&mode=…&locate=…` as SSE. It reuses pipeline functions; it doesn't reimplement them:

| Need                        | Reuse                                                                                                                      |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| series per screening        | `cohort/scans.csv` if the pid is in the cohort; otherwise `step1_cohort.load_series` + `pick_one_series` (cache the index) |
| nodule records              | `nlst_ctab` (+ `nlst_ctabc`) via the registry's cached tables                                                              |
| load a screening            | `step4_sequences.load_screening` (download → read → delete → 1 mm → lung centre)                                           |
| locate the anchor nodule    | records: `step2_patches.find_nodule` (lobe → side via `LOBE_SIDE`); boxes: `step2_patches.cancer_centres`                  |
| walk back                   | `step4_sequences.find_same_spot`, `nearest`, `cube`, constants `TEMPLATE`, `SEARCH`, `SNAP_MM`                             |
| embedding and Stage 1 score | `step3_model.PatchCNN` loaded from `stage1_final.pt`; `to_unit` + centre crop as in `PatchDataset`                         |
| tracker                     | `step4_tracker.Tracker` loaded from `models/tracker_k{k}.pt` (k = number of screenings in the window)                      |
| Grad-CAM                    | `step3_gradcam.grad_cam`                                                                                                   |

**Algorithm:**

1. Emit `patient` (registry row).
2. Choose the anchor: the newest screening with a locatable lesion (`locate` decides records or boxes), and the lesion(s) in it.
3. Load the anchor scan, then emit the `scan` node. Locate the lesion and emit `anchor`; crop and emit `cube`.
4. For each earlier screening, newest to oldest:
      1. Load it and emit `scan`.
      2. `find_same_spot` and snap, then emit the `walk` edge with values.
      3. Crop and emit `cube`.
5. For every cube, oldest to newest: compute the embedding and the Stage 1 logit and score, then emit the `encoder` and `embedding` nodes.
6. Run the GRU **step by step** to expose h_t. Compute the gates from the GRU weights. In PyTorch the gate order inside `weight_ih_l0` / `weight_hh_l0` is r, z, n:

      $$z_t=\sigma(W_{iz}x_t+b_{iz}+W_{hz}h_{t-1}+b_{hz}),\quad r_t=\sigma(W_{ir}x_t+b_{ir}+W_{hr}h_{t-1}+b_{hr})$$

      Emit `gru` per step, with h_t, mean z_t and mean r_t. Use the same input construction as `Tracker.forward` (with or without the change part, matching the weights).

7. Emit `stage1` (newest-cube score plus per-year scores), then `tracker` (score, Δ).
8. Emit `outcome`: from `nlst_prsn` / `nlst_canc`, the lobe match between `lc_topog` and the tracked nodule's lobe, and split and seen-in-training.
9. Emit `finished` (duration).

In `cached` mode, steps 3–4 read the cubes and walk values from `tracks/tracks.csv` / `patches/index.csv` instead of downloading. If no cached track exists, the engine falls back to `live` and emits a `notice`. Live mode respects `MAX_GB` (one scan on disk at a time) and refuses to start while the data lane is running a download job.

### 9.1 Event contract (`schemas.py`)

```ts
type RunEvent =
	| {
			type: "started";
			run_id: string;
			pid: number;
			mode: "cached" | "live";
			locate: "records" | "boxes";
	  }
	| { type: "patient"; registry: RegistryRow }
	| {
			type: "plan";
			screenings: number[];
			anchor_year: number;
			tracks: {
				id: string;
				lobe: string | null;
				size_mm: number | null;
			}[];
	  }
	| {
			type: "node";
			id: NodeId;
			status: "running" | "done" | "failed";
			values?: Record<
				string,
				number | string | boolean
			>;
			images?: Record<string, string /* base64 PNG */>;
			vector?: number[];
	  }
	| { type: "notice"; message: string }
	| { type: "error"; node?: NodeId; message: string }
	| { type: "finished"; seconds: number };

type NodeId =
	| `scan:T${0 | 1 | 2}`
	| `cube:T${0 | 1 | 2}`
	| `enc:T${0 | 1 | 2}`
	| `emb:T${0 | 1 | 2}`
	| `gru:T${0 | 1 | 2}`
	| `walk:T${1 | 2}->T${0 | 1}`
	| "anchor"
	| "stage1"
	| "tracker"
	| "outcome";
```

The node and edge layout is derived from the `plan` event: one column per screening, oldest left. Node ids are prefixed with the track id when several tracks are shown (`t1/scan:T2`).

✅ **Check:** a unit test runs `run_patient` on a synthetic patient (fake `download`, as in the project's synthetic tests). It asserts the event order, that every planned node reaches `done`, and that the scores match direct calls to the model.

---

## 10. Visual design

- **Theme:** shadcn "neutral" base, light and dark modes, Inter font, 8 px grid, cards with 12 px radius, no gradients or shadows beyond the shadcn defaults.
- **Fixed semantic colours** (`lib/colors.ts`), used everywhere, the same as in the paper:
     - kinds: cancer `#2a78d6`, benign `#eb6834`, random `#1baf7a`;
     - architecture: data = neutral grey, frozen Stage 1 = purple (`#534AB7` on `#EEEDFE`), trained Stage 2 = teal (`#0F6E56` on `#E1F5EE`);
     - status: success, warning and error from shadcn tokens, always paired with an icon and a label.
- **Charts:** thin lines (2 px), recessive grid, one y-axis per chart, a legend whenever there are 2 or more series, direct labels on the last point. Heat strips: sequential single hue for embeddings (≥ 0), diverging blue–grey–orange for GRU states. **Never rainbow / jet**, including Grad-CAM.
- **Numbers:** AUCs with 3 decimals and always a CI where available. Mark scores "score", never "probability". Show the split badge next to every metric (val / test).
- **Empty states:** every card that depends on an output file says which step produces it and offers the button that runs it (e.g. "No tracks yet. Run step 4a").
- **Loading:** skeletons for cards and tables; spinners only inside running nodes.

---

## 11. API summary

| Method   | Path                                                                          | Returns                                                     |
| -------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------- |
| GET      | `/api/status`                                                                 | step statuses, disk use vs `MAX_GB`, lanes                  |
| GET      | `/api/patients`                                                               | registry rows (compact)                                     |
| POST     | `/api/patients/rebuild`                                                       | starts a registry rebuild                                   |
| GET      | `/api/patients/{pid}`                                                         | full patient detail (5.3)                                   |
| POST/GET | `/api/jobs`, `/api/jobs/{id}`, `/api/jobs/{id}/events`, `/api/jobs/{id}/stop` | jobs (6.3)                                                  |
| GET      | `/api/stage1/...`                                                             | runs, metrics, Grad-CAM, data summaries, eye check (7)      |
| POST     | `/api/stage1/freeze/{id}`                                                     | copies weights to `stage1_final.pt`                         |
| GET      | `/api/stage2/...`                                                             | tracks, embeddings, headroom, explorer, results, movers (7) |
| GET      | `/api/run/stream`                                                             | SSE run events (9)                                          |
| GET/POST | `/api/test/{setting}`                                                         | locked test results / run test once (5.6)                   |
| GET      | `/api/img/...`                                                                | PNGs (8)                                                    |

All responses are pydantic models in `schemas.py`, mirrored as TypeScript types in `lib/types.ts` (hand-written or generated from FastAPI's OpenAPI schema).

---

## 12. Build order and acceptance criteria

1. **Skeleton.** FastAPI app with `/api/status`; Vite app with sidebar, top bar and empty pages; dev proxy; production static serving.
   ✅ Both modes load; the disk gauge shows a real number.
2. **Registry + Patients + Patient detail.**
   ✅ 26,254 rows; the default filter shows `stage2_valid`; a cohort patient shows patches and tracks; a non-cohort patient shows records only; codes are shown as words.
3. **Jobs + Stage 1 Data/Train.** Lanes, SSE logs, the parsers, run folders and history; the config override block.
   ✅ An `overfit1` job streams epochs live and ends "OK"; a `train1` run with `P5_EPOCHS=3` shows 3 points and its artifacts in `runs/`.
4. **Stage 1 Evaluate.** `evaluate.py`, ROC, CIs, breakdown, Grad-CAM gallery on the fixed patches, freeze action.
   ✅ The val AUCs equal those from a direct `roc_auc_score` on the predictions CSV.
5. **Stage 2 pages.** Tracks, embeddings and tracker tabs, reading 4a–4c outputs and running their jobs.
   ✅ The alignment histogram matches `step4_check.py`'s printed median; the results table matches `stage2_results.csv`.
6. **Run & Test.** `engine.py` with SSE, the React Flow diagram with live nodes, inspector, event log, cached and live modes, test-once locks.
   ✅ The check in 5.6 passes; live mode deletes DICOM after each scan; the lock blocks a second test run without the typed confirmation.
7. **Polish.** Dark mode, responsive stepper, empty states, keyboard navigation in the table (↑/↓/Enter).

**Development without NLST:** the synthetic generators from the project tests (single- and multi-year DICOM, synthetic patches and embeddings) are used as fixtures. A `P5_ROOT` environment variable lets the server point at a synthetic project folder, so every page can be built and tested offline.
