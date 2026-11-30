# TESTING.md: testing and evaluation plan for the CNN + GRU lesion model

This file turns the supervisor's feedback on the report (`P5_2.pdf`, 30 Nov 2026) into concrete tests that run on this repo. Every test says **what it checks, how to run it, and what result counts as a pass**. Sections 2 and 4.4 contain numbers we already computed from the CSVs in the repo. No test-split predictions were used for them.

**If you are an LLM running these tests: read section 14 (Output) first.** It defines the files, formats and checks every result needs so it can go straight into the report.

**Notation.** `T0, T1, T2` are the NLST screening years. In a Stage 2 _window_, `prev` is the older screening and `new` the newest one. The supervisor's list writes these as `T0, T1`. In `--early` windows they are literally T0 and T1, because every one-year-early window comes from a track anchored at T2. `e_prev` and `e_new` are the frozen Stage 1 embeddings of those cubes.

---

## Contents

0. [Priorities](#0-priorities)
1. [Supervisor requirements and where they are covered](#1-supervisor-requirements-and-where-they-are-covered)
2. [What the repo's CSVs already show](#2-what-the-repos-csvs-already-show)
3. [Ground rules for every experiment](#3-ground-rules-for-every-experiment)
4. [Is the GRU really learning temporal information?](#4-is-the-gru-really-learning-temporal-information)
5. [Data leakage, and where T2 is used](#5-data-leakage-and-where-t2-is-used)
6. [Sizes and differences between images](#6-sizes-and-differences-between-images)
7. [Labels: assumptions and how to test them](#7-labels-assumptions-and-how-to-test-them)
8. [Is it significant?](#8-is-it-significant)
9. [What "good results" means](#9-what-good-results-means)
10. [Hyperparameters: value, source and reason](#10-hyperparameters-value-source-and-reason)
11. [Final test-set protocol](#11-final-test-set-protocol)
12. [Code-level tests (pytest)](#12-code-level-tests-pytest)
13. [Run order and time budget](#13-run-order-and-time-budget)
14. [Output](#14-output)
15. [Open items](#15-open-items)

---

## 0. Priorities

| Tier     | Test                                                                                                                         | Section                 | Cost                         |
| -------- | ---------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ---------------------------- |
| **Must** | Ablation ladder: the supervisor's six controls plus three probes (`step5_ablation.py`)                                       | 4                       | ~10 min per setting (CPU)    |
| **Must** | Fixed-epoch protocol with 5 seeds; stop reporting the best-epoch Δ AUC                                                       | 3, 4                    | included above               |
| **Must** | Leakage audit and a "where T2 is used" table in the report                                                                   | 5                       | 1–2 h, mostly CSV work       |
| **Must** | Size measured the same way for both classes, with size-only and size-matched results                                         | 6                       | ~2 h on the school PC        |
| **Must** | Significance: paired bootstrap, DeLong, power, one primary hypothesis                                                        | 8                       | minutes                      |
| **Must** | Label-assumption tests and the arguments for the defence                                                                     | 7                       | 1–2 h (metadata only)        |
| **Must** | Hyperparameter table (value, library default or manual choice, reason)                                                       | 10                      | writing only                 |
| Should   | Aligned-only (no snapping) and realistic one-year-early tracks                                                               | 5.3                     | ~1 h of downloads (val only) |
| Should   | Encoder-swap check for memorised training embeddings                                                                         | 4.6                     | ~1 h GPU                     |
| Should   | Size + growth baseline for Stage 2                                                                                           | 6.4                     | minutes after section 6      |
| Should   | Blob-finder hit rate (eye check, two raters)                                                                                 | 7.2                     | 1–2 h of looking             |
| Should   | Error analysis of missed cancers                                                                                             | 9.3                     | 1 h                          |
| Could    | Outer cross-validation for more statistical power; label-noise injection; size-matched controls; occlusion test; calibration | 8.4, 7.2, 6.6, 5.2, 9.3 | hours                        |

---

## 1. Supervisor requirements and where they are covered

The supervisor's "Table 4.3" and "Figure 5.8" refer to an earlier draft. In `P5_2.pdf` they are **Table 5.3** (labels at three levels) and **Figure 6.8** (patches of the three kinds, with sizes).

| ID  | Supervisor's point                                                                                                                                                                                                    | Covered in       |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| R1  | Check that the GRU really learns temporal information. The Stage 2 gain is assumed to come from history because the encoder is shared and frozen, but the GRU and its head add parameters that Stage 1 does not have. | 4                |
| R2  | Run the six suggested controls: CNN→T1, MLP→T1 embedding, GRU→(T1,T1), GRU→(T0,T1), GRU→(T1,T0), MLP→concat(T0,T1)                                                                                                    | 4.1–4.3          |
| R3  | Table 4.3 (now 5.3): case lesions are _assumed_ to be cancer. Is that true in reality?                                                                                                                                | 7.1, 7.2         |
| R4  | We assume that "benign" is true.                                                                                                                                                                                      | 7.1, 7.2         |
| R5  | "Maybe it works in most cases, maybe patients die": prepare arguments for why the setup is not ideal                                                                                                                  | 7.3, 9.3         |
| R6  | What does "good results" mean, and where does it come from? Find tests.                                                                                                                                               | 9                |
| R7  | Where is T2 used and where not, and why?                                                                                                                                                                              | 5.1              |
| R8  | The model sees T2 even where we do not show it. Make sure there is no data leakage.                                                                                                                                   | 5                |
| R9  | Sizes in Figure 5.8 (now 6.8)                                                                                                                                                                                         | 6.1–6.3          |
| R10 | Sizes and differences between images                                                                                                                                                                                  | 6                |
| R11 | Are 3 images enough to justify a GRU?                                                                                                                                                                                 | 4.1 (row 6), 4.3 |
| R12 | The design is valid, but is it _explained_? Is the GRU really needed?                                                                                                                                                 | 4.3, 4.5         |
| R13 | We have results: are they significant?                                                                                                                                                                                | 8                |
| R14 | Read the recent Q1 paper Peter sent on Discord, for inspiration                                                                                                                                                       | 15               |
| R15 | Explain every hyperparameter choice (library default or chosen by hand)                                                                                                                                               | 10               |

---

## 2. What the repo's CSVs already show

These were computed from files in the repo: `models/stage1_val_predictions.csv`, `patches/index.csv`, `cohort/*.csv`, `tracks/tracks.csv`, `models/stage2_pred_*_val.csv`, `models/tracker_*_log.csv` and `models/stage2_results.csv`. Every model result is on the validation split; a few descriptive counts use all splits. They change what matters most.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                       | Consequence                                                                                                                                                                                                                                    |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1  | **`size_mm` alone separates val cancers from val benign nodules with AUC 0.99999** (180 vs 765 patches). The smallest cancer is 16.8 mm and the largest benign 17.0 mm. Benign: median 5 mm, 90th percentile 8 mm. Cancer: median 31.8 mm, even precursors 28.4 mm. For cancers `size_mm` is the extent of the radiologist's **box**; for benign nodules it is the extent of the **blob** that was found.     | The sizes in Figure 6.8 are not comparable between the classes; this is most likely what the supervisor's note is about. Size has to be measured one way for every cube (section 6) before we can say how much of the 0.945 is "big vs small". |
| P2  | **One-year-early windows** (261, 36 cancers): the newest cube was snapped to a known lesion (`source = known`) for 30 of 36 cancers but only 30 of 225 benign nodules. That flag alone gives **AUC 0.850**. Within each stratum the AUCs are lower than pooled: `known` (60 windows, 30 cancers) tracker 0.891, Stage 1 0.864; `aligned` (201, 6 cancers) tracker 0.867, Stage 1 0.773; pooled 0.945 / 0.924. | Where the earlier cube sits is decided with knowledge from T2 (walking back from the anchor, then snapping to hindsight boxes). This partly carries the label. Test and fix: section 5.3.                                                      |
| P3  | **The best-epoch Δ is optimistic.** Validation AUC of the tracker: best epoch / median epoch / mean of the last 10 epochs, against Stage 1 on the same windows: k1 0.974 / 0.966 / 0.966 vs 0.972 · k2 **0.978 at epoch 1** / 0.968 / 0.966 vs 0.976 · k3 0.976 / 0.971 / 0.968 vs 0.971 · k3 plain 0.977 / 0.974 / 0.970 vs 0.971 · k2 early 0.945 / 0.936 / 0.930 vs 0.924.                                 | At the anchor, the tracker at a typical epoch is level with or slightly _below_ Stage 1. One year early, the gain is about +0.006 to +0.012, not +0.021. Use fixed epochs (section 3).                                                         |
| P4  | **No Stage 2 gain is significant.** DeLong p (tracker vs Stage 1): k1 0.12, k2 0.64, k3 0.41, k3 plain 0.17, k2 early 0.14. All patient-bootstrap CIs include 0.                                                                                                                                                                                                                                              | Section 8. Report the upper end of the CI as "history adds at most …".                                                                                                                                                                         |
| P5  | **Acquisition:** case screenings use the _annotated_ series (91% of case screenings, 0% of control screenings). On val patches, slice thickness gives AUC 0.57 and slice count AUC 0.64 for cancer vs benign. However, Stage 1's score on **random-lung** patches does _not_ tell case scans from control scans: AUC 0.532 [0.481, 0.587] on 678 val patches.                                                 | No scan-level shortcut is visible in the score. Repeat the test on embeddings (section 5.2, L5).                                                                                                                                               |
| P6  | **Split integrity holds:** no patient appears in two splits; the split in `index.csv` and `tracks.csv` matches `patients.csv`; no cube comes after its anchor.                                                                                                                                                                                                                                                | Turn these into pytest tests (section 12).                                                                                                                                                                                                     |
| P7  | **The test split has been touched:** `models/test_predictions.csv` holds 62 test patches (12 cancers, 26 patients) from an early `step3_train.py --test` run; `step3_gradcam.py` loads the **test** split (and `models/best.pt`); Table 7.3 has a row "our test split only".                                                                                                                                  | Disclose this in the report, switch Grad-CAM to val and `stage1_final.pt`, and follow section 11.                                                                                                                                              |

---

## 3. Ground rules for every experiment

1. **Same windows.** Every model in a comparison is scored on exactly the same windows (as `step4_tracker.py` already does).
2. **Paired, patient-level uncertainty.** Use the existing `step3_evaluate.bootstrap` (2,000 resamples of whole participants) on the _difference_ between two models. Never compare two separate CIs by eye.
3. **No selection on the evaluation split.** The epoch is either **fixed in advance** (for example 50, and 300 as a robustness check) or chosen on data that is not used for evaluation (section 8.4). The current "best validation epoch" stays in the logs but is not the reported number (P3).
4. **Seeds.** Five seeds (42–46) per model. Report the AUC as mean ± sd over seeds, and compare models on the **seed-averaged score** for each window.
5. **Validation for development, test once** (section 11).
6. **One primary hypothesis per stage**, written down before running (section 9.2). Everything else is secondary and labelled as such.
7. **Everything is logged** as a CSV row (setting, seed, epochs, n windows, n cancers, AUCs, CIs) so every table in the report can be regenerated.

Reporting template for each Stage 2 setting:

| Model | Weights | AUC (mean ± sd, 5 seeds) | Δ vs comparison [95% CI] | Spec @ 90% sens |
| ----- | ------- | ------------------------ | ------------------------ | --------------- |

---

## 4. Is the GRU really learning temporal information?

The supervisor's point (R1, R2): Stage 1 has a 129-weight linear head. The tracker adds 61,889 weights (37,313 without the change input) and is re-fitted on track windows that contain **no random-lung negatives**. So a gain could come from (a) re-fitting the head on the cancer-vs-benign task, (b) extra nonlinear capacity, (c) the GRU architecture, or (d) the history. Only (d) answers the research question. The ladder below separates them one step at a time.

### 4.1 The ladder

All rows use the same windows and the same training recipe as `step4_tracker.py`.

| #   | Name in code   | Model                                               | Input (oldest first)     | Weights\* | Isolates                                    | Supervisor row     |
| --- | -------------- | --------------------------------------------------- | ------------------------ | --------- | ------------------------------------------- | ------------------ |
| 1   | `stage1`       | Stage 1 head (not retrained)                        | newest Stage 1 logit     | 129       | current baseline                            | CNN → T1           |
| 1b  | `linear_new`   | linear, re-fitted on track windows                  | `e_new`                  | 129       | re-fitting on the task (no random lung)     | _added_            |
| 2   | `mlp_new`      | MLP, 1 hidden layer, width matched                  | `e_new`                  | ≈ GRU     | nonlinear capacity                          | MLP → T1 embedding |
| 3   | `gru_repeat`   | the tracker GRU                                     | `[e_new, e_new]`         | = GRU     | architecture without history                | GRU → T1, T1       |
| 4   | `gru`          | the tracker GRU                                     | `[e_prev, e_new]`        | = GRU     | **the proposed model**                      | GRU → T0, T1       |
| 5   | `gru_reversed` | the tracker GRU, trained and tested reversed        | `[e_new, e_prev]`        | = GRU     | is the order a useful bias?                 | GRU → T1, T0       |
| 6   | `mlp_concat`   | MLP, width matched                                  | `concat(e_prev, e_new)`  | ≈ GRU     | is recurrence necessary? (R11)              | MLP → concat       |
| 7   | `gru@reversed` | row 4's weights, input reversed at test time        | `[e_new, e_prev]`        | –         | does the trained model depend on the order? | _added_            |
| 8   | `gru@shuffled` | row 4's weights, `e_prev` taken from another window | `[e_prev(other), e_new]` | –         | does it use the history's _content_?        | _added_            |

\*MLP width: an MLP `d_in → h → 1` has `h·(d_in + 2) + 1` weights, so `h = round((P_GRU − 1)/(d_in + 2))`. Against the change-input GRU (61,889): `mlp_new` h = 476, `mlp_concat` h = 240 (k = 2). Against `--plain` (37,313): h = 287 and 145. An MLP on the concatenation needs no explicit change input, because its first layer is linear and can compute `e_new − e_prev` itself.

Three design details matter:

- **Row 3, `gru_repeat`.** In training, each copy of `e_new` draws its _own_ augmented embedding, exactly as the two real screenings do in row 4. The only difference between rows 3 and 4 is therefore the content of the first step. With the change input, the change at step 2 is 0. At evaluation both copies are the centre embedding.
- **Row 5 vs row 7.** Row 5 retrains on reversed sequences. For two steps the information is the same, so a retrained GRU can learn the mirrored rule: row 5 close to row 4 is expected (synthetic: 0.911 vs 0.929) and does _not_ mean order is irrelevant. Row 7 is the real sensitivity test: if the trained model uses the _direction_ of change, reversing the input at test time should hurt a lot, even below 0.5 (the synthetic check below gives 0.26).
- **Row 8** keeps `e_new` and replaces the history with another window's. If the AUC does not drop, the tracker ignores the history.

### 4.2 Implementation: `step5_ablation.py`

A ready-to-use script is attached next to this file (same style as step 4c, 210 lines). It imports `Tracker`, `make_windows` and `bootstrap` from the existing scripts, so the windows, model and confidence intervals are identical.

```bash
python step5_ablation.py --scans 2 --early          # PRIMARY: one year early, where history might help
python step5_ablation.py --scans 2                  # at the anchor
python step5_ablation.py --scans 3                  # three screenings
python step5_ablation.py --scans 2 --early --plain  # without the change input
python step5_ablation.py --scans 2 --early --epochs 300   # robustness: the current epoch count
```

It writes five unrounded CSVs to `models/`, named `ablation_<setting>_val` plus a suffix: no suffix (AUC per model and seed), `_summary` (per model, with the counts needed for captions), `_pairs` (the paired differences with CIs and counts), `_scores` (seed-averaged score per window, for plots and DeLong) and `_curves` (train loss and evaluation AUC per epoch, logged for the figure only). Section 14 turns them into report tables. It also prints a table and these paired differences, each with a 95% participant-bootstrap CI:

| Difference             | What it measures                                 |
| ---------------------- | ------------------------------------------------ |
| `linear_new − stage1`  | does re-fitting the head on track windows help?  |
| `mlp_new − linear_new` | nonlinear capacity                               |
| `gru_repeat − mlp_new` | GRU architecture without history                 |
| **`gru − gru_repeat`** | **history, same architecture: the answer to R1** |
| `gru − mlp_concat`     | recurrence vs concatenation (R11, R12)           |
| `gru − gru_reversed`   | order as a learned bias                          |
| `gru − gru@reversed`   | order dependence of the trained model            |
| `gru − gru@shuffled`   | use of the history's content                     |
| `gru − stage1`         | the headline comparison, now at a fixed epoch    |

### 4.3 How to read the ladder

| Result                                                          | Conclusion                                                                                                                                                                        |
| --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gru − gru_repeat` > 0, CI excludes 0, and `gru@shuffled` drops | **The GRU uses the history.** The gain is temporal, not extra parameters.                                                                                                         |
| `gru ≈ gru_repeat ≈ mlp_new` > `stage1`                         | The gain comes from re-fitting or capacity, **not** history (the supervisor's worry).                                                                                             |
| `linear_new ≈ mlp_new ≈ gru` > `stage1`                         | Re-fitting a linear head on cancer-vs-benign windows is enough. Stage 1's head is tuned for a mix that includes random lung.                                                      |
| `gru ≈ mlp_concat` > `gru_repeat`                               | History helps, but recurrence is not needed. For 2–3 steps a concatenation does the same. Then either keep the GRU because it handles k = 1–3 with one model (say so), or switch. |
| `gru@reversed` ≪ `gru`                                          | The model learned a direction of change (growth). That is good evidence of temporal learning.                                                                                     |
| everything ≈ `stage1`                                           | History adds nothing measurable at this sample size. Still a valid answer; report the CI bound (section 8.3).                                                                     |

**R11 "Are 3 images enough for a GRU?"** The honest answer is that 2–3 steps are too few for recurrence to be _necessary_. The GRU is justified by convenience (one model for k = 1, 2, 3; weights shared across steps), not by sequence length. Row 6 tests whether this convenience costs or gains anything. Say this in the design-choices section of the report, next to the existing "Why a GRU" paragraph.

### 4.4 The script was checked on synthetic data

On synthetic embeddings where cancers grow (history informative; 694 val windows, 112 cancers, 3 seeds): `gru` 0.929, `gru_repeat` 0.676, `mlp_new` 0.685, `mlp_concat` 0.920, `gru@reversed` 0.263, `gru@shuffled` 0.692, `stage1` 0.770. So `gru − gru_repeat` = +0.249 [+0.201, +0.298]: the ladder finds real history, shows concatenation is nearly as good, and shows the trained model depends on the order.

On synthetic embeddings where history is pure noise: every difference is within ±0.03 and every CI includes 0. The ladder does not invent a history effect. With k = 3 and noisy history, `gru` is even _below_ `gru_repeat` (−0.035), which is what extra noisy inputs do with little data.

### 4.5 What to write in the report (R12)

One paragraph per rung: what it controls for, and the measured Δ with its CI. Replace the claim that the GRU "learns temporal patterns" (sections 4.3 and 6.1 of the report) with the measured `gru − gru_repeat` and `gru − gru@shuffled`.

### 4.6 Added: memorised training embeddings

`stage1_final.pt` was trained on the training participants' patches. Every anchor cube is byte-identical to one of those patches (checked by `step4_check.py`), and snapped earlier cubes are cut at the same positions as step 2 patches. The tracker is therefore **trained on embeddings Stage 1 has memorised** and **evaluated on embeddings it has not seen**. In training, the newest cube alone separates the classes almost perfectly, so the tracker learns to trust it and ignore the history. The very early best epochs (1–26) fit this picture.

- **Check (minutes):** Stage 1 AUC on the newest cube of the _train_ windows vs the val windows. Near 1.0 on train confirms the gap.
- **Fix ("encoder swap", ~1 h GPU):** split the training participants into halves A and B (by patient, stratified). Train Stage 1 on A (`step3_train.py --fraction` already samples patients; add a `--half A/B` option) and on B, 120 epochs each, keeping the last epoch. Then:
     - tracker for encoder A: trained on B's windows embedded by encoder A (unseen by it), evaluated on val embedded by encoder A;
     - the same with A and B swapped;
     - average the two val predictions. The Stage 1 baseline is the average of the two encoders' logits on the newest val cube.
- **Rule:** never mix embeddings from different encoders in one tracker. Each encoder is trained from scratch, so its 128 dimensions mean something different.
- Run the ladder (4.1) on these embeddings too. If the conclusions differ from the `stage1_final.pt` embeddings, the swapped version is the trustworthy one.

### 4.7 Added: a clinical baseline for history

Radiologists judge history mainly as **growth** (Lung-RADS treats growth as a warning sign). The fair "simple use of history" is therefore _size and growth_, not only the Stage 1 score trend. Once size is measured uniformly (section 6.2), add a logistic regression on `[size_new, size_new − size_prev]` to the ladder as row 0. If the GRU does not beat it, the GRU has learned "growth", which is fine, but the report should say so.

---

## 5. Data leakage, and where T2 is used

### 5.1 Where each screening is used (R7)

Put this table in the report: it answers "where do we use T2, where not, and why".

| Experiment                    | Encoder trained on               | Cubes the model sees                                               | How the cube positions were found                                                    | Label from                    | T2 information reaches the evaluation?                                                               |
| ----------------------------- | -------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | ----------------------------- | ---------------------------------------------------------------------------------------------------- |
| Stage 1, val patches          | train patches from T0, T1 and T2 | one cube per lesion per screening (all years)                      | cancer: hindsight box; benign: blob finder on that year's NLST record                | diagnosis during follow-up    | **Yes, through localisation:** precursor boxes were drawn knowing the cancer at T2 or later          |
| Stage 2, k = 1, 2, 3 (anchor) | as above (frozen)                | the last k screenings up to the anchor (T2 for T2-anchored tracks) | walk back from the anchor, snap to known lesions ≤ 15 mm                             | as above                      | Yes: T2 is shown when it is the anchor (by design)                                                   |
| Stage 2, one year early       | as above (frozen)                | T0, T1 only; the anchor T2 is withheld                             | **walked back from the T2 position**, snapped to **hindsight precursor boxes** at T1 | as above                      | **Yes, through localisation and through which tracks exist** (only lesions known at T2 are followed) |
| Sybil comparison              | –                                | the whole scan                                                     | none (Sybil)                                                                         | diagnosis within 1 or 2 years | no                                                                                                   |

The T2 _image_ never enters a one-year-early window. T2 _knowledge_ does: it decides where the T1 cube is cut and which lesions get a track at all. This is acceptable for the question "given the lesion that later became cancer, does its history help?", but not for "could we have flagged it a year earlier?". State that distinction in the report, and run the tests in 5.3.

### 5.2 Leakage paths and their tests

| ID  | Path                                                                                       | Test                                                                                                                                                                                                                                                                                                                                  | Pass criterion                                                                                                                               | Status                                           |
| --- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| L1  | Same patient in two splits                                                                 | assert `patients.pid` unique; splits of `index.csv` and `tracks.csv` equal `patients.csv`                                                                                                                                                                                                                                             | 0 violations                                                                                                                                 | ✅ checked (P6); make it a pytest test           |
| L2  | Cubes after the anchor or after diagnosis                                                  | `tracks.study_yr ≤ anchor_yr`                                                                                                                                                                                                                                                                                                         | 0                                                                                                                                            | ✅ checked (P6)                                  |
| L3  | **Future-informed localisation** (snapping to hindsight boxes)                             | (a) Stratify every Stage 2 AUC and Δ by `source` of the newest cube; (b) metadata-only classifier on `source`, `match`, `edge`, `nearest_mm` available or not; (c) aligned-only tracks (5.3)                                                                                                                                          | (a) Δ similar within strata; (b) report the AUC (now 0.850), and the model must beat it _within_ strata; (c) Δ holds on aligned-only windows | ⚠️ (a)(b) show a strong effect (P2); (c) to do   |
| L4  | **Hindsight centring in Stage 1** (precise boxes vs blob finder)                           | (a) realistic evaluation (`step3_realistic.py`); (b) occlusion test: replace a sphere of radius 8 mm at the centre with −850 HU; cancer scores should drop sharply. Also keep only a 12 mm sphere: the AUC should hold; (c) Grad-CAM on false positives too                                                                           | (a) AUC holds; (b) large drop for cancers when the centre is removed                                                                         | (a) ✅ 46 lesions: 0.987 vs 0.985; (b) (c) to do |
| L5  | **Acquisition carries the label** (annotated series vs thinnest series, kernel, thickness) | (a) random-lung patches: case scan vs control scan, from the Stage 1 score (✅ AUC 0.532) and from a linear probe on their _embeddings_; (b) AUC within thickness 2.0 mm and 2.5 mm only; (c) add `ConvolutionKernel`, `Manufacturer` and "annotated series = thinnest series?" to `scans.csv` in step 1 (metadata only) and stratify | probe AUC CI includes 0.5; stratified AUCs within their CIs                                                                                  | (a) partly ✅                                    |
| L6  | **Test split reused**                                                                      | inventory of every run that read `split == "test"` (P7)                                                                                                                                                                                                                                                                               | disclosed; nothing selected on test                                                                                                          | ⚠️ see P7                                        |
| L7  | **Selection on the evaluation split**                                                      | fixed epochs (section 3); compare best / median / last-10                                                                                                                                                                                                                                                                             | reported number does not depend on choosing the epoch                                                                                        | ⚠️ P3                                            |
| L8  | **Memorised training embeddings**                                                          | section 4.6                                                                                                                                                                                                                                                                                                                           | train vs val gap reported; swap check agrees                                                                                                 | to do                                            |
| L9  | Missing-slice scans in step 2 patches                                                      | re-evaluate Stage 1 without the cubes in `checks/stage2_crop_differs.csv`                                                                                                                                                                                                                                                             | AUC unchanged                                                                                                                                | to do                                            |
| L10 | Normalisation fitted on more than train                                                    | none needed: HU window fixed, BatchNorm statistics from train, `eval()`                                                                                                                                                                                                                                                               | –                                                                                                                                            | ✅ by construction                               |

For L3 (a), a minimal snippet works on any `stage2_pred_*` or `ablation_*_scores.csv`:

```python
early = True                                       # False for windows that end at the anchor
t = pd.read_csv("tracks/tracks.csv").sort_values("study_yr")
t = t[t["study_yr"] < t["anchor_yr"]] if early else t
newest_source = t.groupby("track_id")["source"].last()      # source of the newest cube in the window
w = pd.read_csv("models/stage2_pred_k2_early_val.csv")
w["source"] = w["track_id"].map(newest_source)
for s, g in w.groupby("source"):                   # prints: aligned 201 6 0.867 0.773 / known 60 30 0.891 0.864
    print(s, len(g), int(g["label"].sum()),
          round(roc_auc_score(g["label"], g["tracker"]), 3), round(roc_auc_score(g["label"], g["stage1"]), 3))
```

### 5.3 Should: aligned-only and realistic one-year-early tracks

**Aligned-only.** In `step4_sequences.run_patient` the pre-snap position (`pos` before the `if dist and nearest <= SNAP_MM` block) is already computed. Store it and crop a second cube `<pid>_<no>_T<yr>_aligned.npy` next to the snapped one (about 5 lines). Run it for the **val participants only** (249 have tracks, about 660 downloads, roughly 1 h), embed with `step4_embed.py`, and score the existing tracker and Stage 1 on windows whose earlier cubes are the aligned ones. Then both classes are localised the same way (registration only), as they would be in practice. If the one-year-early Δ survives, L3 is not driving it.

**Realistic one-year-early.** Mirror `step3_realistic.py` one screening earlier: for val participants with a T2 anchor, locate lesions **at T1** with the blob finder on that year's NLST records (`nlst_ctab`), for cases and controls alike. Boxes are used only afterwards, to tell which blob is the cancer. Walk back to T0 and score. Report:

- **Coverage:** how many of the 36 one-year-early cancers had a T1 record the finder could locate. This is a result in itself: it says how often "one year early" was even possible prospectively.
- AUCs and Δ on the located lesions.

### 5.4 Housekeeping

- `step3_gradcam.py`: change `PatchDataset("test")` to `"val"` and `MODEL_DIR / "best.pt"` to `STAGE1_MODEL`.
- Delete `models/test_predictions.csv` (or move it to `models/old/`) so nobody mistakes it for a final result. List it in the report as prior exposure (section 11).

---

## 6. Sizes and differences between images

### 6.1 The problem (R9)

Figure 6.8 shows cancers of 21–51 mm next to benign nodules of 3–6 mm. Across the val split (P1), `size_mm` separates the classes completely. Two things are mixed together:

1. **Measurement:** a cancer's `size_mm` is the longest side of the radiologists' box (`cancer_centres` in step 2), which includes margin. Even precursors that "did not yet look malignant" have boxes of about 28 mm. A benign nodule's `size_mm` is the extent of the blob found, which must lie between 0.5× and 2× the recorded diameter.
2. **Selection:** controls' recorded nodules are mostly 4–8 mm (median 5 mm; the NLST threshold is 4 mm), while cancers near diagnosis are larger.

The CNN never sees the box, so (1) is not a shortcut, but it makes Figure 6.8 misleading. (2) is a real shortcut risk: a 291 k-weight network can reach a high AUC by measuring size. Size is clinically meaningful, so the question is not "is size used?" but **"does the model add anything beyond size?"**

### 6.2 Measure size the same way for every cube

Write `step5_size.py`: for each cube in `patches/` and `tracks/`, in the central 64³:

1. threshold > −400 HU (solid) and, separately, > −600 HU (including part-solid);
2. binary opening with a ball of radius 1 mm (removes thin vessels; the same idea as `find_nodule`);
3. take the connected component that contains the centre voxel, or the nearest one within 6 mm of it; if there is none, size = 0 (no visible lesion);
4. store `diam_long` (longest extent in mm, like `find_nodule`), `volume_ml` (voxel count / 1000) and `diam_equiv = (6·V/π)^(1/3)`.

Check it on the Figure 6.8 grid by eye and on 20 random cubes per class. Save `checks/sizes.csv` (file, both thresholds, three measures).

### 6.3 Tests

| Test                      | How                                                                                                                                                    | Pass / interpretation                                                        |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| Size-only baseline        | AUC of `diam_equiv` alone, cancer vs benign, val, with the patient bootstrap                                                                           | This is the **bar Stage 1 must clear**, not 0.5                              |
| Does the CNN add to size? | Logistic regression fitted on train: `size` vs `size + Stage 1 logit`. Compare val AUCs with a paired bootstrap; also a likelihood-ratio test on train | Δ > 0 with CI excluding 0 means the CNN adds information beyond size         |
| Size-stratified AUC       | Stage 1 AUC within size bins where both classes exist (for example 4–8, 8–12, 12–20 mm, uniform measure)                                               | AUC well above 0.5 _within_ bins                                             |
| Size-matched subset       | Match each cancer to benign nodules of the same size (±2 mm), or restrict to the indeterminate range 6–20 mm for both classes                          | The clinically hard case. Expect a lower AUC; report it as the "fair" number |
| Figure 6.8                | Replace the numbers above the tiles with the uniform measurement, or drop them                                                                         | –                                                                            |

### 6.4 Stage 2: size and growth

Using the same measurement on track cubes: `growth = size_new − size_prev`.

- Add the size + growth logistic baseline to the ladder (4.7).
- Report the GRU's Δ within growth strata (grew > 1.5 mm / stable / shrank). If all the gain sits in "grew", the GRU has mainly learned growth.

### 6.5 Differences between images (R10)

Between years the same patient's scans often differ: in all three years the kernel is the same in only 53.8% of patients, the scanner model in 57.1% (CONTEXT.md 2.4). An embedding change between years can therefore come from the scanner, not from the lesion.

| Test                              | How                                                                                                                          | Interpretation                                                                        |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Embedding drift on stable lesions | For benign tracks whose uniform size changes by < 1 mm: ‖`e_new − e_prev`‖, split by "kernel or thickness changed" vs "same" | Large drift when the kernel changed means the change input partly encodes the scanner |
| Gain by acquisition change        | Tracker Δ within windows where kernel and thickness are unchanged                                                            | The Δ should hold there                                                               |
| Class balance of changes          | Share of windows with a kernel change, cancer vs benign                                                                      | If it differs, acquisition change can carry the label                                 |

This needs the reconstruction kernel per series in `scans.csv` (DICOM `ConvolutionKernel`; step 1 already reads `client.ct_index`, so add the column there).

### 6.6 Could: size-matched controls

The cleanest fix for the size confound is in the data: in step 1, sample controls **stratified by their largest recorded nodule** (`sct_long_dia`), so that benign sizes overlap the cancers' range (≥ 8 mm). Only new controls need step 2 (downloads, within the 50 GB budget). This is a larger change. Mention it as future work if there is no time.

---

## 7. Labels: assumptions and how to test them

### 7.1 The assumptions

|     | Assumption                                                                       | Where              | How it can fail                                                                                                                                                                                                                                                              |
| --- | -------------------------------------------------------------------------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1  | A cube at a boxed site **is cancer**, including precursors on earlier screenings | Table 5.3, label 1 | A precursor may not be malignant yet. The label means "the site of a later confirmed cancer", which is the prediction target, but not "cancer visible now" (report section 7.6)                                                                                              |
| A2  | A recorded nodule in a control **is benign**                                     | Table 5.3, label 0 | "Benign" here is not a radiologist's claim: it means _no lung cancer diagnosis_ during follow-up and _cancer-free ≥ 1 year after the last screening_. It fails if a cancer was present but not yet diagnosed when follow-up ended, or the person died of another cause first |
| A3  | The found blob **is the recorded nodule**                                        | step 2 blob finder | Wrong blob (find rate 86%; hit rate not measured yet). Across years the finder often picks a different blob (benign `nearest_mm` median 51.9 mm)                                                                                                                             |
| A4  | The cancer **existed at the scan**                                               | evaluation         | Only the diagnosis date is known, not when the tumour started                                                                                                                                                                                                                |

### 7.2 Tests

| Test                                | How                                                                                                                                                                                                                                      | Interpretation                                                                                                                                       |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Control follow-up margin** (A2)   | In step 1 also save `canc_free_days`, `scr_days0..2` and `candx_days` to `patients.csv` (metadata only). Re-compute the Stage 1 and Stage 2 val AUCs keeping only controls cancer-free ≥ 2, ≥ 3 and ≥ 4 years after their last screening | If the AUC is stable, undiagnosed cancers among the controls are not driving the results. If it _rises_, some "benign" nodules were probably cancers |
| **Time to diagnosis** (A1, A4)      | For each cancer cube: `candx_days − scr_days<t>`. AUC (vs all benign) in bins < 1 y, 1–2 y, > 2 y                                                                                                                                        | Expect a drop with time, as for precursors (0.918 vs 0.966). This makes the "one year early" story quantitative                                      |
| **Blob-finder hit rate** (A3)       | Two group members independently label 100 random val benign patches: "centre on a nodule of about the recorded size: yes / no / unsure". Report the hit rate and Cohen's κ. Recompute the AUC on agreed hits only                        | Has been an open item since CONTEXT.md 6.5. A low hit rate means part of the benign set is "random lung near a nodule"                               |
| **Label-noise sensitivity** (could) | Flip 5% and 10% of _training_ window labels (both directions) and retrain the tracker over 5 seeds; optionally one Stage 1 run at 10%                                                                                                    | Shows how fragile the conclusions are to wrong labels                                                                                                |

### 7.3 Arguments for the defence (R5)

- **The labels come from outcomes, not opinions.** Every cancer was confirmed, usually by biopsy. "Benign" means no diagnosis during years of follow-up with at least one cancer-free year after the last screening. Radiologists provided _locations_, not labels.
- **Random label errors in the evaluation set make the AUC conservative.** They pull the measured AUC towards 0.5. Non-random errors are what the follow-up-margin test checks.
- **The precursor label is the point of the project.** Predicting what a lesion _will_ become is the longitudinal question. It is reported separately (newest vs precursor) so the reader can see both.
- **What we do not claim:** detection (the model is told where to look), calibrated risk (the score ranks; section 9.3), generalisation beyond NLST (heavy smokers aged 55–74), or performance on lesions nobody had flagged.
- **Missed cancers are the costly error.** Report sensitivity-first operating points (90% and 95% sensitivity), show the cancers the model misses (9.3), and position the model as decision support next to a radiologist, not a replacement.
- **The alternative would need data that does not exist publicly:** yearly scans with pathology for every nodule. NLST plus hindsight boxes is the best available, with known biases that we measure (sections 5–7).

---

## 8. Is it significant?

### 8.1 The current answer

**No.** At the 5% level, no Stage 2 gain is significant on validation (P4: DeLong p = 0.12–0.64; every patient-bootstrap CI includes 0). The headline one-year-early +0.021 uses the best of 300 epochs chosen on the same windows. At a typical epoch the gain is +0.006 to +0.012 (P3). The Stage 1 result is clearly above chance, but has not yet been compared against a uniform size baseline (section 6).

### 8.2 Methods

| Method                                              | Use                                                                                                                    | Notes                                                                                                                            |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **Paired patient bootstrap** (existing `bootstrap`) | primary CI for every Δ AUC                                                                                             | Handles several windows per patient                                                                                              |
| **DeLong test for correlated ROC curves**           | p-value that reviewers recognise                                                                                       | Assumes independent windows. Run it on one window per patient (the newest) as a check, or trust the bootstrap when they disagree |
| **Bootstrap p-value**                               | share of resamples with Δ ≤ 0, × 2                                                                                     | The existing one-year-early run: 93% of resamples favour the tracker, so two-sided p ≈ 0.14, which matches DeLong                |
| **Seeds**                                           | sd of the AUC over 5 seeds                                                                                             | A Δ smaller than the seed sd is noise                                                                                            |
| **Multiple comparisons**                            | one primary hypothesis per stage (9.2); Holm–Bonferroni across the secondary Δs if any of them is claimed as a finding | The ladder alone has 9 comparisons                                                                                               |

DeLong, about 15 lines (it gave the p-values in P4):

```python
from scipy import stats

def delong(y, a, b):
    """Paired DeLong test of AUC(a) - AUC(b). Returns (difference, z, two-sided p)."""
    y = np.asarray(y); pos, neg = y == 1, y == 0
    def parts(s):
        s = np.asarray(s); X, Y = s[pos], s[neg]
        psi = (X[:, None] > Y[None, :]) + 0.5 * (X[:, None] == Y[None, :])
        return psi.mean(), psi.mean(1), psi.mean(0)
    A, Va, Wa = parts(a); B, Vb, Wb = parts(b)
    S = np.cov(np.vstack([Va, Vb])) / pos.sum() + np.cov(np.vstack([Wa, Wb])) / neg.sum()
    z = (A - B) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return A - B, z, 2 * stats.norm.sf(abs(z))
```

Put it in `step3_evaluate.py` next to `bootstrap`, so step 4 and step 5 can import it.

### 8.3 Power: what the data can detect

From the one-year-early CI (−0.007 to +0.055), the standard error of Δ AUC on val is about 0.016 (36 cancers). With 80% power at α = 0.05 two-sided, the **smallest detectable gain is about 0.045**. The standard error shrinks roughly with √(number of cancers), so:

| Gain to detect                    | Cancer windows needed (approx.) | Available                                                                 |
| --------------------------------- | ------------------------------- | ------------------------------------------------------------------------- |
| +0.045                            | ~36                             | val alone                                                                 |
| +0.021 (the best-epoch estimate)  | ~160                            | about what the **whole cohort** has (train 103 + val 36 + the test share) |
| +0.010 (the fixed-epoch estimate) | ~700                            | not available in NLST with boxes                                          |

So the expected result is "not significant", and that is a legitimate finding _if reported with its bound_. Write: "history adds at most +0.0xx AUC one year early (upper 95% limit)" rather than "history does not help".

### 8.4 Could: outer cross-validation for more power

To evaluate on more than 36 cancers without touching test: 5 outer folds over train + val participants (stratified, by patient). Within each outer fold, use the encoder swap of 4.6 on the remaining participants (two encoders on halves, each tracker trained on the half its encoder has not seen), then predict the held-out fold. Pooling the out-of-fold predictions gives about 139 one-year-early cancer windows instead of 36 (SE about 0.008). Cost: 10 Stage 1 trainings on 40% of the data, about 20 min each, so 3–4 h of GPU time, plus small changes to `step3_train.py` (`--fold`, keep the last epoch). Note the different estimand: Stage 1 is then trained on 40% of the data, so it is weaker than `stage1_final.pt`, and the history may help more. Report it as a supporting analysis.

---

## 9. What "good results" means

### 9.1 Reference points (R6)

A number is "good" only relative to a reference. Every results table should include the relevant ones:

| Reference                                                             | For                                                 | Source           |
| --------------------------------------------------------------------- | --------------------------------------------------- | ---------------- |
| Chance (0.5)                                                          | sanity                                              | –                |
| Metadata only (`source`, `match`, year, slice thickness, slice count) | shows how much the label leaks through the pipeline | section 5        |
| **Size only (uniform measurement)**                                   | Stage 1                                             | 6.3              |
| **Stage 1 on the same windows**                                       | Stage 2                                             | existing         |
| **Size + growth**                                                     | Stage 2                                             | 4.7, 6.4         |
| Score trend (existing logistic baseline)                              | Stage 2                                             | existing         |
| Sybil on the same scans                                               | context only (different task)                       | report Table 7.3 |

### 9.2 Hypotheses to write down before the final run

- **H1 (Stage 1):** on test, cancer vs benign, the Stage 1 AUC exceeds the size-only AUC (paired bootstrap CI of the difference excludes 0).
- **H2 (Stage 2, primary):** on test, in one-year-early windows, `gru − gru_repeat` > 0 at a fixed epoch, seed-averaged (CI excludes 0).
- Secondary and descriptive: anchor settings, k = 3, every other rung of the ladder, subgroups (size, precursor, solid / subsolid, anchor year, `source`).

### 9.3 Metrics beyond AUC

| Metric                                               | Why                                                                                                                                                                                                                                                |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Specificity at 90% **and 95%** sensitivity           | Missed cancers are the costly error (R5)                                                                                                                                                                                                           |
| Sensitivity at 90% specificity                       | The false-alarm-first view                                                                                                                                                                                                                         |
| Average precision (PR-AUC)                           | Cancers are a minority (8% of tracks, 10–14% of evaluation windows)                                                                                                                                                                                |
| **Error analysis**                                   | At the 90%-sensitivity threshold, list the missed cancers and the highest-scoring benign nodules. Show grids (`step2_check.save_grid`). Categorise them: precursor with no visible lesion, subsolid, next to the chest wall, tiny, wrong blob      |
| Calibration (only if the report keeps risk language) | Section 6.8.2 calls the sigmoid output a probability and "lung cancer risk", but Table 1 says the score is not calibrated. Either change the wording (recommended) or add Platt scaling on val and a reliability plot with the Brier score on test |

---

## 10. Hyperparameters: value, source and reason

"Library default" means we kept PyTorch's or scikit-learn's default. "Convention" means a common choice from the literature. "Manual" means chosen by us without a search. "Tuned on val" means chosen after looking at validation results. No automatic search (grid search, Optuna) was used, except the small grid in `step3_experiments.py`. Say so in the report: it limits overfitting to the validation set.

| Hyperparameter             | Value                                        | Source                                                     | Reason                                                       | Sensitivity test                                         |
| -------------------------- | -------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------- |
| Controls per case          | 3                                            | manual                                                     | precision depends mainly on the number of cases; disk budget | – (argue)                                                |
| Control cancer-free margin | ≥ 365 days after the last screening          | manual                                                     | at least one screening interval of follow-up                 | 2 / 3 / 4 years (7.2)                                    |
| Nodule definition          | NLST code 51 (non-calcified, ≥ 4 mm)         | trial definition                                           | –                                                            | –                                                        |
| Split / seed               | 70/15/15 by patient, seed 42                 | convention / arbitrary                                     | –                                                            | seeds 42–46 for the models                               |
| Series choice              | thinnest; the annotated series for cases     | following Sybil                                            | boxes are pixel positions in that series                     | L5 stratification                                        |
| Stored / seen cube         | 72 / 64 mm                                   | manual                                                     | 46 mm receptive field; ±4 mm shift                           | – (the largest cancers, 46–51 mm, barely fit; say so)    |
| HU window                  | −1000 to 400                                 | convention (lung window)                                   | –                                                            | –                                                        |
| Lung mask                  | < −400 HU, components > 200 ml               | manual                                                     | –                                                            | eye check                                                |
| Blob finder                | ±15 mm slab, opening radius d/4, size 0.5–2× | manual                                                     | removes vessels, keeps round blobs                           | hit rate (7.2)                                           |
| Random-lung point          | 1 per scan, ≥ 30 mm from lesions             | manual                                                     | easy negatives                                               | –                                                        |
| Architecture               | 4 blocks, 16→128 channels, 3³ kernels, GAP   | convention (VGG-style), size manual                        | few positives (C2)                                           | –                                                        |
| BatchNorm momentum / eps   | 0.1 / 1e-5                                   | library default                                            | –                                                            | –                                                        |
| Weight initialisation      | Kaiming-uniform                              | library default                                            | –                                                            | seeds                                                    |
| Dropout (Stage 1)          | 0.3                                          | manual (usual range 0.2–0.5)                               | –                                                            | –                                                        |
| Optimiser                  | Adam, lr 1e-3, betas (0.9, 0.999)            | library default                                            | –                                                            | cosine schedule (`step3_experiments.py`)                 |
| Batch size                 | 32                                           | manual                                                     | GPU memory                                                   | –                                                        |
| Epochs (Stage 1)           | 120                                          | **tuned on val** by eye (40 → 80 → 120, dashboard history) | – (confounded with more data, CONTEXT.md 6.4)                | `step3_experiments.py --only epochs`                     |
| Class weight               | N−/N+ ≈ 9.7                                  | formula                                                    | balance                                                      | –                                                        |
| Augmentation               | ±4 mm shift, flips p = 0.5, axial 90° turns  | manual                                                     | few positives; stops "centred = cancer"                      | –                                                        |
| Model selection            | best val AUC epoch                           | manual                                                     | –                                                            | report the last-10 mean (0.952) next to the best (0.962) |
| Template / search / snap   | 48 / 20 / 15 mm                              | manual                                                     | validated against the boxes (median error 4.9 mm)            | **snap 0 / 10 / 15** (5.3)                               |
| Augmented embeddings       | 8                                            | manual                                                     | –                                                            | –                                                        |
| GRU hidden size            | 64                                           | manual                                                     | –                                                            | 16 / 32 / 64 / 128                                       |
| Input dropout (Stage 2)    | 0.2                                          | manual                                                     | –                                                            | –                                                        |
| Change input               | on                                           | manual, tested on synthetic data                           | –                                                            | `--plain` (done)                                         |
| Stage 2 optimiser          | Adam lr 1e-3, weight decay 1e-4, batch 64    | lr library default, weight decay manual                    | –                                                            | –                                                        |
| Stage 2 epochs             | 300 with best-val selection                  | manual                                                     | –                                                            | **fixed 50 vs 300** (section 3)                          |
| Bootstrap resamples        | 2,000                                        | convention (≥ 1,000)                                       | –                                                            | –                                                        |
| Operating point            | 90% sensitivity                              | clinical convention                                        | –                                                            | add 95%                                                  |

---

## 11. Final test-set protocol

1. **Freeze** every decision: models, epochs, seeds, baselines, size measurement, the primary hypotheses (9.2). Commit them with a tag, for example `git tag pre-test`.
2. **Disclose prior exposure** in the report: the early `step3_train.py --test` run (62 patches), the "test split only" row of Table 7.3, and `step3_gradcam.py` reading test. None of these chose the final model.
3. Run once, in this order: `step3_evaluate.py --test`; size baselines on test; `step4_tracker.py --scans k --test` for the declared settings; `step5_ablation.py --scans 2 --early --test` (primary) and the declared secondary settings.
4. Report every pre-declared number, including the ones that do not favour the GRU.
5. If something is changed after seeing test, say so, and treat test as a second validation set from then on.

---

## 12. Code-level tests (pytest)

Fast tests that protect the pipeline from silent bugs. Put them in `tests/` and run `python -m pytest -q`. Data tests skip themselves when the CSVs are missing.

| Test                                                  | Asserts                                                                                          |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `test_splits_disjoint`                                | `patients.pid` unique; the splits of `index.csv` and `tracks.csv` match `patients.csv`           |
| `test_no_future_cubes`                                | `tracks.study_yr ≤ anchor_yr`; label constant within a track                                     |
| `test_windows_have_exactly_k_screenings_oldest_first` | `make_windows` gives exactly k rows per window, in time order                                    |
| `test_early_windows_never_contain_the_anchor`         | `--early` windows end before the anchor; tracks that are too short are skipped                   |
| `test_weight_counts`                                  | PatchCNN 291,345; Tracker 61,889 / 37,313; matched MLPs within 1%                                |
| `test_views`                                          | the ablation's `new`, `repeat` and `reversed` rearrange screenings correctly                     |
| `test_centre_crop`                                    | `PatchDataset(augment=False)` returns `cube[4:68, 4:68, 4:68]`                                   |
| `test_spec_at_sens`                                   | a toy case with a known answer                                                                   |
| `test_bootstrap_keeps_patients_together`              | every resample contains all or none of each patient's rows                                       |
| `test_stage1_frozen`                                  | `load_stage1()` is in `eval()` mode and no parameter has `requires_grad`                         |
| `test_embeddings_match_tracks`                        | `embeddings.npz["files"]` equals `tracks.csv["file"]`                                            |
| `test_claims_traceable`                               | every `source_file` in `results/claims.csv` exists and contains the claimed value (section 14.6) |

Example (these four pass against `step4_tracker.py` and the attached `step5_ablation.py`):

```python
import pandas as pd, torch
from step4_tracker import Tracker, make_windows
from step5_ablation import MLP, matched_width, n_weights, view

def toy_tracks():
    """One cancer track over T0-T2, one benign track over T1-T2 (anchor T2 for both)."""
    rows = [(tid, pid, lab, 2, yr, "val") for tid, pid, lab, yrs in
            [("a", 1, 1, (0, 1, 2)), ("b", 2, 0, (1, 2))] for yr in yrs]
    return pd.DataFrame(rows, columns=["track_id", "pid", "label", "anchor_yr", "study_yr", "split"])

def test_windows_have_exactly_k_screenings_oldest_first():
    t = toy_tracks(); info, rows = make_windows(t, k=2, early=False)
    assert rows.shape == (2, 2)
    assert (t.loc[rows[:, 0], "study_yr"].values < t.loc[rows[:, 1], "study_yr"].values).all()

def test_early_windows_never_contain_the_anchor():
    t = toy_tracks(); info, rows = make_windows(t, k=2, early=True)
    assert list(info["track_id"]) == ["a"]
    assert (t.loc[rows.ravel(), "study_yr"] < t.loc[rows.ravel(), "anchor_yr"]).all()

def test_weight_counts():
    assert n_weights(Tracker(plain=False)) == 61_889 and n_weights(Tracker(plain=True)) == 37_313
    assert abs(n_weights(MLP(256, matched_width(256, 37_313))) - 37_313) / 37_313 < 0.01

def test_views():
    x = torch.arange(24.).reshape(2, 3, 4)
    assert torch.equal(view(x, "new")[:, 0], x[:, -1])
    assert view(x, "repeat").shape == x.shape and torch.equal(view(x, "repeat")[:, 0], x[:, -1])
    assert torch.equal(view(x, "reversed")[:, 0], x[:, -1])
```

The existing **overfit checks** (`step3_train.py --overfit`, `step4_tracker.py --overfit`) stay as the "does it learn at all" tests.

---

## 13. Run order and time budget

| Phase | What                                                                                                    | Where                                                          | Time          |
| ----- | ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ------------- |
| A     | pytest; leakage audit on the CSVs (L1–L3, L5a, L6); stratified AUC by `source`                          | laptop                                                         | 1 h           |
| B     | `step5_ablation.py` for early k2 (primary), k2, k3, early `--plain`, early `--epochs 300`               | school PC (needs `tracks/embeddings.npz`, which is not in git) | ~1 h in total |
| C     | `step5_size.py`; size-only, size + score, size-matched; size + growth row in the ladder                 | school PC (needs `patches/`, `tracks/`)                        | 2 h           |
| D     | Step 1 metadata additions (kernel, manufacturer, follow-up days); label and acquisition stratifications | school PC (metadata only)                                      | 2 h           |
| E     | Train vs val embedding check; encoder swap (2 × Stage 1 at 50%), then the ladder on swapped embeddings  | school PC GPU                                                  | 1.5 h         |
| F     | Aligned-only val tracks; realistic one-year-early                                                       | school PC, downloads                                           | 2–3 h         |
| G     | Blob-finder hit rate (two raters); error analysis grids                                                 | people                                                         | 2 h           |
| H     | (Could) outer cross-validation; label-noise injection; occlusion test; size-matched controls            | school PC                                                      | 4 h+          |
| I     | Freeze, tag, run the test protocol (section 11)                                                         | school PC                                                      | 1 h           |

Run `report_outputs.py` after every phase, so `results/` always shows the latest runs (section 14).

---

## 14. Output

**This section is written for the LLM (or person) that implements and runs the tests in this file.** It says what to produce and how to format it, so that every result can go straight into the LaTeX report and every number in the report can be traced back to a file. Read it before running anything.

### 14.1 Folder layout

The scripts keep writing their raw files where they do now (`models/`, `checks/`). Everything meant for the report is then built in `results/` by **one script, `report_outputs.py`**, which reads only those raw CSV/JSON files. Never type a number into a table by hand: after any rerun, `python report_outputs.py` must rebuild every table, figure and number.

```
results/
  RESULTS.md             one entry per test (14.5), then "Deviations" and "Code changes"
  claims.csv             every number the report quotes, with where it came from (14.6)
  run_log.csv            one row per script run (14.7)
  tables/<id>.csv        machine-readable, unrounded
  tables/<id>.tex        booktabs LaTeX, ready for \input{}
  figures/<id>.pdf       vector, for the report
  figures/<id>.png       200 dpi preview
  figures/<id>.csv       exactly the data that is plotted
  report_text/<id>.md    a draft paragraph for the report (14.8)
  synthetic/             anything computed on synthetic data, never mixed with real results
  test/                  the same layout, ONLY for the final test run (section 11)
```

`<id>` is `s<section>_<slug>` after the section of this file that defines the test, for example `s4_ladder_k2_early`, `s5_t2_usage`, `s6_size_only`, `s8_significance`.

### 14.2 Required outputs and where they go in the report

Report locations refer to `P5_2.pdf`.

| `<id>`                                  | Type   | Content                                                                                                                                                      | Report location                                           | Replaces or adds                                  |
| --------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- | ------------------------------------------------- |
| `s2_prechecks`                          | table  | P1–P7 recomputed from the current files                                                                                                                      | 7.6 and a new "threats to validity" paragraph             | adds                                              |
| `s4_ladder_<setting>`                   | table  | per model: weights, AUC mean ± sd over seeds, AUC and spec @ 90% sens of the seed-averaged score; then the 9 paired Δ with 95% CI                            | 7.4                                                       | **replaces the best-epoch numbers of Table 7.2**  |
| `s4_ladder_forest`                      | figure | the 9 Δ with CIs as a forest plot, one panel per setting, vertical line at 0                                                                                 | 7.4                                                       | next to or instead of Figure 7.4                  |
| `s4_curves_<setting>`                   | figure | evaluation AUC per epoch for `gru`, `gru_repeat`, `mlp_concat` (mean over seeds, band = ±1 sd), Stage 1 as a dashed line, a vertical line at the fixed epoch | 7.4                                                       | adds                                              |
| `s4_memorisation`                       | table  | Stage 1 AUC on train vs val windows; the ladder on encoder-swap embeddings                                                                                   | 7.4                                                       | adds                                              |
| `s5_t2_usage`                           | table  | the table of section 5.1, final wording                                                                                                                      | 6.7                                                       | adds                                              |
| `s5_leakage`                            | table  | L1–L10: test, number, status                                                                                                                                 | new subsection "Leakage and shortcut checks" in chapter 7 | adds                                              |
| `s5_source_strata`                      | table  | AUC and Δ by `source` of the newest cube, per setting                                                                                                        | same                                                      | adds                                              |
| `s5_aligned_only`, `s5_realistic_early` | table  | coverage, AUCs, Δ                                                                                                                                            | same                                                      | adds                                              |
| `s6_size_dist`                          | figure | uniform size per class (cancer newest, precursor, benign), violin or histogram                                                                               | 6.6 or 7.3                                                | adds                                              |
| `s6_fig68`                              | figure | Figure 6.8 regenerated with the uniform size above each tile                                                                                                 | 6.6                                                       | **replaces Figure 6.8**                           |
| `s6_size_tests`                         | table  | size only, size + score, size-stratified AUCs, size-matched AUC                                                                                              | 7.3                                                       | adds rows to Table 7.1                            |
| `s6_growth`                             | table  | the size + growth baseline as a ladder row; Δ by growth stratum                                                                                              | 7.4                                                       | adds                                              |
| `s6_acquisition`                        | table  | embedding drift by kernel change; Δ in windows with unchanged acquisition                                                                                    | 7.6                                                       | adds                                              |
| `s7_labels`                             | table  | follow-up margin, time to diagnosis, hit rate with κ, label noise                                                                                            | 7.6                                                       | expands 7.6                                       |
| `s8_significance`                       | table  | per headline comparison: Δ, CI, bootstrap p, DeLong p, seed sd, smallest detectable Δ                                                                        | 7.4                                                       | adds                                              |
| `s9_metrics`                            | table  | spec @ 90% and 95% sens, sens @ 90% spec, average precision, for every headline model                                                                        | 7.3, 7.4                                                  | adds columns                                      |
| `s9_errors`                             | figure | grid of missed cancers and top false positives, each tile labelled with its category                                                                         | 7.3                                                       | adds                                              |
| `s10_hyperparameters`                   | table  | section 10, with the final values                                                                                                                            | appendix                                                  | adds                                              |
| `test/…`                                | all    | the pre-declared final numbers (section 11)                                                                                                                  | chapter 7                                                 | become the headline numbers only after section 11 |

### 14.3 Numbers and wording

| Quantity                                        | Format                                          | Example                 |
| ----------------------------------------------- | ----------------------------------------------- | ----------------------- |
| AUC                                             | 3 decimals                                      | 0.945                   |
| 95% CI                                          | square brackets, same decimals as the estimate  | 0.945 [0.920, 0.967]    |
| Δ AUC                                           | signed, 3 decimals, always "model − comparison" | +0.021 [−0.007, +0.055] |
| mean ± sd over seeds                            | 3 decimals                                      | 0.936 ± 0.004           |
| Specificity / sensitivity at an operating point | 2 decimals                                      | 0.85                    |
| p-value                                         | 2 decimals, or "< 0.001"                        | 0.14                    |
| Counts                                          | thousands separator                             | 10,749                  |
| Sizes                                           | mm, 1 decimal                                   | 5.0 mm                  |

- Keep full precision in every CSV. Round only when writing `.tex`, `RESULTS.md` and `report_text/`. Compute every Δ from unrounded values.
- **Every table caption and figure caption states:** split; number of windows or patches, cancers and participants; fixed epoch count; number of seeds; and the CI method ("paired 95% participant bootstrap, 2,000 resamples"). `step5_ablation.py` writes these counts into `*_summary.csv` and `*_pairs.csv`.
- A best-epoch number is never a result. If one is shown, label it "best epoch (optimistic)".
- Use the report's terms (its Table 1): _participant_ (not patient), _cancer score_ (not probability or risk), _cancer site_, _benign nodule_, _random lung_, _track_, _window_, _anchor_, _one year early_, _Stage 1_, _tracker_. British spelling, as in the report.
- Setting names as in Table 7.2: "1 screening (sanity)", "2 screenings", "3 screenings", "3, no change input", "2, one year early".
- Model names in tables and figures:

| Code           | In the report                        |
| -------------- | ------------------------------------ |
| `stage1`       | Stage 1 (newest cube)                |
| `linear_new`   | Linear head, newest cube             |
| `mlp_new`      | MLP, newest cube                     |
| `gru_repeat`   | GRU, newest cube repeated            |
| `gru`          | Tracker (GRU)                        |
| `gru_reversed` | GRU, reversed order (retrained)      |
| `mlp_concat`   | MLP, concatenated embeddings         |
| `gru@reversed` | Tracker, order reversed at test time |
| `gru@shuffled` | Tracker, history from another lesion |
| `trend`        | Score trend                          |
| `size_growth`  | Size + growth                        |

### 14.4 LaTeX tables and figures

**Tables:** `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), no vertical lines, numbers right-aligned, `\label{tab:<id>}`. Write negative numbers in math mode (`$-0.007$`) so the minus sign matches the report, and escape `%`, `_` and `&`. The caption comes first and is complete on its own. Template (angle brackets are placeholders):

```latex
\begin{table}[htbp]
  \centering
  \caption{Does the tracker use the history? <Setting>, validation split: <n> windows
    (<n> cancers, <n> participants). AUC as mean $\pm$ sd over <s> seeds at a fixed <e> epochs;
    $\Delta$ on seed-averaged scores with paired 95\% participant-bootstrap intervals
    (2,000 resamples).}
  \label{tab:s4_ladder_<setting>}
  \begin{tabular}{lrcc}
    \toprule
    Model & Weights & AUC & Spec.\ at 90\% sens. \\
    \midrule
    Stage 1 (newest cube) & 129 & <0.000> & <0.00> \\
    ... \\
    \bottomrule
  \end{tabular}
\end{table}
```

The paired differences get their own table directly below (`Comparison & What it isolates & $\Delta$ AUC [95\% CI]`), in the order of `PAIRS` in `step5_ablation.py`, with the history row (`gru − gru_repeat`) in bold.

**Figures:** matplotlib, saved as vector PDF plus a PNG preview, with the plotted data next to them as CSV.

- Width: full text width (about 15 cm; check with `\the\textwidth`) or half width. Font 8–9 pt, serif, `pdf.fonttype = 42`. No title inside the image: the caption carries it.
- Colours as in Figure 6.8: cancer site **blue**, benign nodule **orange**, random lung **green**. Stage 1 is a grey dashed line everywhere, the tracker a solid line. The same model gets the same colour in every figure.
- Panels lettered **a**, **b**, **c** (bold, top left), each with a short panel title, as in Figures 6.2 and 7.3.
- Confidence intervals as error bars or shaded bands; forest plots get a vertical line at Δ = 0.

### 14.5 `RESULTS.md`: one entry per test

```markdown
### s4_ladder_k2_early: does the tracker use the history? (one year early)

- Requirement: R1, R2 (supervisor); TESTING.md section 4
- Status: PASS | FAIL | INCONCLUSIVE | NOT RUN (reason)
- Data: val, 261 windows (36 cancers, 166 participants); fixed 50 epochs; seeds 42–46; commit <hash>
- Pass criterion (from TESTING.md): gru − gru_repeat > 0 with the CI excluding 0 → met / not met
- Key numbers: gru − gru_repeat +0.000 [..]; gru − gru@shuffled +0.000 [..]; gru − stage1 +0.000 [..]
- Interpretation: the matching row of the table in section 4.3, quoted
- Files: results/tables/s4_ladder_k2_early.tex, results/figures/s4_ladder_forest.pdf
- Report: section 7.4, replaces Table 7.2; draft text in results/report_text/s4_ladder_k2_early.md
- Caveats: e.g. 36 cancers, smallest detectable Δ ≈ 0.045
```

Status meanings: **PASS** = the pass criterion in this file is met; **FAIL** = clearly not met (for example the CI excludes 0 in the wrong direction, or a leakage check finds a leak); **INCONCLUSIVE** = the CI includes both "met" and "not met"; **NOT RUN** = with the reason and what is needed.

`RESULTS.md` starts with a summary table (`id | status | key number | report location`) and ends with two sections:

- **Deviations:** everything done differently from this file (other epochs, skipped seeds, changed thresholds), each with the reason.
- **Code changes:** file, function, what changed and why. The report's implementation chapter needs this list.

### 14.6 `claims.csv`: every number in the report, traceable

One row per number the report will quote:

| Column                            | Example                                                                             |
| --------------------------------- | ----------------------------------------------------------------------------------- |
| `claim_id`                        | `s4_hist_early`                                                                     |
| `report_location`                 | 7.4, Table \ref{tab:s4_ladder_k2_early}                                             |
| `claim`                           | One year early, the history adds +0.000 AUC [..] over the same GRU without history. |
| `value`, `ci_lo`, `ci_hi`         | unrounded                                                                           |
| `n`, `n_cancer`, `n_participants` | 261, 36, 166                                                                        |
| `split`                           | val                                                                                 |
| `source_file`                     | `models/ablation_k2_early_e50_val_pairs.csv`                                        |
| `script`, `commit`                | `step5_ablation.py`, `<hash>`                                                       |

Every number in `RESULTS.md`, `report_text/` and the `.tex` tables must match a row here exactly. A number without a row does not go in the report.

### 14.7 `run_log.csv`

One row per script run: `time`, `commit` (`git rev-parse --short HEAD`, plus `dirty` if there are uncommitted changes), `command` (exactly as run), `split`, `seeds`, `epochs`, `minutes`, `outputs` (files written), `notes`.

### 14.8 Draft report text

For each `<id>`, write one paragraph of at most 120 words in `results/report_text/<id>.md`:

1. what was tested and why (one sentence, naming the supervisor's concern where there is one);
2. the result, with its CI and counts;
3. the interpretation, taken from the "how to read" tables in this file (sections 4.3, 5.2, 6.3, 8.1);
4. the main limitation.

Past tense for what was done, present tense for what the results show. Refer to tables and figures with `\ref{tab:<id>}` and `\ref{fig:<id>}`. State a null result as a bound ("history adds at most +0.0xx AUC one year early") rather than as "no effect". Claim nothing the numbers do not show.

### 14.9 Honesty rules

- If a test cannot run (embeddings or cubes missing, no GPU, downloads failing), mark it **NOT RUN** with the reason. Never fill `results/` with synthetic or made-up numbers. Synthetic checks go to `results/synthetic/` and say so in every caption.
- Do not read the test split outside section 11. Test outputs go only to `results/test/`.
- Report every pre-declared comparison, including the ones that go against the GRU, with the same prominence.
- If a result contradicts a sentence in the current report, say which sentence in the `RESULTS.md` entry.

### 14.10 The final reply

When the work is done, end with a short message containing:

1. the summary table from `RESULTS.md` (`id | status | key number | report location`);
2. the three findings that change the report's conclusions most;
3. the list of report tables and figures to replace or add, with their new files;
4. everything NOT RUN, and what is needed to run it.

---

## 15. Open items

- **R14, the Q1 paper Peter sent on Discord:** not identified here. When someone reads it, add any evaluation ideas to the relevant section. Check in particular whether it compares against a single-timepoint model on the _same_ lesions, how it handles different scanners between years, and how it tests significance.
- **Generalisation:** section 3.3 of the report says "This is what we want to test using xx dataset". Either name an external dataset and add it to this plan, or remove the sentence and state that all claims are limited to NLST.
- **Report text that these tests will change:** Figure 6.8's sizes (6.1); "probability" and "risk" wording in 6.8.2 (9.3); Table 7.2's best-epoch numbers (P3); "the GRU learns temporal patterns" (4.5); the T2 usage table (5.1); the Grad-CAM split (5.4).
