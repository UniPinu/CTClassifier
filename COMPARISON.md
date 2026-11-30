# COMPARISON.md: our model against Sybil

A rough comparison of our Stage 1 and Stage 2 models with **Sybil** (Mikhael et al., JCO 2023, [repository](https://github.com/reginabarzilaygroup/Sybil)), run on the same CT scans. Nothing was retrained and no output was changed.

## Conclusion

1. **Given the lesion's location, our model ranks cancer scans at least as well as Sybil**: AUC 0.980 [0.956, 0.996] against 0.929 [0.861, 0.985] for cancer within 1 year. The difference, +0.051 [−0.001, +0.113], is not clearly above 0 with 29 cancer scans.
2. **That is not a like-for-like win.** Our model is handed the cancer's exact position, from boxes drawn by radiologists who knew the outcome. Sybil gets the whole scan and no hint.
3. **Without the boxes, we lose clearly.** When our validation cancers are located from the trial's own records, like the controls, AUC drops to 0.712 [0.496, 0.889] against 0.925 [0.809, 0.996] for Sybil (13 cancers), and to 0.515 against 0.905 if missed cancers count against us (18 cancers).
4. **The bottleneck is finding the lesion, not judging it.** On the 34 of 85 validation cancer scans where our locator hit the cancer, our AUC is 0.984 [0.973, 0.994]. Those are probably the easier, solid cancers, because the blob finder only sees solid nodules.

In short: our small model is a strong *lesion classifier*; Sybil is a *screening model* that needs no lesion position. The two answer different questions.

## How the comparison works

| | Ours | Sybil |
|---|---|---|
| Input | 64 mm cube around a **given** lesion | whole low-dose CT |
| Output | cancer or not, for that lesion | risk of cancer within 1 to 6 years |
| Size | 291,345 weights | ensemble of 5 networks with a 3D ResNet-18 backbone (about 33 M weights per network, see `CONTEXT.md`) |
| Trained on | NLST, our cohort (cancers with a box, controls with a nodule) | NLST, 28,162 scans |

To compare them without changing our output, we use **one number per scan**:

* **Ours:** the highest Stage 1 score of the scan's known lesions (Stage 2: the highest tracker score).
* **Sybil:** its 1-year risk for the 1-year question, its 2-year risk for the 2-year question.
* **Question:** does the score rank scans of people diagnosed within 1 (or 2) years above scans of people who were not? A cancer scan counts only if the diagnosis came within that time; other scans of cancer patients are left out. Controls were never diagnosed and were cancer-free for at least 1 year after their last scan (2 years after the scan, for the 2-year question).
* **Metric:** AUC with a 95% CI from 2,000 resamples of whole patients. The difference uses the same resamples for both models.

### Which patients

Sybil was trained on NLST, so scoring our whole test set with it would be unfair: it would have seen many of those patients. Its own code assigns the **Ardila et al. (Nature Medicine 2019) test patients** to its test split, and that list is public ([supplementary data, MOESM5](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-019-0447-x/MediaObjects/41591_2019_447_MOESM5_ESM.xlsx)). Sybil never trained on them. (The list has 2,347 patients and the paper reports 2,328, so a few were probably dropped when Sybil was built.)

| | Patients | Cancer patients |
|---|---|---|
| Our cohort | 2,320 | 580 |
| ... of which in Sybil's test split | 328 | 84 |
| ... and in **our** validation or test split, with a lesion patch | 99 | 28 |

The 99 patients (105 before requiring a lesion patch) are **unseen by both models**, so this is the main comparison. Note that our frozen Stage 1 model was chosen on the validation split, so its validation numbers are slightly optimistic; the "test split only" row below is clean.

The Sybil weights are the published ensemble. Its implementation reproduced the reference scores of its own regression test exactly before we used it. All 600 scans of the 328 patients were scored, with no failures.

## Results

### Main comparison: scans neither model was trained on

| Comparison | Scans (cancer) | Ours | Sybil | Ours − Sybil |
|---|---|---|---|---|
| **Within 1 year, per scan** | 171 (29) | 0.980 [0.956, 0.996] | 0.929 [0.861, 0.985] | +0.051 [−0.001, +0.113] |
| Within 2 years, per scan | 177 (35) | 0.970 [0.940, 0.990] | 0.898 [0.827, 0.961] | +0.072 [+0.008, +0.139] |
| Within 1 year, newest scan per patient | 99 (28) | 0.981 [0.957, 0.997] | 0.932 [0.858, 0.987] | +0.049 [−0.001, +0.115] |
| Within 1 year, our test split only | 88 (11) | 0.995 [0.980, 1.000] | 0.961 [0.898, 1.000] | +0.034 [+0.000, +0.091] |
| Stage 2 tracker, 2 screenings | 99 (13) | 0.987 [0.963, 1.000] | 0.980 [0.951, 0.998] | +0.006 [−0.023, +0.037] |

*Ours* is Stage 1 except in the last row. There, Stage 1 on the same scans gets 0.989 [0.970, 1.000]. **Sybil and our tracker are level on the scans where the patient had earlier screenings.**

Sybil's 1-year risk is exactly 0 for 23 of the 171 scans, so many pairs are tied. Using its 6-year risk instead changes little: 0.936 [0.877, 0.985].

The two scores are only moderately correlated (Spearman 0.54), which suggests they use partly different information.

### Without telling our model where the cancer is

Our cancer positions come from Sybil's own boxes (drawn in hindsight). `step3_realistic.py` located the **validation** cancers the way the controls were located: the blob finder on the trial's own records. Whatever nodule it returns for a scan is scored, including wrong ones. This is the closest to a fair fight that the existing data allows. It is still not whole-scan detection: the records come from a radiologist who read the scan. A scan with no nodule found could not be scored.

| Validation cancers and controls | Cancer scans | Ours, no boxes | Sybil |
|---|---|---|---|
| Sybil-clean, only scans with a nodule found | 13 | 0.712 [0.496, 0.889] | 0.925 [0.809, 0.996] |
| Sybil-clean, scans without a nodule scored lowest | 18 | 0.515 [0.299, 0.703] | 0.905 [0.790, 0.989] |
| All validation, only scans with a nodule found (our model only) | 58 | 0.831 [0.760, 0.894] | – |
| All validation, scans without a nodule scored lowest (our model only) | 85 | 0.567 [0.477, 0.661] | – |
| All validation, scans where the finder hit the cancer (our model only) | 34 | 0.984 [0.973, 0.994] | – |

The finder returned a nodule on 58 of 85 cancer scans, and the cancer itself on 34. The all-validation row with boxes is 0.960 [0.940, 0.977] for the same scans.

### Specificity at 90% sensitivity

The share of control scans that would *not* be flagged while catching 90% of the cancer scans. With so few cancers these numbers jump around, so treat them as indicative.

| | Ours (Stage 1, with boxes) | Sybil |
|---|---|---|
| Within 1 year, per scan | 0.89 | 0.68 |
| Within 1 year, newest scan per patient | 0.87 | 0.90 |

The two rows rank the models in opposite order, most likely because there are so few cancers.

### Each model alone, on everything it has not seen

These are different patients, so the numbers are **not a head-to-head**.

| | Scans (cancer) | AUC |
|---|---|---|
| Ours, all validation and test patients | 1,110 (174) | 0.967 [0.955, 0.978] |
| Sybil, all its test patients in our cohort | 553 (86) | 0.929 [0.886, 0.965] |
| Sybil, published, NLST test set (6,282 scans), 1 year | | 0.92 [0.88, 0.95] |

Sybil on our cohort (0.929) matches its published 0.92. Our cohort is not a random screening population, though: every control has a nodule and only boxed cancers are included. The numbers are comparable only within this document.

## What limits this comparison

| Limit | Effect |
|---|---|
| **Our model is told where the lesion is.** | The main reason ours is ahead in the first table. The no-boxes rows show the size of it. |
| **Small numbers.** 28 cancer patients in the clean set. | Wide intervals; most differences include 0 or nearly do. Read the AUCs as "roughly 0.93" and "roughly 0.98", not to the third decimal. |
| **Only boxed cancers and nodule-bearing controls.** | Easier than real screening in some ways (every cancer has an annotated spot), harder in others (no nodule-free lungs). It is not a screening-population estimate. |
| **Our cancer labels come from Sybil's annotations.** | Those boxes were made by the Sybil authors and used to train their model. Sybil did not train on the clean patients, so it never used their boxes, but they come from the same authors. |
| **Our controls have a nodule found by a blob finder.** | 6 of the 105 clean patients had none and are left out. |
| **Validation was used to pick our epoch.** | Slightly optimistic for ours; the test-only row (11 cancer scans) is unaffected. |
| **We did not tune Sybil.** | It was used as published, at its default settings. |

A like-for-like test would need a detector in front of our model, so that both start from the whole scan. The results above suggest that the detector, not the classifier, is where we would lose.

## How to reproduce it

```bash
# once: an environment with Sybil's Python (3.8 to 3.10) and the Sybil package; point SYBIL_PYTHON at it
export SYBIL_PYTHON=/path/to/sybil-env/python
python comparison/run_sybil.py      # downloads and scores 600 scans one at a time (about 50 minutes here)
python comparison/compare.py        # prints all tables above, writes comparison/results.json
```

| File | Content |
|---|---|
| `comparison/run_sybil.py`, `sybil_worker.py` | streams the scans to the Sybil ensemble, deletes each one afterwards |
| `comparison/compare.py` | every number in this document |
| `comparison/sybil_scores.csv` | Sybil's six yearly risks per scan |
| `comparison/sybil_test_pids.csv` | which of our patients are in Sybil's test split |
| `comparison/results.json` | the same results in machine-readable form |

`compare.py` also needs `app_data/test/stage1_test_predictions.csv` (the one-time test run, git-ignored) and the predictions in `models/` and `checks/`. Sybil commit: `d9fc81b`.
