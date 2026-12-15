# FUTURE.md: does a nodule's history predict a later lung cancer?

Step 6. The protocol is written **before** any step 6 result exists: the hypotheses, criteria and settings below are fixed, and every deviation goes into the Deviations section at the end.

## 1. Why a new study

Steps 1–5 answered the original question with a well-powered null: for radiologist-boxed cancers, the GRU adds at most +0.007 AUC over the newest scan (outer CV, 139 cancers). The likely reason is **no headroom**. Those cancers are visible on the scan that is scored, where the CNN already reaches 0.92–0.97. Headroom exists only where the newest scan is weak: cancers diagnosed more than 2 years later (CNN 0.874, s7_labels), and benign nodules as large as cancers (size-matched AUC 0.840, s6_size_matched_controls). Step 6 builds a cohort of exactly these cases.

## 2. Cohort (`step6_cohort.py`)

- **Fresh participants only:** nobody from `cohort/` or `patches/extra/`. No model in steps 1–5 has seen any step 6 participant.
- **Cases:**
  - a diagnosed lung cancer
  - ≥ 2 usable CT screenings before the diagnosis
  - a code-51 nodule record in the cancer's lobe at a pre-diagnosis screening

  The anchor is the newest such screening that has an earlier usable screening. The lesion is the largest same-lobe record at the anchor.
- **Controls:**
  - never diagnosed
  - cancer-free ≥ 3 years after the anchor
  - ≥ 2 usable screenings, and a code-51 record at the anchor

  Matched 3 : 1 on anchor year × size bin (4–6, 6–8, 8–12, 12–20, ≥ 20 mm). **Size and year carry no label by construction:** every control is a hard negative.
- **Folds:** 5, by participant, stratified by label.
- **Result of step 6a** (counted before any download): 115 cases, 345 controls. Years from the anchor to diagnosis: 2 under 1, 38 at 1–2, 65 at 2–4, and 10 over 4.

## 3. Localisation (`step6_tracks.py`): the same for both classes

- **The anchor lesion:** the blob finder (`find_nodule`) on its NLST record. Participants whose lesion is not found are left out, and the rate is reported by class.
- **Earlier screenings:** step 4a's registration, snapped to a blob located from that year's records within 15 mm.
- **What is never used:** no box, no diagnosis date and no label places a cube. This removes the two asymmetries of steps 1–5 by design:
  - L4: cancers centred on hindsight boxes, benign nodules on blobs
  - L3: snapping to hindsight lesions

## 4. Encoders (`step6_encoders.py`, GPU)

| Name | What | Trained on |
|---|---|---|
| E0 | `stage1_final.pt`, frozen | main train split |
| E1 | the same recipe from scratch, GPU trainer (120 epochs, last epoch, seed 42) | main train split |
| E2_f | E1's recipe plus hard negatives, one per fold f | main train split + the step 6 anchor cubes (cases and controls) of the other 4 folds, each repeated ×5 |

E2_f never sees fold f. E1 and E2_f differ only in the added cubes, so **E2 − E1 measures the hard negatives alone**. Every encoder embeds every step 6 cube: the centre crop, plus 8 augmented crops for training.

## 5. Models (`step6_evaluate.py`)

- **Windows:** the 2 newest screenings up to the anchor (k = 2). Also k = 3 where all three exist.
- **Score:** the score at the anchor predicts a diagnosis 1–4+ years later.
- **Per encoder, 5-fold CV inside step 6** (trained on 4 folds, scored on the 5th, pooled), with step 5's recipe: 50 fixed epochs, 5 seeds, MLPs matched in weights.
- **Models:**

| Model | What |
|---|---|
| `cnn` | the encoder's own score of the newest cube; nothing is trained |
| `linear_new`, `mlp_new` | the newest embedding only |
| `gru_repeat` | the GRU, no history |
| `gru` | the GRU on [e_t, e_t − e_(t−1)] |
| `mlp_diff` | [e_new, e_new − e_prev], no recurrence |
| `mlp_concat` | both embeddings side by side |
| `size`, `size_growth` | logistic regression on the measured diameter (step 5's uniform size), and on diameter + change since the previous screening; same folds |
| `zero_shot_gru`, `zero_shot_gru_repeat` | E0 only: the step 5 ladder models trained on main-cohort windows (`models/ablation_models/k2_early_e50/`), applied unchanged. The cleanest external test: nothing about step 6 was fitted |

## 6. Hypotheses (fixed)

| | Comparison | Pass |
|---|---|---|
| **H3 (primary)** | E0: `gru` − `gru_repeat` | > 0, 95% CI excludes 0 |
| H4 | E0: `gru` − `cnn` | > 0, CI excludes 0 |
| H5 | E2 `cnn` − E1 `cnn` on the held-out folds | > 0, CI excludes 0 |
| H6 | E2: `gru` − `gru_repeat` | > 0, CI excludes 0 |

**Secondary:**
- `gru` − `size_growth` and `size_growth` − `size`
- `mlp_diff` − `mlp_new`
- zero-shot `gru` − `cnn`
- every comparison by years to diagnosis (1–2, 2–4, > 2) and in the ≥ 8 mm stratum
- specificity at 95% sensitivity, each model with its own threshold

**Statistics:**
- AUC of the seed-averaged, out-of-fold score
- 95% CI from 2,000 resamples of participants
- paired differences on the same resamples
- the smallest detectable difference reported next to every null result

## 7. Validity checks (reported whatever they show)

1. **The localisation rate by class.** If it differs by more than 10 points, the located set is selected by the label.
2. **AUC of the snapping flag**, and of the distance to the nearest record, for the label. Expected about 0.5 now; steps 1–5 had 0.85.
3. **AUC of an acquisition change** (kernel, manufacturer) between the two screenings, for the label.
4. **Eye check:** a grid of anchor cubes per class.
5. **Label sensitivity:**
   - only cases whose same-lobe record exists at ≥ 2 screenings (more likely the true tumour)
   - only cases diagnosed > 1 year after the anchor

## 8. Settings declared in advance

| Setting | Value |
|---|---|
| Controls per case | 3 |
| Control cancer-free margin | 3 years after the anchor |
| Hard-negative repeat factor | ×5 |
| CNN epochs | 120, last epoch kept |
| CNN seed | 42 |
| Tracker epochs and seeds | 50 epochs, seeds 42–46 |
| Snap distance | 15 mm |
| Windows | k = 2 (primary), k = 3 |
| Bootstrap resamples | 2,000 |

## 9. Run

```bash
python step6_cohort.py
python step6_tracks.py            # ~1,270 downloads, resumable
python step6_encoders.py          # GPU: E0 embeddings, E1, E2 x 5 folds (~2.5 h)
python step6_evaluate.py          # CPU: every model, hypothesis and check -> results/future/
```

## Deviations

1. **Cohort after localisation:** 326 of 460 participants (84 cases, 242 controls) have a located anchor. The rates are 73% and 70%, inside the 10-point limit of check 1.
2. **E0 was evaluated before E1 and E2 existed.** The E0 results (H3, H4) were seen while the other encoders trained. No setting, model or hypothesis was changed afterwards; only a console-encoding crash in the final `print` was fixed.
3. **An added check, not planned:** 60 random anchor cubes were rated on the centre slice, blind to the label, by one AI rater (Claude). 18 were clearly centred on a nodule, 12 uncertain and 30 not, with similar splits for cases and controls. The blob finder often picks a vessel or the chest wall. No cube was removed because of it. Results: `results/localisation_check/`.
