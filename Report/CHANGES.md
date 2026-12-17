# Changes to the report

This lists every change made to the report since the version in `P5.zip`. It was made by comparing the two versions file by file, not from memory.

There have been two rounds. **Round 1** (#1–112: 54 major, 58 minor) is the clean-up from the fix list. **Round 2** (#113–130) makes the report match the code in `pipeline_core`; it has its own section after the appendices. Changes to LaTeX code that you can't see in the report are listed at the end.

## How to use this list

- [master_changes.pdf](master_changes.pdf) is the report after round 1, with every change marked: added text is green, removed text is red and struck through. **The blue numbers in its margin are the numbers in this list.**
- [master_changes_2.pdf](master_changes_2.pdf) shows only the changes of round 2, in the same way.
- [master.pdf](master.pdf) is the clean, new version, after both rounds.
- **Page** is given for both files: the clean one first, then the marked one. The marked file is longer because it also shows the removed text.
- **Major** means that it changes what the report claims, adds or removes content, or corrects a fact. **Minor** means wording, notation, references or layout.
- **Source** is the item in `report_fixes_prompt.md` that asked for the change. "Extra" means that it was not on that list (16 changes), so please check those with extra care.

## Check these first

- **New text in your name:** the tracking results (#84), the evaluation protocol (#66), the background on matching scans (#35) and most of the Conclusion (#99–106).
- **Claims that were wrong and are now corrected:** #7, #9, #10, #14, #47, #78, #104, #106.
- **Claims that are now weaker:** #70, #82, #90, #99, #102.
- **Whole sections that were removed:** #65, #97, #98.
- **Results:** no result from your experiments was changed. Some were added from the output files (for example #84, #77).


## Front matter

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 1 | vi / vi | Terminology | Minor | "Patch or Cube": "a 64³ mm block (stored 72³ mm)" is now "64 mm on each side (stored with 72 mm on each side)". | 64³ mm is not a length. The cube is 64 mm along each edge. | Fix 10 |

## Chapter 1: Introduction

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 2 | 1 / 1 | 1 | Minor | Typos and spelling: "methods, have shown", "detection,and", "tumor" → "tumour", and later "characterize" → "characterise". | Language clean-up, British spelling. | Fix 10 |
| 3 | 1 / 1 | 1 | Minor | "around 10 million deaths annually (in 2024)" → "nearly 10 million deaths in 2024". | Checked on the cited WHO page: that is the number and year it gives. | Fix 9 |
| 4 | 1 / 1 | 1 | Minor | Quotation marks repaired in three quotes, with the citation after the quote. "WHO, World Health Organization" → "the World Health Organization (WHO)". | Straight quotes print as two closing quotes in LaTeX. | Fix 10 |
| 5 | 1 / 1 | 1 | Minor | Figure 1.1 caption "Cancer Death" → "Number of cancer deaths by type of cancer", with the Statista citation inside the caption. | The old caption said little, and its citation sat outside it. | Fix 9 |
| 6 | 2 / 2 | 1 | Minor | "Because identifying cancer on a CT scan…" is joined to the sentence before it, and now says "a single CT scan". | It was a sentence fragment. | Fix 5.5 |
| 7 | 2 / 2 | 1 | **Major** | "…but of course that does rule out malignancy" → "although stability does not rule out malignancy". "Eg." → "For example," and the "a year or more" limit is gone. | The old sentence said the opposite of what is true. The time limit had no guideline behind it. | Fix 5.5 |
| 8 | 3 / 3 | 1 | Minor | "explained in more detail under preproccessing, Chapter 6" → a reference to Section 6.7.1. Small grammar fixes just above it. | Points to the right section, and fixes the typo. | Fixes 9, 10 |

## Chapter 2: Related Work

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 9 | 4 / 4 | 2.1 | **Major** | Tammemägi (2019): "an increase in accuracy from 68.7% to 76.1%" → the AUC rose from 0.687 to 0.761 on ACRIN validation data. | These are AUCs, not accuracies. Confirmed in the paper's abstract. | Fix 5.6 |
| 10 | 5 / 5 | 2.2 | **Major** | Korean Sybil study: "accuracy of 86%", falling to "74%" → AUC of 0.86, falling to 0.74. | Also AUCs, not accuracies. The abstract confirms them and the 21,087 people. | Fix 5.6 |
| 11 | 6 / 6 | 2.3 | Minor | "A third position is taken by…" → "Other longitudinal models read more than one scan but output a prediction for a lesion…". | It was the second subsection, not a third position. | Fix 9 |
| 12 | 6 / 6 | 2.3 | **Major** | McGregor et al.: the claim that the paper "does not isolate the pure effect of temporal change" is replaced. Their 0.81 against 0.86 is now called the closest earlier test of our question, with the caveat that the scan interval is added at the same time. | The old text contradicted the comparison it reported one paragraph earlier. | Fix 9 |
| 13 | 6 / 6 | 2.4 | Minor | Farina et al.: the full paper title in the sentence is replaced by a short description. Added that the data are from NLST, and their result (AUC 0.954 on 175 nodules). | Gives the reader the number. From the paper's abstract. | Extra |
| 14 | 6 / 7 | 2.4 | **Major** | Farina et al.: now described as a 2D CNN followed by a recurrent network with attention, which outperforms single-time baselines. Removed "their evaluation does not compare the longitudinal model with a single-scan model". | The old claim was wrong according to the paper's abstract. | Fix 9 |
| 15 | 7 / 7 | 2.4 | **Major** | The paragraph on how we differ from Farina et al. is rewritten: we use a 3D CNN and no attention, and our main interest is how much of the score comes from the history. | The old reasons rested on the wrong claim above, and treated their model as not recurrent. | Fix 9 |
| 16 | 7 / 7 | 2.5 | **Major** | The research gap is rewritten. It now claims only what we did: a fixed cube at a given location, a small GRU, and a comparison with a single-scan model and with the same GRU without history. It also says that we don't predict patient risk or longer horizons. | The old text implied that any difference could be "directly attributed" to history, and that we measure it at "multiple distances". Neither holds. | Fix 2 |

## Chapter 3: Problem Statement

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 17 | 8 / 9 | 3 | **Major** | The second opportunity is reworded, and the text now says that we take up only the first and don't test longer horizons. | We never test longer periods. | Fix 2 |
| 18 | 8 / 9 | 3 | **Major** | Objective: "improves future lung cancer risk prediction" → "makes it easier to tell cancer-associated sites from presumed benign nodules". Added that the location is given. | We score a lesion, not the future risk of a patient. | Fix 2 |
| 19 | 8 / 9 | 3.1 | Minor | Section renamed from "Problem Statement" to "Problem Statement and Hypotheses". | It had the same name as its chapter. | Fix 2 |
| 20 | 8 / 9 | 3.1 | **Major** | The two hypotheses are now a list, H1 and H2. H1 is about telling lesions apart, not about "lung cancer risk prediction". | H1 must match the problem statement. The Conclusion can now answer H1 and H2 by name. | Fix 2 |
| 21 | 9 / 10 | 3.2 | **Major** | "Approach" is shortened to an overview of the two stages that points to the Methodology. Removed: "estimate the patient's risk" and "Sybil, which serves as our baseline model". | The output is a lesion score. Stage 1 is the baseline; Sybil is only an outside reference. The old text called both of them the baseline. | Fix 2 |
| 22 | 9 / 11 | 3.3 | **Major** | Scope: "uncalibrated risk score associated with future cancer diagnosis" → "an uncalibrated lesion-level cancer score". The comparison item now says at which screenings. | Matches what the models output. | Fix 2 |
| 23 | 9 / 11 | 3.3 | **Major** | Out of scope: "Detecting the exact nodule that developed to cancer" → finding lesions in a scan, since the location is given. New item: patient risk and longer horizons. Other items tidied. | Makes it clear what we don't do. | Fix 2 |

## Chapter 4: Background Knowledge

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 24 | 10 / 12 | 4 | Minor | The chapter opening now lists what the chapter contains. It promised "machine learning for longitudinal cancer-risk prediction" and "the concept of tracking". | Neither section existed. | Fix 7 |
| 25 | 10 / 12 | 4.1 | Minor | "CT scan representation" is now a numbered section (4.1) instead of a subsection. | The chapter started with a subsection that had no section above it. | Fix 7 |
| 26 | 10 / 12 | 4.1 | **Major** | **Figure 4.1 is replaced.** The old `image.png` (caption "CT") is out, and the drawing `figs2/tikz/ct.tex` from your own folder is in, with a full caption. I moved its labels so that they don't overlap. `image.png` is still in the folder. | The old image looks AI-generated and had no source. Your fix list says that no AI-generated figure may remain. | Fixes 1, 7 |
| 27 | 10 / 12 | 4.1 | Minor | Typical Hounsfield values for air, lung, fat, water, muscle and bone replace the description of the grey bar. They come from your old `draft.tex` and have a citation. | Correct material saved from the removed draft. The grey bar was in the old image. | Fix 1 |
| 28 | 11 / 13 | 4.2 | Minor | Small wording: Figure 4.2 caption completed, "three dimensional" → "three-dimensional", "longitudinal model" → "GRU". A missing label was added inside Figure 4.2. | The caption broke off, and a label in the drawing was empty. | Fix 10 |
| 29 | 12 / 14 | 4.2.1 | Minor | "Training is a loop of six steps" → five. The headings "Compare Predictions with Labels" and "Calculate the Loss" are merged. Figure 4.3: "trainging" → "training". | The figure shows five steps. | Fixes 5.7, 10 |
| 30 | 13 / 15 | 4.2.1 | Minor | Citation added for ReLU (Nair and Hinton), and further down for Adam. | Methods need a source. | Fix 9 |
| 31 | 13 / 15 | 4.2.1 | Minor | Figure 4.4: the two curve labels are moved apart. Not highlighted. | They overlapped each other and a curve. | Extra |
| 32 | 14 / 16 | 4.2.1 | Minor | Equation 4.4: the symbols are now explained, the equation has its own label, and the explanation of the weighting is shorter. | Two equations shared one label, and "Eq. 4.4" was typed by hand. N₊ and N₋ were not defined. | Fixes 9, 10 |
| 33 | 15 / 17 | 4.3 | Minor | The GRU input is now called u_t instead of x_t, in the text and in Figure 4.5. Labels in the figure are moved so that they can be read (not highlighted). The citation for the GRU now works; it used a key that was not in the bibliography. | x_t is already the image cube in the Methodology. | Fix 10 |
| 34 | 15 / 18 | 4.3 | Minor | "This allows the network to learn…" → "In principle, this allows…". The last sentence now says that the output is the lesion's cancer score, not "the longitudinal outcome". | Our results don't show that the GRU learned this. | Extra |
| 35 | 16 / 18 | 4.4 | **Major** | **New section 4.4**, "Matching Anatomy Between Scans": registration, template matching and normalised cross-correlation (NCC), with two citations. | The tracking step uses NCC, but the Background never explained it. | Fix 7 |

## Chapter 5: Dataset

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 36 | 17 / 20 | 5 | **Major** | **New chapter.** `Dataset.tex` was empty. The sections on NLST and the radiologist annotations are moved here from the start of the Evaluation, with their table and figure. Moved text that did not change is not highlighted. | The Methodology depends on the data, so it must come first. | Fix 7 |
| 37 | 17 / 20 | 5.1 | Minor | Added one sentence on why we chose NLST, and a reference to Figure 5.1. | Replaces the longer paragraph on NLST that was removed at the end of Chapter 7. | Fix 7 |
| 38 | 18 / 21 | 5.2 | Minor | "Radiologist Annotations" is now a numbered section. Added two sentences on what is known about benign nodules. | References to an unnumbered section pointed to the wrong place. | Fix 7 |

## Chapter 6: Methodology

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 39 | 19 / 22 | 6 | Minor | The chapter opening no longer announces "the selection of activation functions". It lists the real content. | That section is removed (see 6.8 below). | Fix 5.2 |
| 40 | 19 / 22 | 6.1 | **Major** | "improve lesion-specific lung cancer prediction" → "improve the discrimination of cancer-associated sites from presumed benign nodules". Added that the location is given. | Same task description as in the other chapters. | Fix 2 |
| 41 | 19 / 23 | 6.1 | Minor | Notation made consistent here and in Equations 6.1–6.3 and 6.5–6.11: time is always a subscript, centres are bold **c**, the template is A (was T), a voxel is **q** (was p), a known lesion is **c**\* (was k\*), the GRU input is u_t (was x_t), and the output bias is d (was c). | The same symbols meant different things in different places. | Fix 10 |
| 42 | 20 / 23 | 6.1 | **Major** | "converts the output into a probability… the predicted likelihood of malignancy" → "maps the resulting output to a cancer score". Quotes and maths symbols fixed, and a dangling "and, compared with Stage 1" removed. | The output is not a calibrated probability, as Section 6.6.3 says. | Fixes 5.2, 5.11 |
| 43 | 20 / 23 | 6.1 | Minor | The temporal model "learns" → "can learn" patterns of change. | Our results don't show that it did. | Extra |
| 44 | 20 / 23 | 6.2 | Minor | Constraint C3: "One consumer GPU" → "One consumer GPU per run". | We used two machines, but one GPU per run. | Fix 5.10 |
| 45 | 20 / 24 | 6.2 | Minor | "Four arguments decide for option E" → five. | Five paragraphs follow. | Fix 5.7 |
| 46 | 20 / 24 | 6.2 | Minor | "64³ mm" → "64 mm cube" here and in the rest of the chapter. The same for 72 and 48. | A cube of 64³ mm is not what was meant. | Fix 10 |
| 47 | 21 / 25 | 6.2 | **Major** | "Why two stages": removed "any difference between the two can only come from the history. This is what makes RQ3 a controlled comparison". Now says that Stage 2 also has a new, larger final part, and that the clean test is the GRU with and without history. | The Evaluation shows that the old claim is not true. | Fix 4c |
| 48 | 22 / 25 | 6.3.1 | **Major** | **New subsection**, moved from the end of the Evaluation and rewritten. CPU corrected to Core Ultra 7 265KF. The libraries are listed and cited, and the text says what the website did. **The RAM of the AAU machine is left out.** *Later: the website paragraph was replaced in round 2, see #117.* | It is implementation, not evaluation. For the RAM, the report said 64 GB but `CONTEXT.md` says 128 GB. | Fixes 5.10, 7 |
| 49 | 23 / 26 | 6.4.2 | Minor | The broken heading "Labels at Three L evels" is repaired. | Typo. | Fix 10 |
| 50 | 23 / 26 | 6.4.2 | Minor | "Predicting what a lesion will become is exactly the goal" → "Whether the history helps to recognise such a site early is exactly what the longitudinal model is meant to test". | We test whether history helps. We don't predict the future. | Fix 2 |
| 51 | 24 / 28 | 6.4.3 | **Major** | "the test set is evaluated once" → run once for the final models, but earlier versions of the pipeline had also been scored on it. | Three places in the report disagreed. All three now give the honest version. | Fix 4d |
| 52 | 24 / 28 | 6.4.3 | Minor | The footnote "To confirm: …" is replaced by the reason that the 581st participant is missing: their only annotated series has 38 slices, below our minimum of 50. | Open placeholder closed. Found in the step 1 data. | Fix 8 |
| 53 | 25 / 29 | 6.5 | Minor | Added how the 4,605 scans divide into training, validation and test. | The total was later used as if it were the training scans only. | Fix 5.12 |
| 54 | 26 / 29 | 6.5 | Minor | Added why one validation case has no cancer patch: no lungs were found in its only boxed scan. | Explains "87 cases" here against "86" in the Evaluation. | Fix 8 |
| 55 | 27 / 31 | 6.6.1 | **Major** | Figure 6.8 caption: the number above a benign tile is the diameter recorded by the trial, and above a cancer it is the size of the radiologists' box. | The old text only said "recorded or measured". | Extra |
| 56 | 27 / 30 | 6.6.2 | Minor | Two sentences added on what ReLU and the sigmoid do. | They replace the whole "Activation functions" section. | Fix 5.2 |
| 57 | 28 / 30 | 6.6.3 | Minor | The loss now points to the weighted equation, and Adam is cited. A stray "---" further down is removed. | It pointed to the unweighted one. | Fixes 9, 10 |
| 58 | 28 / 32 | 6.6.3 | Minor | Added that the 7,562 training patches come from 3,184 scans. | See the 4,605 scans above. | Fix 5.12 |
| 59 | 29 / 33 | 6.7.1 | Minor | NCC now points to Section 4.4, has a citation, and says that both scans are clipped to [−1000, 400] HU. | The clipping is in the code (Listing A.7), but was not in the text. | Fixes 7, 9 |
| 60 | 29 / 33 | 6.7.1 | Minor | The sentence about the distance before snapping now points to the new tracking section, 7.5. | The old sentence promised a result that the report never gave. | Fix 3 |
| 61 | 30 / 34 | 6.7.2 | **Major** | "through the same 'eyes', so any gain must come from history" → the image representation is held fixed, and history is tested by the GRU with and without it. | Same problem as "Why two stages" above. | Fix 4c |
| 62 | 30 / 35 | 6.7.3 | Minor | Added an explanation of the symbols in Equation 6.11. | They were not defined. | Fix 10 |
| 63 | 32 / 36 | 6.7.6 | **Major** | Training protocol corrected: 50 fixed epochs, five seeds (42–46), scores averaged. The old text (300 epochs, best validation epoch) now describes only the first version, shown in Table 7.3. | The Methodology described a protocol that the final results don't use. | Fix 4a |
| 64 | 32 / 36 | 6.7.6 | **Major** | "Every source of randomness is seeded, and a repeated run gave identical numbers to the last digit" now applies only to the first version. Added that repeating the five-seed runs moved the AUCs by up to 0.005. *Later: the sentence on identical numbers was replaced in round 2, see #130.* | The saved results show small differences between repeated runs. | Fix 4 |
| 65 | removed / 36 | 6.8 (old) | **Major** | **Section removed:** "Activation functions" (ReLU and Sigmoid). | It described inputs that our model doesn't have (Sybil predictions, time between scans) and called the output a risk of 0–100%. The Background already explains both functions. | Fixes 5.1, 5.2 |
| 66 | 32 / 37 | 6.8 | **Major** | **New section 6.8**, "Evaluation Protocol": the six models in the ablation, the cross-validation and the size measure. Table 6.7 lists every experiment with its script. *Later: Table 6.7 was removed in round 2, see #122.* | The Evaluation reported experiments that the Methodology never described. Checked against the code. | Fix 4b |

## Chapter 7: Evaluation

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 67 | 34 / 39 | 7 | Minor | The chapter opening is rewritten to follow RQ1, RQ2 and RQ3. The dataset sections are moved to Chapter 5. | The old opening started with the dataset and "computational requirements". | Fix 7 |
| 68 | 34 / 39 | 7.1 | **Major** | **Figure 7.1 is replaced:** `pre_early.pdf` → `roc_demo.pdf`. The formula for the AUC has proper subscripts, and two sources for the AUC are cited. | The old file showed one of our results, while the caption described a synthetic example. `roc_demo.pdf` matches the caption. | Fixes 8, 9 |
| 69 | 35 / 40 | 7.2 | **Major** | The Grad-CAM section now has only the method and a citation. The results and Figure 7.2 are moved to Section 7.4. "243 × mm³ cube" → "24 mm cube". | The same results were given twice. | Fixes 5.8, 7 |
| 70 | removed / 41 | 7.2 | **Major** | Removed the claim that the final model looks at the lesion in "all sixteen examined validation cancers", and that this is evidence against shortcut learning. | Too strong: for the cancers that the model misses, only 0.37 of the heat is on the lesion (median). | Extra |
| 71 | 35 / 41 | 7.3 | Minor | New heading, "Intervals and Splits", for text that used to sit under Grad-CAM. The bootstrap is cited. | The text has nothing to do with Grad-CAM. | Fixes 7, 9 |
| 72 | 35 / 41 | 7.3 | **Major** | "The test split was kept locked and opened once… so it gives the most honest numbers" → scored once for the final models, but earlier versions had also been scored on it. | Second of the three places on the test split. | Fix 4d |
| 73 | 36 / 41 | 7.3 | Minor | Clarified that the five scores of a lesion are averaged before the AUC is computed. The same is added to the caption of Table 7.4. | Averaging five AUCs would be something else. | Fix 4a |
| 74 | 36 / 41 | 7.4 | **Major** | "7,562 patches from 4,605 scans" → from 3,184 training scans. Added that the 180 cancer patches come from 86 of the 87 cases, and why. | 4,605 is the number for all three splits. | Fixes 5.12, 8 |
| 75 | 36 / 42 | 7.4 | Minor | Table 7.1 caption: added that the rows on size use only the lesions that can be measured. | Those rows cover fewer lesions than the others. | Extra |
| 76 | 37 / 42 | 7.4 | **Major** | "for a benign nodule the size of the blob we found" → "the diameter recorded by the trial". | Same correction as in the caption of Figure 6.8. | Extra |
| 77 | 37 / 43 | 7.4 | **Major** | The size-matched AUC of 0.840 now has its interval [0.752, 0.916] and the note that only 24 cancers could be matched. | The number is less certain than it looked. | Extra |
| 78 | 37 / 43 | 7.4 | **Major** | Removed "It never saw large benign nodules during training, so this is a pessimistic estimate". Now: 542 of the 3,674 benign training patches (15%) are 8 mm or more. | The old statement was false. Counted in the patch index. | Extra |
| 79 | 37 / 43 | 7.4 | **Major** | The Grad-CAM results are now only here. Added: the score is averaged over up to 64 cancers, 4,605 is the number of scans processed, and the median for missed cancers is only 0.37. | One place for the results, and the weak side is shown too. | Fixes 5.12, 7 |
| 80 | 37 / 43 | 7.4 | Minor | The comparison with covering part of a photo is replaced by a plain description. | Too chatty for a report. | Fix 10 |
| 81 | 37 / 44 | 7.4 | **Major** | Occlusion: "the central 16 mm… with air" → a sphere 16 mm across, set to the density of aerated lung. | That is what the code does. | Fix 5.9 |
| 82 | 37 / 44 | 7.4 | **Major** | "The lesion carries most of the evidence" → the model depends on the lesion, but not only on it. | With the lesion covered, the AUC is still 0.771, well above chance. | Extra |
| 83 | 37 / 44 | 7.4 | Minor | The worst false alarms "are" → "are mostly" clearly visible solid nodules. | Not all of them are. | Extra |
| 84 | 39 / 44 | 7.5 | **Major** | **New section 7.5 and Table 7.2**, which answer RQ2. Cancer sites are found again with a median error of 4.9 mm, and 85% are within 15 mm. Also covers benign nodules, snapping, the NCC score and failures. | RQ2 was asked but never answered. All numbers are from the step 4 output. | Fix 3 |
| 85 | 40 / 46 | 7.5 | Minor | The figure with tracking examples is moved here. Its caption is corrected, and the open TODO is gone (the number is the NCC score). | Confirmed in `step4_check.py`. | Fixes 3, 8 |
| 86 | 40 / 45 | 7.6 | Minor | The opening of Stage 2 points to Section 6.7.1 for the tracking. "T0", "T1" and "T2" are written T₀, T₁ and T₂ in this chapter. | Avoids repeating the method. Consistent notation. | Fixes 3, 10 |
| 87 | 41 / 47 | 7.6 | Minor | Explained the numbers 0.988 and 0.972: they are for lesions anchored at T₁ (18 cancers) and T₂ (36 cancers). | They were in no table, and had no explanation. | Fix 8 |
| 88 | 42 / 48 | 7.6 | Minor | The comparison with a dish and its recipe is replaced by a plain sentence. Added a reference to the list of models. | Too chatty for a report. | Fix 10 |
| 89 | 42 / 48 | 7.6 | Minor | Wording: "36 cancers" → "36 cancer sites", "drown in chance" → "are hidden by chance", "a model" → "models". | The 36 sites belong to 26 participants, and two models score each fold. | Extra |
| 90 | 42 / 48 | 7.6 | **Major** | "the earlier screening adds at most +0.007 to the AUC" → "the range ends at +0.007". | A confidence interval is not a hard upper limit. | Extra |
| 91 | 42 / 49 | 7.6 | **Major** | The test gain of +0.021 is now explained as coming from a different model than the +0.011 in Table 7.4. | It read like a mismatch. | Fix 8 |
| 92 | 43 / 49 | 7.7 | Minor | "The snapping hint": added how often snapping happens (70% of cancer cubes, 13% of benign), and that the AUC of 0.850 is for one year early. The "answer key" comparison is removed. | Shows why snapping could leak the answer. | Fixes 3, 10 |
| 93 | 43 / 50 | 7.7 | **Major** | "Labels": added that we know when the cancer was diagnosed, not when it started, and that precursors are labelled as cancer on purpose. | The valid point from the removed section "Dataset and Label Uncertainty". | Fix 7 |
| 94 | 44 / 50 | 7.7 | **Major** | "The test split" is reworded to match the other two places, and ends with "the test split was not entirely unseen by us". | Third of the three places on the test split. | Fix 4d |
| 95 | 44 / 50 | 7.8 | **Major** | Added who is compared: 99 participants (28 with cancer) who are in Sybil's own test split and in our validation or test split. Added that our validation split chose the epoch of Stage 1. The caption of Table 7.5 says the same. | Sybil was trained on NLST, so the report has to show that the comparison is fair. Confirmed in the code. | Fix 8 |
| 96 | 44 / 51 | 7.8 | Minor | Added that the comparison favours our model, because Sybil has to find the lesion itself. | An important limit on that result. | Extra |
| 97 | removed / 51 | 7.9 (old) | **Major** | **Section removed:** "Dataset and Label Uncertainty". Its valid point is now under "Labels" in 7.7. One source (Chen et al., nodule segmentation on NLST) is no longer cited. | It repeated the "Labels" paragraph and partly contradicted the Methodology. | Fix 7 |
| 98 | removed / 51 | 7.10 (old) | **Major** | **Section removed:** "Technology and Tools" (Server and Hardware). Rewritten as Section 6.3.1. | It belongs to the implementation. | Fix 7 |

## Chapter 8: Conclusion

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 99 | 45 / 52 | 8.1 | **Major** | The answer is shorter: no improvement **that we could measure**. Added that this holds for our design and data, and that a small benefit can't be ruled out. The chapter now uses numbered sections. | The old text said that earlier scans "did not contribute additional predictive information". With so few cancers, we can't claim that. | Fix 6 |
| 100 | 45 / 52 | 8.2 | **Major** | **New section:** one paragraph with numbers for each of RQ1, RQ2 and RQ3. | The research questions were never answered one by one. | Fix 6 |
| 101 | 45 / 53 | 8.3 | **Major** | **New section:** H1 and H2 are answered one by one. The results support neither. | H2 was never mentioned. | Fix 6 |
| 102 | 46 / 53 | 8.4 | **Major** | Strengths are rewritten. Added the comparison with size alone and the ablation. The claims on Grad-CAM and "successfully located" lesions are toned down. | The old claims had no numbers, or went further than the results. | Fix 6 |
| 103 | 46 / 53 | 8.5 | **Major** | Limitations: four informal items → ten, each with a title. New ones include knowing which lesion to follow, small benign nodules, the labels, the test split and missing slices. | Nearly all were already in the report, but not in the Conclusion. | Fix 6 |
| 104 | 46 / 54 | 8.5 | **Major** | "cannot be universally generalised to asymptomatic populations" → the real limit: heavy smokers aged 55–74 at US centres in 2002–2004. | The NLST participants had no symptoms, so the old sentence was wrong. | Fix 5.4 |
| 105 | 47 / 54 | 8.6 | Minor | "cancerous nodules" → "cancer sites". | Consistent with the terms in the rest of the report. | Extra |
| 106 | 47 / 54 | 8.6 | **Major** | Removed "nodule size alone was a strong predictor of malignancy". The idea is now to train with more large benign nodules. | Our results don't support it: size alone reaches only 0.566 and 0.779. | Fix 5.3 |

## Bibliography and appendices

| # | Page (clean / marked) | Section | Type | What changed | Why | Source |
|---|---|---|---|---|---|---|
| 107 | 49 / 57 | Bibliography | Minor | 18 sources are cited for the first time (green in the highlighted PDF): the Hounsfield values, ReLU, Adam, image registration, NCC, ROC/AUC (2), Grad-CAM, the bootstrap and 9 software libraries. | Methods and tools need a source. | Fix 9 |
| 108 | 49 / 57 | Bibliography | Minor | Author names repaired in 11 entries, for example "Criag" → "Craig", and lists separated by commas or "&". Not highlighted. | The bibliography program needs "and" between names. | Fix 9 |
| 109 | a / a | Appendix A | Minor | The appendix called "Appendix" is now "Code Listings", with a short introduction. | Clear title. | Fix 10 |
| 110 | c / c | Appendix B | Minor | "Available patient information" is now its own appendix, "Clinical Variables". "scr_days0..2" → "scr_days0–2". | It was an unnumbered section inside the listings. | Fix 10 |
| 111 | d / d | Appendix C | Minor | New row in Table C.1 for `step5_ablation`. *Later: the table was rewritten in round 2, see #128.* | The ablation script was missing. | Fix 4 |
| 112 | e / e | Appendix D | **Major** | Table D.1 now gives the final Stage 2 settings (50 fixed epochs, five seeds) and those of the first version. "300; best validation AUC kept" is gone from the "epochs" row (the highlighted PDF doesn't show that deletion). New rows for loss, MLPs, cross-validation, size and occlusion. | The table described a protocol that the final results don't use. | Fix 4a |

## Round 2: the report now matches `pipeline_core`

We hand in only `pipeline_core`. The page numbers are for `master.pdf` and `master_changes_2.pdf`.

| # | Page (clean / marked) | Section | Type | What changed | Why |
|---|---|---|---|---|---|
| 113 | 19 / 19 | 6 | Minor | The chapter opening says that Section 6.8 "describes how the main experiments are run", not that it "lists the experiments". The same in Section 6.8 and the opening of Chapter 7. | The list was Table 6.7, which is removed. |
| 114 | 22 / 22 | 6.3 | **Major** | Says that the code is handed in, in the folder `pipeline_core`, and that a step can have several scripts. | The reader must know which code the report describes. Steps 3 and 4 have more than one script. |
| 115 | 22 / 22 | 6.3 | Minor | "Every step is resumable" → only steps 2 and 4a are. | That is how the code works. The other steps start over. |
| 116 | 22 / 22 | 6.3 | **Major** | **Figure 6.3 is exported again** from `tikz/overview.tex`. `stage1_final.pt` → `cnn_final.pt`, `stage2_results.csv` → `ablation_*.csv`, and "Grad-CAM" is removed. Labels no longer touch the arrows. Not coloured. | The old names are not in `pipeline_core`, and neither is the Grad-CAM script. |
| 117 | 23 / 23 | 6.3.1 | **Major** | The paragraph on our website is replaced by one on the small web page `viewer`. | The website is not handed in. The viewer is. |
| 118 | 24 / 24 | 6.4–6.7 | Minor | The file name is added where each step is introduced: `build_cohort.py`, `extract_patches.py`, `cnn.py`, `train_cnn.py`, `evaluate_cnn.py`, `backtrack.py`, `embed.py`, `gru.py` and `ablation.py`. | Makes it easy to go from the text to the code. |
| 119 | 28 / 28 | 6.6.3 | Minor | `stage1_final.pt` → `cnn_final.pt`, here and in Section 6.7.6. | New file name. |
| 120 | 31 / 31 | 6.7.5 | Minor | "At most three scans in memory" → at most two scans of a participant. | That is what the code does. |
| 121 | 32 / 32 | 6.7.6 | **Major** | Says that the final results come from `ablation.py`, and that `gru.py` on its own runs the first version. | Without this, a reader who runs `gru.py` would expect Table 7.4 but get Table 7.3. |
| 122 | 33 / 33 | 6.8 | **Major** | **Table 6.7 is removed**, and the paragraph that introduced it is rewritten. The table is kept in `Drafts/removed_table_6_7.tex`, which is not loaded. | You asked for it. Most scripts in it are not handed in. |
| 123 | 33 / 33 | 6.8 | **Major** | New paragraph "Code": says which results the folder covers, and that the cross-validation, Grad-CAM, the other checks and the comparison with Sybil were run with scripts that are not included. | The reader should not look for code that isn't there. |
| 124 | 37 / 37 | 7.4 | Minor | Added that the test used 66 large benign nodules from 60 participants. | These numbers were only in Table 6.7. |
| 125 | 43 / 43 | 7.6 | Minor | Added the GRU sizes we tried, and how the test with two new encoders was done. | This was only in Table 6.7. |
| 126 | a / a | Appendix A | Minor | Listings A.1–A.6: new file names in the captions. The code is the same. Not coloured. | New file names. |
| 127 | b / b | Appendix A | **Major** | **Listings A.7, A.8 and A.9 are replaced** by the real code from `backtrack.py`, `gru.py` and `evaluate_cnn.py`, and the text above A.9 is rewritten. The listings are not coloured. | The old listings matched no code we have. A.8 also applied dropout at a different point than the real code. |
| 128 | d / d | Appendix C | **Major** | **Table C.1 is rewritten** with the new files and a column for the step. Four functions that don't exist are replaced, `ablation.py` is added and Grad-CAM is removed. Not coloured. | Everything in the table can now be found in `pipeline_core`. |
| 129 | e / e | Appendix D | Minor | The caption of Table D.1 says that the last four settings belong to scripts that are not included. | They are not in `pipeline_core`. |
| 130 | 32 / 32 | 6.7.6 | **Major** | "A repeated run of the first version gave identical numbers" → "Repeated runs of Stage 2 can differ slightly in the third decimal". | A new run of `gru.py`, one screening early, gave 0.943 instead of the 0.945 in Table 7.3. The cause was not found. |

### Changes in `pipeline_core`

| File | What changed | Why |
|---|---|---|
| `ablation.py` | New. The final comparison of Stage 2 (Table 7.4), made from `step5_ablation.py` with only the parts the report uses. | `gru.py` only gives the first version of Stage 2. |
| `models/cnn_final.pt` | New. The trained CNN and its training log, copied from `models/stage1_final.pt`. | Saves the reader the CNN training. |
| `config.py` | Settings for `ablation.py`: 50 epochs and five seeds. | All settings are in one file. |
| `evaluate_cnn.py` | Removed `delong` and `sens_at_spec`. | Only our own tests used them. |
| `gru.py`, `embed.py` | Comments at the top corrected. | They said that any gain must come from the history, and didn't say that `gru.py` gives the first version. |
| `viewer/server.py` | Reads data only from `pipeline_core`, and says so if it is missing. | It used to look in the parent folder, which is not handed in. |
| `README.md` | Step numbers from the report, the new files, and which command gives which table. | Links the code to the report. |

## Small edits without a number (round 1)

These are coloured in the marked PDF, but are too small for a number of their own.

- **British spelling** in Chapters 3, 4 and 7: "analyse", "minimise", "visualise". Also "Grad-Cam" → "Grad-CAM".
- **References in brackets:** for example ", Section 4.3" → "(Section 4.3)", in Chapters 4, 6 and 7.
- **Chapter 3:** "nodules" → "lesions" where we mean both kinds, and "Section, we will" → "section, we".
- **Chapter 6:** "no benefit" → "no clear benefit" (why a GRU), "64³" → "64³-voxel" where voxels are meant, "As it is illustrated" → "As shown", "label, which is seen in" → "patch label in", and a few commas and plurals.
- **Chapter 8:** heading "Further work" → "Further Work".

The green and red ticks in Table 6.1 and the coloured words in the code listings are the report's own colours, not changes.


## Changes in the LaTeX code (round 1)

These are not marked in the PDF, because they print the same or only affect the build.

| File | What changed | Why | Source |
|---|---|---|---|
| `master.tex` | A comment says that `sections/introduction.tex`, `sections/draft.tex` and `Drafts/Stage_1.tex` are not part of the report. They were already not loaded, and the files are still there. | So that nobody adds the old drafts again by mistake. | Fix 1 |
| `master.tex` | Removed the packages `minted` (not used) and `[table]{xcolor}` (clashed with the first `xcolor`). | They caused errors or weren't needed. | Fix 10 |
| `master.tex` | References to appendices now say "Appendix C" instead of "Chapter C". | Wrong word. | Extra |
| `setup/preamble.tex` | Packages that were loaded twice with different options are now loaded once: `geometry`, `caption`, `babel`, `hyperref`, `biblatex`. The margin is 2.5 cm. Sources are numbered in the order they are cited. | LaTeX stops with an error when the options clash. | Fix 10 |
| `setup/preamble.tex` | `\ci` is defined once instead of twice. `\vci` is added because Table 7.4 uses it and it was missing. `\kind` now also works for words with a capital letter. | The report did not compile without errors. | Fix 10 |
| `setup/preamble.tex` | The PDF's title, author and subject are filled in ("Title" and "Author(s)" before). The page header got more height. | Placeholders, and a warning on almost every page. | Extra |
| `sections/front_pages/preface.tex` | The line that puts the Preface in the table of contents is repaired. | It was written wrongly. | Extra |
| `figs2/tikz/conv.tex`, `ct.tex`, `gru.tex` | Code for the changes in Figures 4.1, 4.2 and 4.5. | See the numbers above. | Fix 10 |
| All chapters | Numbers typed by hand ("Figure 6.8", "Section 6.7.1", "Eq. 4.4") and `Figure~\ref{...}` are now `\cref{...}`. Labels are added where needed. | Typed numbers are wrong as soon as a chapter moves. | Fix 9 |
| All chapters | `\\` at the end of paragraphs and forced page breaks (`\newpage`) are removed. Old text that was commented out in the Evaluation is deleted. | They caused odd spacing. The commented-out text was not printed. | Fix 10 |

## Numbers that could not be confirmed

| Number | Where | Why not |
|---|---|---|
| 1,272 nodules, AUC 0.81 → 0.86 (McGregor et al.) | Section 2.3 | The article's page refused access. These numbers were already in your text. |
| Typical Hounsfield values | Section 4.1 | They come from your old `draft.tex`, which cites Radiopaedia. That page also refused access. |
| RTX 4080 SUPER and Core Ultra 7 265KF in the AAU machine | Section 6.3.1 | Taken from your text and the fix list. I can't check that machine. |

## For the group to decide

1. **Benign nodules that may not be nodules.** In `results/localisation_check`, one AI rater who saw a single slice found no nodule in 28 of 45 benign validation cubes, and in 4 of 15 cancers. No person has checked this. The report doesn't mention it, and it probably should.
2. **Title and abstract.** The title still says "Lung Cancer Risk Prediction", which doesn't match the new framing. The abstract has no result, because that sentence is commented out. I changed neither.
3. **Results that are not in the report.** Without the boxes, our model reaches 0.712 against 0.925 for Sybil (13 cancers). The study on future cancer was inconclusive.
4. **The analogies** (photo, recipe, answer key): #80, #88, #92. Put them back if you like them.
5. **The RAM of the AAU machine** (#48): add it if you know it.
6. **Figures 6.4 and 7.4** need a new export: labels touch the arrows in the first, and the second is cut off at the bottom. Figure 6.3 is done (#116).
7. **Text alignment.** `\raggedright` in `preface.tex` makes the text of the whole report unjustified. Remove it if you want straight right margins.
8. **The preface** has no text yet, only a date and the signature lines.
