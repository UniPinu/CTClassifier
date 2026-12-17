# Plan: make the report match `pipeline_core`

**Goal.** We hand in the report and `pipeline_core/` only. Every file, function and code listing in the report must exist in that folder, and the report must be open about results that came from code we don't hand in.

**Status (17 December 2026).** The group agreed to D1–D4, and steps 1 and 3–6 are done. See "Round 2" in `CHANGES.md`. Still open:

- **Step 2, the stand-alone test, was stopped halfway**, because we already have the results. `ablation.py` gave exactly the same scores as `step5_ablation.py` on the validation split, and `evaluate_cnn.py` gave the numbers of Table 7.1. `embed.py` and `viewer/` were not run after their edits (`embed.py` only has new comments).
- **Step 7**, packing the hand-in.

The line numbers below are from before the changes.

## 1. What we found

**The main pipeline is the same code.** Apart from file names, comments, printed text and options used only by our tests, the clean scripts are identical to the old ones. The method text and the Stage 1 results can stay.

**Four things don't match, and renaming won't fix them:**

1. **The final Stage 2 results can't be reproduced with `pipeline_core`.** `gru.py` trains once for 300 epochs and keeps the best validation epoch. That is the *first version*, in Table 7.3. Our final results (Table 7.4: 50 epochs, five seeds, with and without history) come from `step5_ablation.py`, which isn't in the folder. This is the answer to our research question.
2. **Listings A.7, A.8 and A.9 don't match any code we have**, old or clean. They describe the right idea, but with other names, and A.8 applies dropout at a different point than the real code.
3. **Four functions in Table C.1 don't exist** in either version: `load_screening`, `find_same_spot`, `build_tracks` and `bootstrap_diff`.
4. **The website in Section 6.3.1 is not in `pipeline_core`.** It is in `app/`. The folder has a smaller page, `viewer/`, which shows the backtracking for one patient.

## 2. Decisions for the group

| # | Question | Recommendation |
|---|---|---|
| D1 | How do we handle the final Stage 2 results? | Add a short `ablation.py` to `pipeline_core`, made from `step5_ablation.py`. It should have only what Table 7.4 needs: the models, 50 epochs, five seeds and the paired differences. Otherwise the code we hand in doesn't produce our main result. |
| D2 | What about the other experiments (cross-validation, Grad-CAM, size, occlusion, Sybil and so on)? | Keep the results and leave out the code. Say so in one sentence (step 5). Add `step3_gradcam.py` (74 lines) as `gradcam.py` if you want Figure 7.2 covered. |
| D3 | The website paragraph? | Describe `viewer/` instead, and leave out the old website. |
| D4 | Do we hand in the trained CNN? | Yes, as `pipeline_core/models/cnn_final.pt` (1.2 MB). Without it, the reader needs one or two nights of downloads plus training before anything runs. |

The steps below follow the recommendations.

## 3. Name map

The report keeps "Step 1–4" and "Stage 1/2" as names for parts of the **method**. Only file names change.

| Step in the report | Old file | Clean file |
|---|---|---|
| Step 1 | `step1_cohort.py` | `build_cohort.py` |
| Step 2 | `step2_patches.py` | `extract_patches.py` |
| Step 3 | `step3_model.py` | `cnn.py` |
| Step 3 | `step3_train.py` | `train_cnn.py` |
| Step 3 | `step3_evaluate.py` | `evaluate_cnn.py` |
| Step 4a | `step4_sequences.py` | `backtrack.py` |
| Step 4b | `step4_embed.py` | `embed.py` |
| Step 4c | `step4_tracker.py` | `gru.py` |
| Ablation | `step5_ablation.py` | `ablation.py` (new, D1) |
| Settings | `config.py` | `config.py` |

| Old output | Clean output |
|---|---|
| `stage1_final.pt` | `cnn_final.pt` |
| `stage2_results.csv` | `gru_results.csv` |

The other file names in the report (`patients.csv`, `scans.csv`, `control_nodules.csv`, `index.csv`, `tracks.csv`, `embeddings.npz`, `done.txt`) are the same in both.

| Function in the report | Real function |
|---|---|
| `load_screening` | `load_scan` in `backtrack.py` |
| `find_same_spot` | `match` in `backtrack.py` |
| `build_tracks` | `run_patient` in `backtrack.py` |
| `bootstrap_diff` | `bootstrap` in `evaluate_cnn.py` |
| `grad_cam` | not in the folder (D2) |

## 4. The steps

Do them in this order. The code comes first, because the report should quote the final files.

### Step 1: Finish `pipeline_core`

- [ ] Add `ablation.py` (D1) and `models/cnn_final.pt` (D4, a copy of `models/stage1_final.pt`).
- [ ] Remove mentions of files we don't hand in:
  - `TESTING.md` in `evaluate_cnn.py` (lines 52 and 84) and `gru.py` (line 51)
  - "the main project" in `README.md` (last paragraph)
- [ ] Remove code that only our old tests used: `delong` and `sens_at_spec` in `evaluate_cnn.py`.
- [ ] Correct the comment at the top of `embed.py`: "anything the tracker gains comes from the history". The report now says that this isn't true.
- [ ] State at the top of `gru.py` that it is the first version (Table 7.3), and that the final results come from `ablation.py`.
- [ ] `viewer/server.py` looks for data in the parent folder if `pipeline_core` has none. Remove that, since the parent folder won't exist.
- [ ] `README.md`: add the step numbers from the report and `ablation.py`, and list which results the folder reproduces.
- [ ] Commit `viewer/`, `README.md` and `requirements.txt`. `viewer/` is not in git yet, so it would be missing from a fresh clone.

### Step 2: Test the folder on its own

- [ ] Copy `pipeline_core/` to an empty place outside the project, and add `cohort/`, `patches/` and `tracks/`.
- [ ] Run on the **validation split only**. Don't use `--test`: the report says that the final models were scored on it once.

| Command | Must give |
|---|---|
| `evaluate_cnn.py` | 0.962 over all patches, 0.945 against benign nodules |
| `gru.py --scans 2 --early` | 0.945 against 0.924 for the CNN, as in Table 7.3 |
| `ablation.py` (one year early) | 0.941 with history, 0.938 without, as in Table 7.4 (within 0.005) |

Only the small Stage 2 models are trained here, not the CNN. If a number is off, stop and find out why before editing the report.

### Step 3: Remove Table 6.7

All in `Drafts/Methodology_draft.tex`, unless noted.

- [ ] Delete the table (`tab:protocol`, lines 447–470). To be able to bring it back, move it to `Drafts/removed_table_6_7.tex`, which is not loaded by `master.tex`.
- [ ] Rewrite the paragraph "Other checks" (line 445), which introduces the table.
- [ ] `sections/appendix.tex`, line 156: remove the reference to the table.
- [ ] **Keep one fact that is only in this table:** the test on large benign nodules used 66 nodules from 60 participants outside our cohort. Put it in Section 7.4 (`Drafts/Tools_and_dataset_draft.tex`), where that result is given.

It is the last table in Chapter 6, so no other table changes number.

### Step 4: Replace the old names

| Where in the report | File and line | Change |
|---|---|---|
| Section 6.3, opening | `Methodology_draft.tex`, 75 | Say that the code is handed in as `pipeline_core`. It says "four steps, each a short script", but steps 3 and 4 have several, so reword. |
| Figure 6.3 | `figs2/pre_pipeline.pdf` | Shows `stage1_final.pt` and `stage2_results.csv`. It is a ready-made PDF, so change `tikz/overview.tex` and export it again. Move the labels that touch the arrows at the same time. |
| Section 6.3.1 | `Methodology_draft.tex`, 96 | Replace the website paragraph (D3). |
| Section 6.7, Step 4a | `Methodology_draft.tex`, 399 | "at most three scans in memory" → two, as `backtrack.py` states. |
| Section 6.7, Step 4b | `Methodology_draft.tex`, 419 | `stage1_final.pt` → `cnn_final.pt`. |
| Listings A.1–A.6 | `appendix.tex`, 5–62 | Only the file name in the caption. The code already matches. |
| Listings A.7–A.9 | `appendix.tex`, 65–92 | Replace the code with the real lines: `match` (`backtrack.py`), `Tracker.forward` (`gru.py`) and `bootstrap` (`evaluate_cnn.py`). Correct the captions. |
| Table C.1 | `appendix.tex`, 130–158 | New file and function names, and a column with the step number. Remove the Grad-CAM row, unless you add `gradcam.py`. The ablation row now points to `ablation.py`. |
| Table D.1 | `appendix.tex`, 163–205 | `config.py` is still right. Check each value against the clean files, including `ablation.py`. |

Also add the file name where each step is introduced (Sections 6.4–6.7), for example "Step 2 (`extract_patches.py`)". Then the reader can go from the text to the code.

### Step 5: Be open about what is not handed in

- [ ] Add one or two sentences in Section 6.8, in place of the old paragraph. Suggestion:

  > The code handed in with this report covers the pipeline and the comparison in Table 7.4 on the validation and test splits. The cross-validation, the remaining checks in Chapter 7 and the comparison with Sybil were run with separate scripts, which are not included.

- [ ] Read Chapter 7 once and check that no experiment depends on Table 6.7 to be understood. The encoder swap and the tracker sizes (Section 7.6) will then be described only in Chapter 7 itself, so add half a sentence to each if needed.

### Step 6: Check that nothing is left

- [ ] **Old names in the source.** This must find nothing in files that `master.tex` loads:
  ```
  grep -rnE 'step[0-9][a-z]?\\?_|stage[12]\\?_(final|results)|tab:protocol|comparison/|find\\?_same|load\\?_screening|build\\?_tracks|bootstrap\\?_diff' Drafts sections tikz figs2
  ```
- [ ] **Old names in the PDF.** Search the text of `master.pdf` for `step1_` to `step6_`, `stage1_` and `stage2_`. This also covers text inside PDF figures, which the search above can't see.
- [ ] **Functions.** A small script checks that every file and function in Table C.1 exists in `pipeline_core`.
- [ ] **Listings.** The same script checks that every line of Listings A.1–A.9 is in the file named in its caption.
- [ ] **Build.** No errors, no undefined references, no "??".
- [ ] **By eye.** Figure 6.3, Section 6.8, and Appendices A, C and D.

### Step 7: Pack the hand-in

- [ ] Update `CHANGES.md` with a section for this round, and make a new `master_changes.pdf`. The current one still shows Table 6.7.
- [ ] Hand in the final PDF and `pipeline_core/`, without `__pycache__/` and without patient data (`cohort/`, `patches/`, `tracks/`).
- [ ] Unpack the final zip in an empty folder and run `python train_cnn.py --help` and `python gru.py --help`, to see that all files are there.
- [ ] Keep the old scripts and results in the repository. We may need them to answer questions at the exam.
