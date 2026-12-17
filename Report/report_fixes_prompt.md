# Final fixes to our P5 report before hand-in

You are editing the LaTeX source of our P5 project report (Aalborg University, Computer Science). You have the whole report and the project's code, including its output files (CSVs, logs, figures).

**What the report is about.** The project asks whether following a lung lesion across NLST CT screenings (T0, T1, T2) separates cancer sites from benign nodules better than a single scan does, at the lesion level. There are two stages. Stage 1 (PatchCNN, 291,345 weights) is a small 3D CNN that scores a 64 mm cube around a lesion whose location is known. Stage 2 walks the lesion back to earlier screenings by matching the anatomy, embeds each cube with the frozen Stage 1 encoder, and reads the sequence with a GRU (61,889 weights). The main result is negative: the history adds nothing we can measure.

The report is nearly finished. Make the ten fixes below. They are ranked by how much they matter to an examiner. Do Fix 1 first. Do Fixes 9 and 10 last, because the earlier fixes move sections around.

## Ground rules

1. **Never invent or estimate a number.** Every number you add or change must come from the code's output files or logs, or from re-running an analysis script that already exists. Never retrain a model. If you cannot find or reproduce a number, put a visible `\todo{...}` in the text (or red text, if todonotes isn't loaded) and list it in your final summary.
2. **Don't make results look better.** Where the text claims more than the results show, weaken the text. Never touch the results to fit the text.
3. **Keep our voice:** plain, short sentences, British spelling (most of the report already uses it: normalise, analyse, colour). Add no filler.
4. **Change only what the items ask for.** Don't rewrite sections that are fine.
5. **Find passages by the quoted text below**, not by line numbers. Check `main.tex` for which files are in the build. Note: the file `Tools_and_dataset_draft.tex` actually holds the Evaluation chapter (`\label{ch:eval}`).
6. **Don't delete files.** To take a file out of the build, comment out its `\input`/`\include`.
7. **Decisions for the group:** if a fix needs a decision only the group can make, take the more conservative option and list it under "Open questions".
8. **When you are done:** the report must compile with no undefined or multiply-defined labels, references or citations. Then give (a) a changelog per fix (file, what changed, why), (b) every number you could not confirm, and (c) open questions for the group.

---

## Fix 1: Take obsolete drafts out of the build

**Problem.** Several files are left over from earlier phases and contradict the final report:

- **`introduction.tex`** (`\chapter{Introduction} \label{cha:introduction}`) is an old introduction. It contains:
  - an old problem statement ("How accurately can machine learning detect meaningful changes in multi-temporal lung CT scans…") and an old scope (a change-detection model predicting T2 from T0/T1);
  - personal notes ("In my opinion", "I tried to understand…", "what I thought we agreed on");
  - placeholder citations ("[1,2]", "(2,3)", "[3]") and raw URL footnotes.

  `Intro_draft.tex` is the current introduction.
- **`draft.tex`** is a brainstorm. It has SVM, GNN and U-Net ideas, the "Use cases - ideas" section, group members' names ("Eman:", "Mobina:", "Shahed:"), "-----" separators and invented "Performance Targets" such as "≥ 98%" matching accuracy.
- **`Stage_1.tex`** holds two old chapters ("Stage 1 of our model" and "Stage 1 Architecture and Implementation") that duplicate Methodology Step 3. They also contain wrong statements:
  - the model "determines whether there is a malignant tumor, a benign tumor or no tumor" (the model is binary);
  - the Sybil annotations "definitively identify whether each candidate nodule eventually developed into a malignant tumor, remained a benign tumor, or was non-tumorous" (the boxes exist only for cancers; see "Radiologist Annotations");
  - the extra 8 voxels are "to prevent edge artifacts during convolution" (they are there for the random-shift augmentation);
  - "Sybil (2022)" (Sybil was published in 2023).

  It also uses an AI-generated image (`Gemini_Generated_Image_…jpeg`) twice, defines the label `fig:patch` three times, and ends mid-sentence.
- **`Dataset.tex`** is empty. Fix 7 fills it.

**Do.**
- Take `introduction.tex`, `draft.tex` and `Stage_1.tex` out of the build.
- Before that, keep only material the final report lacks, and only where it is correct. For example, the Hounsfield-unit reference values in `draft.tex` could go into Background "CT scan representation", with a citation. The trailing "10", "11" and "12" after those values are copy-paste footnote numbers; drop them.
- Make sure no remaining chapter refers to a label that only existed in a removed file (for example `cha:introduction`).

**Done when:**
- the report has exactly one Introduction and one Problem Statement;
- Stage 1 is described only in the Methodology;
- no group members' names remain;
- no AI-generated figure remains.

---

## Fix 2: Make the framing match what we actually did

**Problem.** The Introduction, Problem Statement and Related Work promise patient-level prediction of future risk over long horizons. What the project actually does is lesion-level discrimination of a lesion whose location is given, at the anchor screening (usually the last one before diagnosis) and one screening earlier. Examiners check the problem statement against the method first.

**Places to fix:**

- **Problem Statement chapter, opening.** It says "determining whether this information can improve lung cancer risk prediction over longer periods" and "improves future lung cancer risk prediction". We never test longer horizons; our earliest point is the one-year-early window.
- **Hypothesis 1.** It says "will improve lung cancer risk prediction". It should be about lesion-level discrimination, as in the problem statement in the quote box. Keep hypothesis 2 (larger gains at earlier screening positions); it is tested.
- **"Approach" section:**
  - "Its output is used to estimate the patient's risk of developing lung cancer": the output is a lesion cancer score, not a patient risk.
  - "Finally, we compare our model's predictions with those of Sybil, which serves as our baseline model": this contradicts "Stage 1 … serves as our primary baseline model" in the same section, and it contradicts Methodology constraint C1. Stage 1 and the score trend are the baselines. Sybil is an external reference point, reported in Evaluation "Comparison with Sybil".
  - The section restates the whole method. Shorten it to an overview that points to the Methodology chapter.
- **Scope.** "Predicting uncalibrated risk score associated with future cancer diagnosis" should become "an uncalibrated lesion-level cancer score".
- **Headings and typos.** `\chapter{Problem Statement}` is followed by `\section{Problem Statement}`: rename the section (for example "Problem Statement and Hypotheses"). Also fix "$T_2$., corresponding".
- **Related Work, "Research Gap and Project Positioning".** Criticising Sybil and Ardila for not covering long horizons is fine as a description of their work. The gap section must not imply that we close that gap. It should claim only what we did: a fixed lesion cube, a GRU, and a comparison with a single-scan model at the anchor and one screening earlier.
- **Reference wording.** The last paragraph of `Intro_draft.tex` already frames the task correctly; use it as the wording to align with.

**Do.** Edit these passages so that every chapter states the same task: lesion-level discrimination of cancer-associated sites from presumed benign nodules, given the lesion's location, at the anchor and one screening earlier. Keep the motivation that history might help. Remove promises about long horizons and patient risk.

**Done when:**
- Introduction, Problem Statement, the Research Gap section, Methodology and Conclusion all describe the same task;
- Sybil is never called "our baseline".

---

## Fix 3: Add results for RQ2, the tracking accuracy

**Problem.** RQ2 asks: "Can the same lesion be found again automatically in earlier screenings, and how accurately?"

- The Methodology promises an answer: "The distance is recorded before snapping, allowing us to evaluate the alignment accuracy against radiologist annotations for RQ2."
- The Conclusion claims the tracking "successfully located earlier versions of the same lesions".
- But the Evaluation never reports tracking accuracy. It has only example tiles (`fig:tracker-examples`) and the check on the snapping hint.

**Do.**

1. Find the logged distances before snapping and the NCC scores in step 4a's code and outputs (`step4_sequences.py`, `build_tracks`, the tracks CSV). If they were not logged, compute them from the existing tracks and coordinates. This is analysis only; don't retrain anything.
2. Add a short section to the Evaluation chapter, before "Stage 2: Does the History Help?", for example "Tracking: Can the Lesion Be Found Again? (RQ2)". Report, from the data:
   - **Distance to the known centre.** For every earlier screening that has a known lesion (a radiologist box for cancers, a recorded nodule for benign ones): the distance between the anatomy match before snapping and the known centre. Give the median, the interquartile range, and the share within 5, 10 and 15 mm. Split by cancer vs benign, and by one vs two screenings back if possible.
   - **Snapping.** How many points were snapped to a known lesion and how many kept the anatomy match only.
   - **NCC scores.** Their distribution, and whether a low NCC goes with a large error, if that is easy to compute.
   - **Failures.** Unreadable screenings, and tracks matched across a gap.
   - **Global vs local alignment**, if the logs allow: the error after the centre-of-mass step alone, compared with the error after the NCC step.
3. Keep it to one table or figure plus a paragraph. Say which participants are used (tracking learns nothing, so all participants may be used; otherwise use validation, like the rest of the chapter).
4. Check the caption of `fig:tracker-examples`. The source contains `% TODO: confirm the number is the NCC score`. Confirm it in the plotting code, fix the caption if needed, and remove the TODO.
5. Make the "snapping hint" paragraph in "Can We Trust the Numbers?" and the Methodology's sentence about RQ2 refer to the new section.

**Done when:** the Evaluation answers RQ2 with numbers taken from our outputs.

---

## Fix 4: Make the Methodology and Appendix describe what the Evaluation reports

**Problem.** The Evaluation changed the Stage 2 protocol and added experiments that the Methodology and Appendix don't mention. The Evaluation also contradicts some claims made in the Methodology.

**a) Stage 2 training protocol.**
- What the Methodology ("Step 4b and 4c") and Appendix Table `tab:hyperall` say: Stage 2 trains for 300 epochs and keeps the epoch with the best validation AUC.
- What the Evaluation ("Validation, test and fixed training") says: that was only the first version. Every reported Stage 2 model is trained for a fixed 50 epochs, five times from different random starts, and averaged.

Update Methodology 4c and the appendix to describe the final protocol. Mention the first version (best of 300 epochs) as the one reported in `tab:s2` for reference. Take the exact settings from the code, including how the five runs are combined: averaged scores before computing the AUC, or averaged AUCs.

**b) Experiments the Methodology never describes.** Each of these appears in the Evaluation:
- the ablation models in `tab:eval-stage2`:
  - a new final layer on the newest cube;
  - an MLP on the newest cube;
  - the GRU fed the newest cube twice;
  - an MLP with both screenings side by side;
- five-fold cross-validation over training + validation, with Stage 1 retrained in each fold;
- the size-only baseline (solid part measured in the cube);
- the external set of benign nodules of 8 mm or more, and the size-matched comparison (±2 mm);
- occlusion (the central 16 mm replaced with air);
- the re-cut without snapping;
- the check with controls cancer-free for 4 years;
- the scanner check on random lung cubes.

Add a short "Evaluation protocol" subsection to the Methodology: one table or paragraph that lists each experiment, what it tests and which script runs it. Check each description against the code.

**c) The claim of a controlled comparison.** The Methodology says:
- in "Why two stages": "any difference between the two can only come from the history. This is what makes RQ3 a controlled comparison";
- in "Frozen Embeddings", reason 1: "any gain must come from history".

The Evaluation shows this is not true. Besides seeing the history, the tracker also has a new final layer, trained only on cancer vs benign, with far more weights (see the paragraph that starts "Figure~\ref{fig:delta} shows…"). Reword both places, briefly:
- the frozen encoder holds the image representation fixed;
- the clean test of the history is the same GRU with and without it (rows 5 and 4 of `tab:eval-stage2`).

**d) Use of the test split.** Three statements conflict:
- Methodology: "the test set is evaluated once";
- Evaluation: "The test split was kept locked and opened once at the very end";
- Evaluation: "Before this evaluation, the test split had been used by earlier versions of the pipeline that have since been replaced."

Use the third, honest version, unless the code history clearly shows otherwise. State it the same way in all three places.

**Done when:**
- every number in the Evaluation could be reproduced from the Methodology plus the Appendix;
- no sentence in the Methodology is contradicted by the Evaluation.

---

## Fix 5: Correct statements that contradict our results or are factually wrong

Fix each of these in place.

1. **Methodology, "Activation functions: / ReLU:".** It says ReLU helps "capture relationships between the Sybil risk predictions at T0 and T1, as well as the time interval between the scans". This is left over from the abandoned MLP design: the CNN reads CT patches, with no Sybil inputs and no time interval.
2. **Methodology, "Sigmoid:".** It says the output maps to probabilities "corresponding to a risk range of 0% to 100%" that "can be interpreted as estimated lung cancer risks". This contradicts Step 3 ("Because of the class weight, the output is not a calibrated probability. It is called a cancer score") and the Evaluation's AUC section.
   - Preferred fix for items 1 and 2: delete the whole "Activation functions" section. It sits oddly after Step 4 and repeats the Background chapter.
   - Instead, add one or two sentences to Step 3 "The Network": ReLU in the blocks; sigmoid maps the logit into (0, 1), and because of the class weight the value is a ranking score. Refer to Background `eq:relu` and `eq:sigmoid`.
   - Update the chapter's opening paragraph, which announces "the selection of activation functions".
3. **Conclusion, "Nodule size bias".** It says "Our results indicated that nodule size alone was a strong predictor of malignancy." That is the opposite of what we found:
   - size alone reaches 0.566 on validation and 0.779 on test;
   - the Evaluation concludes that Stage 1 is "not a size detector, but part of its headline number comes from our benign nodules being small" (0.795 against benign nodules of 8 mm or more, 0.840 size-matched).

   Rewrite the premise. The natural further work is training with more large benign nodules; the commented-out paragraph below already says this.
4. **Conclusion, limitation 4.** It says the findings "cannot be universally generalised to asymptomatic populations". NLST participants were asymptomatic. The real limitation is the population: heavy current or former smokers aged 55–74 at US centres in 2002–2004. Results may not carry over to lower-risk people, never-smokers, other countries, or today's scanners.
5. **Intro_draft.tex.**
   - "since the condition is stable but of course that does rule out malignancy" should say "does **not** rule out malignancy".
   - Clean up the neighbouring sentences: "Because identifying cancer on a CT scan is not always straightforward." is a fragment, and "Eg." should be "For example,".
   - If you state how long a nodule must stay stable, cite a guideline (Fleischner Society or Lung-RADS); otherwise keep the statement general.
6. **Related Work, accuracy vs AUC.**
   - "an increase in accuracy from 68.7% to 76.1%": in Tammemägi et al. (2019) these are AUCs, 0.687 → 0.761, on ACRIN validation data. Fix the wording.
   - Sybil's Korean evaluation, "accuracy of 86% … decreased to 74%": these are almost certainly (time-dependent) AUCs too. Check the cited paper, and check the cohort size (21,087) against it.
7. **Wrong counts.**
   - Background: "Training is a loop of six steps". The figure and the subsections show five.
   - Methodology: "Four arguments decide for option E". Five paragraphs follow: patches, small network, two stages, 3D, GRU.
8. **Evaluation, "Grad-Cam".** "central $\text{243}\times\text{mm}^3$ cube" should be the central 24 mm cube, as in "Where does it look?".
9. **Evaluation, occlusion.** The text says "Replacing the central 16 mm of every cube with air" and then refers to "the covered sphere". Check in the code whether a cube or a sphere was covered, and use the same word in both places.
10. **Hardware.**
    - The CPU is an Intel Core **Ultra 7** 265KF, not "Core i7-265KF".
    - Constraint C3 says "One consumer GPU", while Hardware lists two machines (RTX 4080 SUPER and RTX 4090). Reconcile them, for example "one consumer GPU per run".
11. **Methodology, dangling sentence.** The `\cref{eq:stage2}` sentence ends with a dangling fragment: "… how cancer-like is it?" and, compared with Stage~1."
12. **Evaluation, Stage 1 section.**
    - "trained … on 7,562 patches from 4,605 scans": 4,605 is the number of scans processed across all three splits. Clarify.
    - Do the same for "final model (4,605 scans, 120 epochs)" in the Grad-CAM text.

**Done when:** none of these sentences remains, and no sentence contradicts a table.

---

## Fix 6: Rewrite the Conclusion so it answers every research question

**Problem.** The Conclusion:
- answers only the problem statement and hypothesis 1;
- never answers RQ1, RQ2 and RQ3 one by one, and never addresses hypothesis 2;
- claims the tracking succeeded without giving numbers;
- contains the errors listed in Fix 5;
- has an incomplete, informal limitations list (the first item starts with "Furthermore"; another says "we don't have anything that explicitly tells it");
- uses `\subsection` directly under the chapter.

**Do.** Use `\section` headings in this order:

1. **Answer to the problem statement.** Keep the current core: no measurable gain.
2. **One short paragraph per research question**, each with its key numbers from the Evaluation:
   - **RQ1:** Stage 1 reaches an AUC of 0.945 (validation) and 0.964 (test) against our benign nodules, but about 0.80–0.84 against large benign nodules.
   - **RQ2:** the tracking numbers from Fix 3.
   - **RQ3:** the differences between history and no history are within ±0.01, and every confidence interval includes zero; the one-year-early gain over Stage 1 comes mostly from the new final layer.
3. **Both hypotheses, answered explicitly.** For H2: Stage 1 leaves more room at earlier screenings (1 − AUC grows from 2.8% to 6.6% to 13.9%), but the history did not use that room.
4. **Strengths.**
5. **Limitations**, in full sentences. Include at least these; all of them are already in the Evaluation:
   - few cancer tracks (36 on validation and 21 on test one year early, about 100 in training), so the intervals are wide;
   - the frozen encoder learned "is it cancer now", not change over time;
   - the lesion is given: cancers are located by radiologist boxes drawn in hindsight;
   - the one-year-early result assumes we know which lesion becomes cancer; from the T1 records alone it was found for only 6 of 26 participants;
   - Stage 1's headline AUC is helped by our benign nodules being small;
   - the labels: "benign" means never diagnosed during follow-up, and precursors are labelled as cancer;
   - the test split was used by earlier versions of the pipeline (as written in Fix 4d);
   - the comparison with Sybil favours our model;
   - the population (Fix 5, item 4);
   - some Stage 1 patches may come from series with a missing slice (the bug described in Step 2).
6. **Further work.** Keep the existing ideas, and fix "Nodule size bias" as in Fix 5, item 3.

If the report template or `main.tex` has a Discussion chapter, move the interpretation there ("Why might the history not help?", the interpretation of the Sybil comparison). Add no new results in the Conclusion.

**Done when:** every research question and both hypotheses have an explicit answer with numbers.

---

## Fix 7: Put the dataset before the method, and remove duplicate sections

**Problems:**

- **Dataset in the wrong place.** `Dataset.tex` is empty, while the dataset description ("The National Lung Screening Trial", "Radiologist Annotations", `tab:nlst`, `fig:nlststructure`) opens the Evaluation chapter. The Methodology, which comes earlier, already depends on it (`\cref{sec:annotations}` in constraint C2 and in "Who is in the Study").
- **Broken reference.** "Radiologist Annotations" is a `\section*` carrying `\label{sec:annotations}`. An unnumbered section can't be referenced, so the cross-reference points to the NLST section instead.
- **Sections in the wrong chapter.**
  - "Technology and Tools" (Server and Hardware, both `\section*`) is implementation, but sits in the Evaluation.
  - "Dataset and Label Uncertainty" repeats the "Labels" paragraph of "Can We Trust the Numbers?" and partly contradicts it: it says we "assume that the cancer was also there at the time of the scan", while the Methodology explains that precursors are labelled on purpose.
- **Grad-CAM results appear twice:** in the "Grad-Cam" section (centre score 0.04 → 0.77, sixteen cancers) and again in "Where does it look?".
- **Background chapter problems:**
  - its opening promises "machine learning for longitudinal cancer-risk prediction" (that section is commented out) and "the concept of tracking" (there is no such section);
  - it starts with `\subsection{CT scan representation}` before any `\section`;
  - it has a placeholder figure (`image.png`, caption "CT").

**Do:**

- **Dataset chapter.** Fill `Dataset.tex` as a "Dataset" chapter and place it just before the Methodology in `main.tex`. Move "The National Lung Screening Trial" and "Radiologist Annotations" there, the latter as a numbered `\section`, together with their table and figure. Point to `tab:vars` in the appendix. Update the Evaluation's opening ("It starts with evaluating the dataset"). Keep the order of the other chapters.
- **Hardware and software.** Move "Technology and Tools" into the Methodology's "Implementation" section as a short subsection. List the main libraries the code imports (for example PyTorch, SciPy, scikit-learn, scikit-image, idc-index; check the imports). For the "Server" paragraph, either state concretely what the website did for the project or cut it.
- **Label uncertainty.** Merge "Dataset and Label Uncertainty" into the "Labels" paragraph. Keep its valid point (the diagnosis date is not the date the cancer started) and make it agree with the precursor reasoning. Move or cut the paragraph praising NLST.
- **Grad-CAM.** Keep the method in a section titled "Grad-CAM" and cite Selvaraju et al. Give the results once, under "Where does it look?".
- **Background.** Either add a short section on matching anatomy between scans (normalised cross-correlation) or drop "tracking" from the chapter's opening. Turn the CT subsection into a section. Replace the placeholder figure with a real image and its source, or remove it.

**Done when:**
- the dataset is described before the method;
- no result paragraph appears twice;
- every `\cref` points to the right place.

---

## Fix 8: Close every TODO and placeholder, and check the numbers against the code

**Known open items:**

- **Methodology Step 1.** The footnote `\confirm{To confirm:} the reason the one remaining annotated participant was not included.` (581 annotated participants, 580 cases). Find the reason in the output of `step1_cohort.py`, write it in one clause, and remove `\confirm`.
- **`fig:tracker-examples`.** The NCC TODO (see Fix 3).
- **`fig:aucc`.** It loads `figs2/pre_early.pdf`, but the caption describes a synthetic threshold/ROC/bootstrap figure. Check that the file really shows that; the file name suggests another figure.
- **Background.** The placeholder figure (see Fix 7).
- **Whole source.** Search for `TODO`, `\todo`, `\confirm`, `XXX`, `??`, `[1`, `(2,3)` and red text. Close each one or list it.

**Numbers to check:**

- **Validation cases.** Validation has 87 cases, but the Evaluation says "180 cancer patches from 86 participants". Find out why one case has no cancer patch (probably an unreadable scan) and add one clause, or correct the number.
- **Sybil comparison.** The caption says "on scans neither model was trained on". Sybil was itself trained on NLST, so confirm in the code that Sybil's own training and development scans were excluded. If they weren't, fix the caption and add the caveat.
- **Unexplained numbers.** "Similarly, anchored at T1 and T2, the tracker reaches 0.988 and 0.972, against 0.989 and 0.970 for Stage 1." These numbers are in no table, and it isn't clear which windows they come from. Explain them or remove them.
- **Two different "tracker vs Stage 1" results on test.** The text says the original tracker "gains +0.021 … from −0.064 to +0.113". The table row "5 − 1" for test says +0.011 [−0.081, +0.113]. These are different models; make the text say so, so it doesn't read as a mismatch.
- **Spot-check the main tables** against the output files: `tab:cohort`, `tab:tracks`, `tab:eval-stage1`, `tab:s2`, `tab:eval-stage2` and `tab:sybil`.

  The internal arithmetic has already been checked and is consistent: the weight counts (291,345; 61,889 and 37,313), the patch, track and cube totals, the disk sizes, the class weight 9.7 and the 616 misordered pairs. Change these only if the output files disagree.

**Done when:**
- no TODO or placeholder remains in the PDF;
- your summary lists every number you could not confirm.

---

## Fix 9: Fix citations and cross-references

**Hard-coded numbers.** They break as soon as chapters move, and Fix 7 moves them. Replace with `\cref`:
- Evaluation: "Figure~6.8" → `\cref{fig:patches}`; "Section~6.2" → `\cref{sec:rationale}`;
- Evaluation: "Section~6.7.1" and "Section~6.7.2" → add labels to "Finding the Lesion in Earlier Screenings" and "Frozen Embeddings", and reference those;
- Background: "Eq. 4.4" → `\cref`.

Then search for any other "Section~<digit>", "Figure~<digit>", "Table~<digit>", "Chapter~<digit>" or "Eq. <digit>".

**Duplicate labels.** `eq:bce` is defined twice in Background (plain and weighted cross-entropy). Rename the second one `eq:wbce`. In Methodology Step 3, make "the weighted binary cross-entropy of \cref{eq:bce}" point to `eq:wbce`.

**Missing citations.** Check the .bib first, then add entries in the existing style:
- Grad-CAM (Selvaraju et al., 2017);
- Adam (Kingma & Ba, 2015);
- the bootstrap (Efron & Tibshirani);
- ROC/AUC (Hanley & McNeil, 1982, or Fawcett, 2006);
- normalised cross-correlation / template matching (for example Lewis, 1995);
- the software: PyTorch, scikit-learn, SciPy, scikit-image and idc-index.

**Claims about other work.** Check these against the sources:
- **Related Work, Farina et al.:** "their evaluation does not compare the longitudinal model with a single-scan model on the same lesions, nor does it report how the benefit of history varies with the position in the sequence". Verify this in the paper, and soften it if you can't confirm it.
- **Related Work, the nodule-evolution framework (`FullScanPrediction`):** the text says it "does not isolate the pure effect of temporal change", but the paragraph before reports its single-timepoint (0.81) vs two-scan (0.86) comparison. Make the two sentences agree.
- **Related Work, "Lesion-Level Prediction":** it begins "A third position is taken by…", but it is the second subsection. This is left over from an old structure.
- **Introduction, WHO figure:** "around 10 million deaths annually (in 2024)". Check the year on the cited WHO page; the usual figures are "nearly 10 million deaths in 2020" and 9.7 million for 2022.
- **Introduction, Statista figure:** move its `\cite` inside the caption braces.

**Done when:** a compile with bibtex/biber leaves no "??" or "[?]" in the PDF.

---

## Fix 10: LaTeX and language clean-up

Do one pass over all chapters.

**Quotes.** Straight double quotes render as two closing quotes in LaTeX. Use ``…'' or `\enquote{}`. Examples: Methodology "Does this cube contain cancer?" and "Given how this spot changed…", and Intro_draft "Most people with lung cancer…".

**Broken text:**
- a stray markdown `---` on its own line in Methodology Step 3, just before "The patches are served by a PyTorch Dataset"; it renders as a dash;
- the broken heading `\subsection{Labels at Three L` / `evels}`;
- "introduced in \cref{eq:walk}." followed by "through three steps": remove the stray full stop.

**Math, units and notation:**
- **Math mode.** "The input patch x", "w denotes", "b the bias" and "function,$\sigma$" all need math mode and spacing.
- **Units.** "the cube of $64^3$\,mm" means a cube 64 mm on each side: write "a 64\,mm cube" or "$64\times64\times64$\,mm" consistently. Do the same for 72 and 48.
- **Notation clashes:**
  - in `eq:tracker`, $x_t$ is the GRU input, while $x^t$ is the patch;
  - $c$ is the tracker's output bias and also the lesion centre;
  - the time index is a superscript in `eq:walk` ($\mathbf{c}^{t-1}$, $V^t$) but a subscript in the walk-back subsection ($c_{t-1}$, $\mu_t$, $V_1$).

  Pick one convention, for example superscript time, $u_t$ for the GRU input and another symbol for the bias, and apply it in the Methodology and Background.

**Typography and typos:**
- `\\` at the ends of paragraphs (Intro_draft, Background, conclusion): use blank lines instead.
- Typos: "trainging" (Background figure), "preproccessing" (Intro_draft), "Grad-Cam", "Eg.", "lesion detection,and", "Machine learning methods, have shown", "Figure~ \ref".
- Use British spelling throughout. "colors" and "colours" both appear in the Grad-CAM paragraph; "analyzing" appears in the Problem Statement.

**Register.** The plain style of the Evaluation works. A few analogies read as chatty in a report:
- "like an answer key telling you where to look";
- "If a dish tastes better after four changes to the recipe…";
- "like covering part of a photo".

Rephrase them neutrally, and list them under open questions in case the group wants to keep them.

**Appendix.** Use `\appendix`, and make "Functions by Step", "Hyperparameters and Training Runs" and the listings appendix chapters with clear titles (not just "Appendix").

**Finally,** compile and report any remaining warnings: undefined or multiply-defined labels, and overfull boxes wider than 10pt.
