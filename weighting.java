\chapter{Evaluation}
This chapter evaluates the developed models' ability to detect and rank cancerous lesions in CT scans. It examines Stage 1's discrimination between cancerous and benign nodules and whether incorporating historical screening information through Stage 2 improves performance. AUC is used as the primary evaluation metric, while Grad-CAM visualizations provide insight into model attention. The chapter also considers screening time points, dataset and label uncertainty, and computational requirements to assess the models' performance, limitations, and potential benefits of temporal information.
\section{Area Under the Curve (AUC)}
\label{sec:auc}
Both stages output a continuous cancer logit score rather than a binary classification (cancer/benign) decision. Since class weighting can shift the resulting scores, they should be interpreted as ranking measures, where higher values indicate a greater likelihood of a lesion being cancerous, rather than as calibrated probabilities. To evaluate the model's ability to assign higher scores to cancerous lesions than to benign nodules, we use the area under the receiver operating characteristic curve (AUC). Theoretically, the AUC represents the probability that, when randomly selecting one cancer site and one benign nodule, the cancer site receives the higher score:

\begin{equation} \mathrm{AUC} = P(\mathrm{score}{\mathrm{cancer}} > \mathrm{score}{\mathrm{benign}}) \end{equation}

\begin{figure}[H]
\centering
\includegraphics[width=0.6\linewidth]{figs2/pre_early.pdf}
\caption{Measuring a classifier (synthetic scores). (a) A threshold splits the scores of two overlapping
classes. (b) The ROC curve traces all thresholds; its area is the AUC, and the dot marks the operating
point at 90\% sensitivity. (c) Recomputing the AUC on 2,000 resamples gives its 95\% confidence interval
(dashed).}\label{fig:aucc}
\end{figure}


An AUC of $0.5$ corresponds to random guessing and ranking (equivalent to a coin flip), whereas an AUC of $1.0$ represents perfect discrimination. Its complement, $1 - AUC$.
, gives the proportion of cancer--benign pairs that are ranked in the wrong order. For example, across the 36 cancer sites and 225 benign nodules in the three-screening and one-year-early validation windows, a total of

\begin{equation} 36 \cdot 225 = 8{,}100 \end{equation}

cancer--benign pairs can be evaluated. A Stage 1 AUC of $0.924$ in the one-year-early window corresponds to approximately

\begin{equation} (1-0.924) \cdot 8{,}100 \approx 616 \end{equation}

incorrectly ranked pairs (7.6\%). This also illustrates why relatively small improvements in AUC can represent substantial reductions in ranking errors at the upper end of the scale. For instance, an increase from $0.94$ to $0.96$ reduces the number of incorrectly ranked pairs by approximately one-third.

We rely on the AUC as our primary evaluation metric because it requires no classification threshold, is invariant to changes in cancer prevalence across subsets, and is unaffected by order-preserving score transformations. However, a high AUC only measures ranking performance; it does not reveal the basis on which the model assigns high scores to individual lesions.

In particular, strong performance may arise from shortcut learning, whereby the model relies on false or unrelated image features, such as the chest wall or lung boundaries, rather than features of the nodule itself. To investigate whether the model's predictions are grounded in the lesion rather than such potentially confounding visual cues, we employ Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize the image regions that contribute most strongly to its predictions.


\section{Grad-Cam}
Gradient-weighted Class Activation Mapping (Grad-CAM) is a visualisation technique used to identify the regions of an input image that contribute most strongly to a convolutional neural network's prediction. It operates by weighting the feature maps of the final convolutional layer according to their sensitivity (gradients) with respect to the model's output. Positive contributions are subsequently retained through a ReLU activation, producing a spatial heat map that highlights the regions most influential to the prediction. In the resulting visualisations, warmer colors (e.g., red and orange) indicate regions with a stronger positive contribution to the model's prediction, whereas cooler colours or unhighlighted regions (e.g., dark blue) indicate comparatively little or no contribution. Conceptually, gradients quantify how sensitive the model's output is to changes in individual feature maps, thereby providing an indication of which visual features have the greatest influence on its prediction.

In our evaluation, Grad-CAM visualisations indicate that Stage 1 progressively shifted its attention towards the lesion during training (Figure~ \ref{fig:gradcam}). Specifically, the centre score, defined as the proportion of activation heat contained within the central 
243
 
m
m
3
 cube surrounding the lesion, increases from $0.04$ in the earliest training run (200 scans, 40 epochs) to $0.77$ in the final model (4,605 scans, 120 epochs). For reference, evenly distributed activation heat would yield an expected centre score of $0.05$. As illustrated in Figure \ref{fig:gradcam}, the earlier training runs frequently directed attention towards surrounding anatomical structures, such as the chest wall and lung boundary, while nevertheless assigning relatively high cancer scores to some lesions. In contrast, the final model consistently concentrates its attention on the lesion itself across all sixteen examined validation cancers, including those located adjacent to or in contact with the chest wall. These findings provide evidence that the final model's predictions are primarily informed by lesion-specific features rather than surrounding anatomical structures, thereby reducing concerns regarding shortcut learning in the examined cases.
 
\begin{figure}[htbp]
\centering
\includegraphics[width=0.9\linewidth]{figures/gradcam_matrix3.pdf}
\caption{\textbf{Where Stage 1 looks: the same three validation cancers in five training runs.}
Grad-CAM heat on the middle axial slice; the lesion is at the centre of every cube. The number above
each tile is that run's score. Early models put the heat on the chest wall; from 2{,}130 scans and
especially with 80--120 epochs, it moves onto the lesion.}
\label{fig:gradcam}
\end{figure}

\newpage

\section{Stage 1: Single Scan Classification and Earlier Scans}
As described earlier, Stage 1 consists of a compact 3D convolutional neural network (PatchCNN), comprising 291,345 trainable parameters. The model evaluates a 64 mm64\text{ mm} cubic region centred on a lesion, extracted from a stored 72 mm72\text{ mm} cube and resampled to an isotropic voxel spacing of 1 mm1\text{ mm}. The final training run was conducted over 120 epochs using 7,562 training patches, comprising 704 cancer patches and 6,858 non-cancer patches. To account for class imbalance, a cancer class weight of approximately 9.7 was applied. The training data were derived from 4,605 scans. Evaluation was performed on 1,623 validation patches, consisting of 180 cancer patches (representing 86 participants), 765 benign nodules, and 678 randomly sampled lung cubes.

\begin{table}[htbp]
\centering
\caption{Final Stage 1 model, validation split. AUC with 95\% patient-bootstrap confidence interval.}
\label{tab:s1}

\begin{tabular}{@{}lcc@{}}
\toprule
Comparison & AUC [95\% CI] & Specificity at 90\% sensitivity \\
\midrule
\rowcolor{boxbg}
\textbf{cancer vs.\ \textcolor{benign}{benign nodule}} & \textbf{0.945}\ci{0.920}{0.967} & \textbf{0.85} \\
cancer vs.\ \textcolor{random}{random lung} & 0.981\ci{0.967}{0.993} & 0.97 \\
all patches & 0.962\ci{0.943}{0.979} & 0.91 \\
\bottomrule
\end{tabular}
\end{table}


Table \ref{tab:s1} summarizes the validation performance of Stage 1 across the principal comparison groups: cancer versus benign nodules, cancer versus random lung, and all patches combined. For each comparison, the table reports the AUC with its corresponding 95\% patient-bootstrap confidence interval, together with specificity at 90\% sensitivity.

The results demonstrate that Stage 1 achieves strong discrimination between cancerous lesions and benign nodules. This represents the most clinically relevant comparison, yielding an AUC of 0.945 (95\% CI: [0.920, 0.967]). At 90\% sensitivity, specificity is 0.85, indicating that 85\% of benign nodules are correctly classified below the operating threshold, while approximately 15\% are incorrectly flagged. As expected, distinguishing cancerous lesions from randomly sampled lung tissue is less challenging, producing an AUC of 0.981 (95\% CI: [0.967, 0.993]) and a specificity of 0.97 at 90\% sensitivity. When all patches are considered together, the AUC is 0.962 (95\% CI: [0.943, 0.979]), with a corresponding specificity of 0.91.

Further stratification of the cancer patches against benign nodules reveals differences in performance across cancer subgroups. Newest cancers achieve an AUC of 0.966 (95\% CI: [0.945, 0.983]), compared with 0.918 (95\% CI: [0.867, 0.958]) for precursor lesions. Similarly, solid cancers achieve an AUC of 0.967 (95\% CI: [0.948, 0.982]), whereas subsolid cancers achieve 0.918 (95\% CI: [0.867, 0.961]). These findings suggest that earlier and less conspicuous lesions are more difficult for the model to distinguish from benign nodules. In particular, precursor lesions correspond to earlier scans preceding the final screening, at which point their scores tend to fall between those of benign nodules and the more readily identifiable newest cancers.

Grad-CAM visualisations provide further insight into how the model's spatial attention develops during training. Across the successive training runs, the centre score, defined as the proportion of activation heat contained within the central 24 mm24\text{ mm} cube surrounding the lesion, increases from 0.04 in the earliest run (200 scans, 40 epochs) to 0.77 in the final model (4,605 scans, 120 epochs). This compares with an expected value of 0.05 under a uniform heat distribution. The increase coincides with improvements in AUC and reflects a progressive shift in attention away from surrounding anatomical structures, such as the chest wall and lung boundary, towards the lesion itself. This pattern is observed across all sixteen examined validation cancers.

As Figure \ref{fig:gradcam} illustrates, in the earlier runs, activation heat is frequently concentrated on surrounding anatomical structures, including the chest wall and lung boundary, corresponding to relatively low center scores. As training progresses and AUC improves, attention increasingly concentrates on the central lesion, suggesting that the model progressively learns to rely on lesion-specific features.

Overall, the results indicate that Stage 1 achieves strong discrimination between cancerous and benign lesions, although performance depends on the temporal position of the scan and the characteristics of the lesion. One consideration is the effect of selecting the single best-performing epoch. This selection increases the reported AUC by approximately 0.01: the retained best epoch (epoch 99) achieves an AUC of 0.962, compared with an average AUC of 0.952 across the final ten epochs. This difference suggests that evaluation based solely on the best epoch may somewhat overstate the model's more consistent performance.

Performance also deteriorates when evaluating scans acquired further before the final screening. For cancer versus benign tracked cubes, the Stage 1 AUC decreases from 0.972 (95\% CI: [0.944, 0.993]) at the anchor screening to 0.934 (95\% CI: [0.894, 0.971]) one screening earlier and 0.861 (95\% CI: [0.773, 0.929]) two screenings earlier.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.9\linewidth]{figs2/pre_headroom.pdf}
\caption{\textbf{Earlier scans are harder.}
(a) Stage 1 on cancer vs. benign cubes of the same validation
lesions, at the newest known screening (the anchor) and one and two screenings before it. (b) The same
as the share of wrongly ordered cancer–benign pairs, 1 - AUC.}
\label{fig:preHeadroom}
\end{figure}
\newpage

Figure\ref{fig:preHeadroom} illustrates the decline in Stage 1 performance as the evaluation moves progressively further back from the anchor screening. Panel (a) shows the reduction in cancer-versus-benign AUC across the three temporal positions, while panel (b) expresses the same deterioration in terms of the proportion of incorrectly ranked cancer---benign pairs (1-AUC1-AUC). Together, the panels demonstrate that the model's ability to distinguish cancerous lesions from benign nodules decreases substantially when evaluating earlier scans.


\paragraph{Motivation for Stage 2} At the anchor screening, Stage 1 incorrectly ranks only 2.8\% of cancer–benign pairs. However, this proportion increases to 6.6\% one screening earlier and 13.9\% two screenings earlier. These findings highlight a limitation of single-scan evaluation: an individual scan provides only a snapshot of a lesion, which may still be small or exhibit relatively subtle characteristics at an earlier stage of development.

In clinical practice, radiologists address this limitation by comparing the current scan with previous examinations to assess changes in a lesion over time. Stage 2 is therefore motivated by the same principle, extending the model's assessment beyond an individual scan to incorporate temporal information. The results also indicate where this additional information is likely to provide the greatest benefit. At the anchor screening, the relatively low ranking error of 2.8\% leaves limited scope for further improvement. One screening earlier, however, the error rate has already increased to 6.6\%, suggesting greater potential for temporal information to improve discrimination. This potential is even more pronounced two screenings earlier, where the error rate reaches 13.9%.

\section{Stage 2: Does Lesion History Help?}
Whereas Stage 1 evaluates an individual lesion patch at a single point in time, Stage 2 investigates whether incorporating a lesion's temporal sequence across previous screening examinations improves malignancy ranking. Previous examinations are retrieved using template matching, allowing the model to track lesions across successive screenings. The temporal information is then processed by a gated recurrent unit (GRU), comprising 61,889 trainable parameters, operating on frozen 128-dimensional Stage 1 embeddings. The model is evaluated both with and without the change in embedding between consecutive screenings. Performance is assessed across fixed windows of consecutive examinations and compared against two baselines: Stage 1 applied to the most recent screening window and a simple score-trend baseline.

Table 6.2 compares the tracker against Stage 1 and the score-trend baseline using identical validation windows. All comparisons employ paired 95\% participant-bootstrap confidence intervals, estimated across 2,000 resamples. The three-screening and one-year-early settings are evaluated on the same 261 validation tracks, comprising 36 cancer sites from 26 participants and 225 benign nodules. The former incorporates each lesion's observations across T0, T1, and T2, whereas the latter uses only T0 and T1.


\begin{table}[htbp]
\centering
\small
\caption{Tracker against the baselines on identical validation windows.
$\Delta$ = tracker $-$ Stage 1, with paired 95\% interval.
``Ahead'' counts the training epochs in which the tracker's validation AUC
exceeded Stage 1's.}
\label{tab:s2}

\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}

\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Setting
& \shortstack{Windows\\(cancers)}
& Stage 1
& Trend
& Tracker
& \shortstack{$\Delta$ AUC\\{[95\% CI]}}
& \shortstack{Spec. at 90\%\\S1 $\to$ tracker}
& Ahead \\
\midrule
1 screening (sanity) & 705 (59) & 0.972 & 0.972 & 0.974 & $+0.002\ [-0.000, +0.005]$ & $0.93 \to 0.93$ & 4/300 \\
2 screenings & 545 (54) & 0.976 & 0.976 & 0.978 & $+0.002\ [-0.006, +0.011]$ & $0.95 \to 0.92$ & 1/300 \\
3 screenings & 261 (36) & 0.971 & 0.970 & 0.976 & $+0.005\ [-0.009, +0.019]$ & $0.94 \to 0.94$ & 154/300 \\
3, no change input & 261 (36) & 0.971 & 0.970 & 0.977 & $+0.006\ [-0.003, +0.020]$ & $0.94 \to 0.95$ & 273/300 \\
\rowcolor[HTML]{EEF5FC}
\textbf{2, one year early} & 261 (36) & 0.924 & 0.924 & \textbf{0.945} & $\mathbf{+0.021\ [-0.007, +0.055]}$ & $\mathbf{0.63 \to 0.76}$ & \textbf{296/300} \\
\bottomrule
\end{tabular}%
}
\end{table}


The table reports the AUC for Stage 1, the score-trend baseline, and the tracker across five evaluation settings: a single-screening sanity check, two screenings, three screenings, three screenings without the embedding-change input, and two screenings evaluated one year early. It also presents the paired AUC difference between the tracker and Stage 1, together with its 95\% confidence interval and the number of training epochs (out of 300) during which the tracker outperformed Stage 1.

In the single-screening setting, the tracker achieves nearly identical performance to Stage 1 (+0.002 AUC, 95\% CI: [-0.000, +0.005]), outperforming it in only 4 of 300 epochs. This confirms that the tracker behaves as expected without historical information. Similarly, when anchored at T1 and T2, the tracker achieves AUCs of 0.988 and 0.972, respectively, compared with 0.989 and 0.970 for Stage 1. Across the two- and three-screening windows ending at the anchor, improvements remain small (at most +0.006), with all confidence intervals including zero.

This limited benefit is consistent with Stage 1's already strong anchor performance (AUC 0.97–0.98), leaving only 0.02–0.03 potential improvement even for a perfect tracker. Furthermore, the score-trend baseline remains within 0.001 AUC of Stage 1 across all settings, suggesting that changes in the scalar scores provide little additional information. Interestingly, removing the embedding-change input in the three-screening setting produces a slightly larger gain (+0.006 versus +0.005) and outperforms Stage 1 in more epochs (273 versus 154 out of 300). Thus, incorporating temporal information provides limited additional benefit at the anchor, and explicitly modelling embedding changes does not appear to improve performance.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figs/delta.pdf}
\caption{\textbf{Where history pays off.} (a)~Tracker minus Stage 1 per setting. (b)~The gain against the room Stage 1 leaves ($1-\mathrm{AUC}$); the grey diagonal is the most a perfect tracker could gain.}\label{fig:delta}
\end{figure}

The figure illustrates both the magnitude of the observed improvements and the limitations imposed by Stage 1's baseline performance. Panel (a) presents the paired AUC difference between the tracker and Stage 1 for each evaluation setting, including the corresponding 95\% confidence intervals. Panel (b) relates these observed gains to the remaining ranking error $1 - AUC$ of Stage 1, illustrating the maximum improvement theoretically available. The gray diagonal represents this upper bound, corresponding to a hypothetical tracker that eliminates all remaining ranking errors. Together, the panels demonstrate that the potential benefit of temporal information depends strongly on the performance of the single-scan model, with substantially less room for improvement when Stage 1 already achieves high discrimination.



\section{Dataset and Label Uncertainty}
Due to the sheer number of participants and metadata mentioned in ~\ref{sec:NLST} the dataset provides a lot of scans to analyze and relevant information about the participants, which is why it has become a good source of training data for machine learning for many initiatives since the trial took place.~\cite{natureNLSTsegPixellevel}
The work done by others following the trial has also proven helpful for our project, most notably in the form of better annotations released with the Sybil model.~\cite{sybil}
These two main factors are why we chose the NLST as our data source.

However, since we only have a time for diagnosis and not an accurate timestamp for when the cancer developed, we cannot say with 100\% accuracy when the voxel our model is currently analyzing developed cancer. This means that when running our model in testing we cannot know if there is cancer yet or if the cancer developed after the $t_2$ scan. Therefore we have to go with the information we have which is that the patient developed cancer, and then assume that the cancer was also there at the time of the scan, in order to provide proper labels for evaluating whether our model predicts correctly or not.
In order to not have this problem there would have had to have been much more frequent scans and expert assessment of when a given lesion definitively turns into cancer.


\section{Technology and Tools}
Running the 3D convolutional network across thousands of CT scans and training the recurrent tracker required dedicated server compute and hardware resources to handle volumetric patch extraction, model training, and bootstrap evaluation efficiently.

\section*{Server}
To provide a shared platform for visualizing and evaluating the project, we established a dedicated server hosting a website. The website allows us to inspect information from different model iterations and compare alternative input configurations to assess their impact on model performance and accuracy.
%\begin{figure} [H]
   % \centering
    %\includegraphics[width=1\linewidth]{figures/Input_differ.png}
    %\caption{How different inputs affect the accuracy with baseline of stage 1 on $t_2$}
    %\label{input}
%\end{figure}

\section*{Hardware}
Given the computational demands of processing the dataset and training the models, we borrowed a high-performance workstation from Aalborg University. The workstation is equipped with an NVIDIA RTX 4080 SUPER graphics card, an Intel Core i7-265KF processor, and 64 GB of RAM. The dedicated GPU substantially reduces model training time, particularly for computationally intensive 3D convolutional operations. Furthermore, the workstation is configured for remote access, allowing team members to utilize its computational resources without being physically present at the machine.
