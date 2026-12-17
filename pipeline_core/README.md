# Lung nodule pipeline: CNN + GRU

Does seeing a lesion's history (earlier annual CT screenings) predict cancer better than its newest scan alone?

```
 NLST (IDC) + annotations.json
        │
        ▼
 build_cohort.py ──► cohort/      cancers + 3 controls per case, 70/15/15 split by patient
        │
        ▼
 extract_patches.py ──► patches/  one 72 mm cube per lesion, one scan at a time
        │
        ▼
 train_cnn.py ──► models/cnn_final.pt     3D CNN: cube ──► 128-number embedding ──► cancer score
        │
        ▼
 backtrack.py ──► tracks/         the same lesion found again in each earlier screening
        │
        ▼
 embed.py ──► tracks/embeddings.npz       frozen CNN: every track cube ──► 128 numbers
        │
        ▼
 gru.py ──► models/gru_results.csv        GRU reads [e_t, e_t − e_(t−1)] oldest → newest ──► score,
                                          compared with the CNN on the newest scan alone
        │
        ▼
 ablation.py ──► models/ablation_*.csv    the same GRU with and without the history, and simpler models
```

## Files

| Step in the report | File | Role |
|---|---|---|
| all | `config.py` | Every path and setting |
| 1 | `build_cohort.py` | Who is in the study, and which CT series to use per screening |
| 2 | `extract_patches.py` | Download, resample to 1 mm, lung mask, cut cubes: cancer (radiologist box), benign nodule, random lung |
| 3 (Stage 1) | `cnn.py` | The dataset with augmentation, and the CNN: 4 × (conv 3³ → BatchNorm → ReLU → max-pool), 16→32→64→128 channels, global average pool, dropout 0.3, linear. 291,345 weights |
| 3 (Stage 1) | `train_cnn.py` | Training: Adam lr 1e-3, batch 32, class-weighted loss, 120 epochs, keeps the best validation epoch |
| 3 (Stage 1) | `evaluate_cnn.py` | CNN evaluation with bootstrap CIs; its metric functions are shared with `embed.py`, `gru.py` and `ablation.py` |
| 4a | `backtrack.py` | Template matching (48 mm template, ±20 mm search, snap to a known lesion within 15 mm) |
| 4b | `embed.py` | Embeddings from the frozen CNN: the centre crop plus 8 augmented crops per cube |
| 4c (Stage 2) | `gru.py` | The tracker: dropout 0.2 → GRU(256 → 64) → linear. 61,889 weights. Run on its own, it gives the first version: one run, best validation epoch |
| 4c (Stage 2) | `ablation.py` | The final comparison: six models on the same windows, 50 fixed epochs, five seeds averaged. Shows what the history alone adds |
| – | `viewer/` | A web page that shows `backtrack.py` working on one patient, step by step |
| – | `models/cnn_final.pt` | The trained CNN used for all results in the report, with its training log |

## Results in the report

| Result | Command |
|---|---|
| Stage 1 against benign nodules and random lung (Table 7.1) | `python evaluate_cnn.py` |
| First version of Stage 2 (Table 7.3) | `python gru.py --scans 2 --early`, and the other settings listed in the file |
| Final comparison (Table 7.4, validation and test) | `python ablation.py --scans 2 --early` |

Repeated runs of Stage 2 can differ slightly in the third decimal. The cross-validation, Grad-CAM, the checks on size, occlusion and scanners, and the comparison with Sybil were run with separate scripts that are not included.

## Run

```bash
pip install -r requirements.txt
python build_cohort.py
python extract_patches.py           # one or two nights (downloads); resumable
python train_cnn.py --overfit       # sanity check: must print OK
python train_cnn.py                 # writes models/best.pt
python evaluate_cnn.py              # validation split; uses models/cnn_final.pt
python backtrack.py                 # 4-5 hours; resumable
python embed.py
python gru.py --scans 2 --early     # one screening before the newest; also --scans 2, --scans 3
python ablation.py --scans 2 --early    # the final comparison; also --scans 2, --scans 3
```

To watch `backtrack.py` step by step on a random patient, run `python viewer/server.py` and open http://127.0.0.1:8010. It runs the real code with live downloads and writes nothing to `tracks/`.

The folder already has the trained CNN, so `train_cnn.py` can be skipped. To use a CNN you trained yourself, copy `models/best.pt` to `models/cnn_final.pt` and `models/log.csv` to `models/cnn_final_log.csv`.

Add `--test` to `evaluate_cnn.py`, `gru.py` and `ablation.py` **once**, at the very end. Every output is written inside this folder.
