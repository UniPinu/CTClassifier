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
```

## Files

| File | Role |
|---|---|
| `config.py` | Every path and setting |
| `build_cohort.py` | Who is in the study, and which CT series to use per screening |
| `extract_patches.py` | Download, resample to 1 mm, lung mask, cut cubes: cancer (radiologist box), benign nodule, random lung |
| `cnn.py` | The dataset with augmentation, and the CNN: 4 × (conv 3³ → BatchNorm → ReLU → max-pool), 16→32→64→128 channels, global average pool, dropout 0.3, linear. 291,345 weights |
| `train_cnn.py` | Training: Adam lr 1e-3, batch 32, class-weighted loss, 120 epochs, keeps the best validation epoch |
| `evaluate_cnn.py` | CNN evaluation with bootstrap CIs; its metric functions are shared with `embed.py` and `gru.py` |
| `backtrack.py` | Template matching (48 mm template, ±20 mm search, snap to a known lesion within 15 mm) |
| `embed.py` | Embeddings from the frozen CNN: the centre crop plus 8 augmented crops per cube |
| `gru.py` | The tracker: dropout 0.2 → GRU(256 → 64) → linear. 61,889 weights |

## Run

```bash
pip install -r requirements.txt
python build_cohort.py
python extract_patches.py           # one or two nights (downloads); resumable
python train_cnn.py --overfit       # sanity check: must print OK
python train_cnn.py                 # writes models/best.pt
copy models\best.pt models\cnn_final.pt        # freeze it (every training run overwrites best.pt)
copy models\log.csv models\cnn_final_log.csv
python evaluate_cnn.py              # validation split
python backtrack.py                 # 4-5 hours; resumable
python embed.py
python gru.py --scans 2 --early     # one screening before the newest; also --scans 2, --scans 3
```

Add `--test` to `evaluate_cnn.py`, `train_cnn.py` and `gru.py` **once**, at the very end. Every output is written inside this folder. To skip the slow steps, copy `cohort/`, `patches/` and a trained `models/cnn_final.pt` here from the main project. The main project names that file `stage1_final.pt`.
