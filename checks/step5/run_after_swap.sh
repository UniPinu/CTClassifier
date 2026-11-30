#!/bin/sh
# After step5_encoder_swap.py has finished (models/swap/, tracks/embeddings_A.npz and _B.npz exist):
# TESTING.md 4.6 ladder on swapped encoders, then rebuild every result.
cd "d:/Github Projects/CNN/p5"
PY=.venv/Scripts/python
$PY step5_ablation.py --scans 2 --early --emb embeddings_A.npz --train-half B --tag swapA &
$PY step5_ablation.py --scans 2 --early --emb embeddings_B.npz --train-half A --tag swapB &
wait
$PY step5_checks.py && $PY report_outputs.py && $PY -m pytest -q
