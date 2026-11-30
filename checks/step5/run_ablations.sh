#!/bin/sh
# TESTING.md 4.2 (five settings) and 7.2 (label noise), in parallel, 3 CPU threads each.
cd "d:/Github Projects/CNN/p5"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=.venv/Scripts/python
L=checks/step5/logs
$PY step5_ablation.py --scans 2 --early                  > $L/abl_k2_early.log 2>&1 &
$PY step5_ablation.py --scans 2                          > $L/abl_k2.log 2>&1 &
$PY step5_ablation.py --scans 3                          > $L/abl_k3.log 2>&1 &
$PY step5_ablation.py --scans 2 --early --plain          > $L/abl_k2_early_plain.log 2>&1 &
$PY step5_ablation.py --scans 2 --early --epochs 300     > $L/abl_k2_early_e300.log 2>&1 &
$PY step5_ablation.py --scans 2 --early --noise 0.05 --models gru,gru_repeat > $L/abl_noise5.log 2>&1 &
$PY step5_ablation.py --scans 2 --early --noise 0.10 --models gru,gru_repeat > $L/abl_noise10.log 2>&1 &
wait
echo ALL DONE
