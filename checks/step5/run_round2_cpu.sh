#!/bin/sh
# Round 2 (CPU): primary ladder again with saved models (to score aligned/realistic windows),
# and the GRU hidden-size sensitivity sweep of TESTING.md 10.
cd "d:/Github Projects/CNN/p5"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=.venv/Scripts/python
L=checks/step5/logs
$PY step5_ablation.py --scans 2 --early --save-models > $L/abl_k2_early_saved.log 2>&1 &
for h in 16 32 128; do
  $PY step5_ablation.py --scans 2 --early --hidden $h --models gru,gru_repeat > $L/abl_hidden$h.log 2>&1 &
done
wait
echo done
