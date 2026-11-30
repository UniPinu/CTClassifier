#!/usr/bin/env bash
# TESTING.md section 11: the final test-set protocol. Run ONCE, from the commit tagged pre-test,
# in the order of 11.3. Nothing in here chooses a model, an epoch or a threshold on test.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/Scripts/python}
LOG=checks/step5/logs/test_run.log
mkdir -p checks/step5/logs
test "$(git describe --tags --exact-match HEAD 2>/dev/null)" = "pre-test" || { echo "HEAD is not tagged pre-test"; exit 1; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "tracked files changed since pre-test"; exit 1; }
{
  echo "== $(date) at $(git rev-parse --short HEAD) (pre-test)"
  # 1. Stage 1 on test
  $PY step3_evaluate.py --test
  # 2. size baselines: computed by step5_test.py from checks/sizes.csv (measured label-blind for all splits)
  # 3a. the step 4c tracker as in the report (epoch picked on VALIDATION), the report's settings
  $PY step4_tracker.py --scans 2 --test
  $PY step4_tracker.py --scans 3 --test
  $PY step4_tracker.py --scans 2 --early --test
  $PY step4_tracker.py --scans 1 --test
  $PY step4_tracker.py --scans 3 --plain --test
  # 3b. the ladder: primary, then the declared secondary settings (fixed 50 epochs, 5 seeds)
  $PY step5_ablation.py --scans 2 --early --test
  $PY step5_ablation.py --scans 2 --test
  $PY step5_ablation.py --scans 3 --test
  $PY step5_ablation.py --scans 2 --early --plain --test
  # 4. the pre-declared numbers, then results/
  $PY step5_test.py --split test
  $PY step5_checks.py
  $PY report_outputs.py
  echo "== done $(date)"
} 2>&1 | tee "$LOG"
