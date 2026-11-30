"""Runs in SYBIL'S OWN Python environment (3.8-3.10). Started by run_sybil.py.

Scores every scan folder that has a READY file and writes its 6 yearly risks to the output CSV,
then deletes the folder. Stops when the STOP file exists and no folder is left.
"""
import csv
import shutil
import sys
import time
from pathlib import Path

from sybil import Serie, Sybil

box, out = Path(sys.argv[1]), Path(sys.argv[2])
model = Sybil("sybil_ensemble")          # the published 5-model ensemble, calibrated
print("Sybil loaded", flush=True)

while True:
    ready = sorted(box.glob("*/READY"))
    if not ready:
        if (box / "STOP").exists():
            break
        time.sleep(1)
        continue
    folder = ready[0].parent
    try:
        serie = Serie([str(f) for f in folder.rglob("*.dcm")])
        risks = [float(x) for x in model.predict([serie]).scores[0]]
        row = [folder.name, *risks, ""]
    except Exception as e:                # a scan Sybil cannot read is a result too
        row = [folder.name, *[""] * 6, repr(e)[:200]]
    with open(out, "a", newline="") as f:
        csv.writer(f).writerow(row)
    shutil.rmtree(folder)
    print(folder.name, row[1], row[-1], flush=True)
