# P5 Pipeline Studio

The web app from `FRONTEND.md`: patients, Stage 1, Stage 2, and a live run of the whole pipeline on one patient.

## Run it

```bash
# once
pip install -r requirements.txt
cd app/web && npm install && npm run build && cd ../..

# then (project root, venv active)
uvicorn app.server.main:app --host 127.0.0.1 --port 8000      # open http://127.0.0.1:8000
```

Development: run uvicorn with `--reload` and, in a second terminal, `cd app/web && npm run dev` (Vite on :5173 proxies `/api` to :8000).

The first request builds `app_data/registry.parquet` from the local IDC index (~15 s). The Patients page has a rebuild button, and data jobs rebuild it automatically.

## Layout

- `server/`
  - `main.py`: routes
  - `registry.py`: the 26,254-row registry plus cached clinical tables
  - `patient.py`: patient detail
  - `jobs.py`: two lanes, subprocesses, SSE, test-once locks
  - `tasks.py`: the app's own job types
  - `evaluate.py`: Stage 1 metrics and Grad-CAM
  - `engine.py`: the single-patient pipeline run
  - `images.py`: PNG rendering
  - `schemas.py`: request and response models
- `web/src/`
  - `pages/`
  - `components/`: `flow/` is the live diagram, plus `stage1/`, `stage2/`, `patients/`, `run/`, and shared pieces
  - `lib/`: API client, types, SSE, colours
- Every job writes `runs/<id>/` (`log.txt`, `meta.json`, artifacts). App state lives in `app_data/`. Both folders are git-ignored.

## Checks

```bash
python -m app.server.test_app   # engine run matches embeddings.npz + step4_tracker predictions; the test lock holds
```

## Notes

- **The only pipeline edit** is the `P5_*` override block at the end of `config.py`.
- **`P5_ROOT`** points the server's own reads at another project folder. Jobs still run the scripts in this repository.
- **Live mode**:
  - refuses to start while a download job runs in the data lane;
  - uses `tmp_dicom/step4/`, one scan at a time.
- **Test runs** start only from Run & Test → Final test evaluation. After the first run, a re-run needs the typed confirmation and is logged to `app_data/test_reruns.jsonl`.
