"""Checks for the app (FRONTEND.md 5.6 and 9). Run from the project root:

    python -m app.server.test_app

1. run_patient in cached mode on a 3-screening validation track: event order, every planned node
   reaches done, the Stage 1 score equals embeddings.npz, the tracker score equals step4_tracker.py's
   prediction CSV, and the hand-unrolled GRU equals nn.GRU.
2. The test-once lock: a second test run is refused without the typed confirmation. The job runner
   is replaced by a stub, so the real test split is never evaluated.
"""
import numpy as np
import pandas as pd

from . import paths


def check_engine():
    from .engine import run_patient
    from .flow_ids import track_node_ids
    t = pd.read_csv(paths.TRACK_DIR / "tracks.csv")
    n = t.groupby("track_id").size()
    cand = t[(t["split"] == "val") & t["track_id"].isin(n[n == 3].index)]
    pid = int(cand["pid"].iloc[0])
    events = list(run_patient(pid, pace=0))
    types = [e["type"] for e in events]
    assert types[0] == "started" and types[1] == "patient" and types[2] == "plan" and types[-1] == "finished", types[:4]
    assert "error" not in types, [e for e in events if e["type"] == "error"]
    plan = events[2]
    done = {e["id"] for e in events if e["type"] == "node" and e["status"] == "done"}
    for tr in plan["tracks"]:
        missing = [i for i in track_node_ids(tr) if i not in done]
        assert not missing, f"nodes never done: {missing}"
    # reveal order of the selected track: anchor scan first, walk back, encoders, GRU, scores
    order = [e["id"] for e in events if e["type"] == "node" and e["status"] == "done" and e["id"].startswith("t0/")]
    first = [o.split("/")[1].split(":")[0] for o in order]
    assert first[0] == "scan" and order[0].endswith(f"T{plan['anchor_year']}"), order[:3]
    assert first.index("enc") > max(i for i, k in enumerate(first) if k == "cube")
    assert first.index("gru") > max(i for i, k in enumerate(first) if k == "emb")
    assert first[-3:] == ["stage1", "tracker", "outcome"], first[-3:]
    by = {e["id"]: e for e in events if e["type"] == "node" and e["status"] == "done"}
    for i, tr in enumerate(plan["tracks"]):
        newest = max(tr["screenings"])
        emb = by[f"t{i}/emb:T{newest}"]["values"]
        assert abs(emb["score"] - emb["npz_score"]) < 1e-3, (emb["score"], emb["npz_score"])
        trk = by[f"t{i}/tracker"]["values"]
        assert trk["check_nn_gru"], "hand-unrolled GRU differs from nn.GRU"
        if "pred_csv_score" in trk:
            assert abs(trk["score"] - trk["pred_csv_score"]) < 1e-3, (trk["score"], trk["pred_csv_score"])
            assert abs(by[f"t{i}/stage1"]["values"]["score"] - trk["pred_csv_stage1"]) < 1e-3
    print(f"engine: pid {pid}, {len(plan['tracks'])} track(s), {len(done)} nodes done, scores match the pipeline files  OK")


def check_lock():
    from . import jobs, main
    submitted = []

    class Fake:
        id, status = "fake-job", "running"

    import tempfile
    from pathlib import Path
    real_read, real_submit, real_app_data = main.read_locks, main.RUNNER.submit, main.paths.APP_DATA
    main.paths.APP_DATA = Path(tempfile.mkdtemp())        # the re-run log goes to a temp folder
    main.read_locks = lambda: {"k3": {"date": "2026-01-01 12:00", "sha256": "x", "job": "j"}}
    main.RUNNER.submit = lambda *a, **k: (submitted.append(a) or Fake(), None)
    try:
        from fastapi import HTTPException

        from .schemas import JobCreate, TestRequest

        def status(fn, *args):
            try:
                fn(*args)
                return 200
            except HTTPException as e:
                return e.status_code
        assert status(main.test_run, "k3", TestRequest()) == 403
        assert status(main.test_run, "k3", TestRequest(confirm="yes")) == 403
        assert not submitted
        assert status(main.test_run, "k3", TestRequest(confirm=jobs.CONFIRM)) == 200
        assert submitted and submitted[0][0] == "test2", submitted
        assert status(main.create_job, JobCreate(type="test1")) == 400     # tests only start through the lock
    finally:
        main.read_locks, main.RUNNER.submit, main.paths.APP_DATA = real_read, real_submit, real_app_data
    print("test lock: refused without the typed confirmation, accepted with it  OK")


if __name__ == "__main__":
    np.seterr(all="ignore")
    check_engine()
    check_lock()
