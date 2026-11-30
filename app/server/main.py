"""P5 Pipeline Studio: FastAPI app.

Run (project root, venv active):
  uvicorn app.server.main:app --host 127.0.0.1 --port 8000            (serves app/web/dist too)
  uvicorn app.server.main:app --host 127.0.0.1 --port 8000 --reload   (dev; Vite on :5173 proxies /api)
"""
import asyncio
import json
import re
import shutil
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from . import evaluate, images, paths, patient, registry
from .engine import disk_used_gb, embeddings, run_patient
from .jobs import CONFIRM, RUNNER, read_locks, tracker_setting
from .registry import clean, read_csv
from .schemas import EyeCheckMarks, JobCreate, JobCreated, JobMeta, Status, TestRequest

app = FastAPI(title="P5 Pipeline Studio")
app.add_middleware(GZipMiddleware, minimum_size=2000)

_cache: dict = {}


def cached(key, stamp, compute):
    if key not in _cache or _cache[key][0] != stamp:
        _cache[key] = (stamp, compute())
    return _cache[key][1]


def mtime(p):
    return p.stat().st_mtime if p.exists() else None


def fmt_time(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else None


def read_json(p):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def ok(data):
    return JSONResponse(clean(data))


# ---------- status / overview -------------------------------------------------------------------

STEPS = [("1", "Step 1 · cohort", paths.COHORT_DIR / "patients.csv", "/stage1?tab=data"),
         ("2", "Step 2 · patches", paths.PATCH_DIR / "index.csv", "/stage1?tab=data"),
         ("3", "Stage 1 model", paths.STAGE1_MODEL, "/stage1?tab=train"),
         ("4a", "4a · tracks", paths.TRACK_DIR / "tracks.csv", "/stage2?tab=tracks"),
         ("4b", "4b · embeddings", paths.TRACK_DIR / "embeddings.npz", "/stage2?tab=embeddings"),
         ("4c", "4c · tracker", paths.MODEL_DIR / "stage2_results.csv", "/stage2?tab=tracker")]


def eyecheck_rates():
    out = {}
    for k in ("cancer", "benign", "random"):
        d = read_json(paths.EYECHECK / f"{k}.json")
        if d:
            out[k] = {"hit_rate": d.get("hit_rate"), "n": d.get("n"), "updated": d.get("updated")}
    return out


def headline():
    h = {}
    m = evaluate.load_metrics("stage1_final")
    if m:
        h["stage1"] = {**m["groups"]["vs_benign"], "split": "val", "source": "app evaluation"}
    else:
        e = read_json(paths.CHECK_DIR / "stage1_eval.json")
        if e and "cancer vs benign" in e.get("groups", {}):
            g = e["groups"]["cancer vs benign"]
            h["stage1"] = {"auc": g["auc"], "lo": g["lo"], "hi": g["hi"], "n_cancer": g["n_cancer"], "split": "val",
                           "source": "step3_evaluate.py"}
    res = read_csv(paths.MODEL_DIR / "stage2_results.csv")
    if res is not None and len(res):
        v = res[res["split"] == "val"]
        if len(v):
            best = v.loc[v["auc_diff"].idxmax()]
            h["stage2"] = {"setting": best["setting"], "diff": best["auc_diff"], "lo": best["auc_diff_lo"],
                           "hi": best["auc_diff_hi"], "split": "val"}
    return h


@app.get("/api/status", response_model=Status)
def status():
    steps = [{"key": k, "label": label, "file": str(f.relative_to(paths.ROOT)), "exists": f.exists(),
              "updated": fmt_time(mtime(f)), "page": page} for k, label, f, page in STEPS]
    reg = registry.load()
    usage = shutil.disk_usage(paths.ROOT)
    used = cached("disk", int(time.time() // 30), disk_used_gb)
    return clean({
        "steps": steps,
        "disk": {"used_gb": used, "max_gb": float(paths.MAX_GB), "free_gb": usage.free / 1e9},
        "lanes": RUNNER.lanes(),
        "headline": headline(),
        "counts": {"total": len(reg), "stage1_valid": int(reg["stage1_valid"].sum()),
                   "stage2_valid": int(reg["stage2_valid"].sum()),
                   "cohort": int((reg["cohort_role"] != "—").sum())},
        "recent": RUNNER.list(5),
        "eyecheck": eyecheck_rates(),
    })


# ---------- patients ----------------------------------------------------------------------------------

@app.get("/api/patients")
def patients():
    reg = registry.load()

    def build():
        df = reg[registry.COMPACT]
        cols = list(df.columns)
        rows = [[clean(v) for v in r] for r in df.itertuples(index=False, name=None)]
        return json.dumps({"columns": cols, "rows": rows}, separators=(",", ":"))
    body = cached("patients", mtime(paths.REGISTRY), build)
    return Response(body, media_type="application/json")


@app.post("/api/patients/rebuild", response_model=JobCreated)
def rebuild():
    job, err = RUNNER.submit("registry", {}, {}, queue=True)
    if err:
        raise HTTPException(409, err)
    return {"job_id": job.id, "status": job.status}


@app.get("/api/patients/{pid}")
def patient_detail(pid: int):
    d = patient.detail(pid)
    if d is None:
        raise HTTPException(404, f"pid {pid} is not an NLST CT patient")
    return ok(d)


# ---------- jobs ------------------------------------------------------------------------------------

@app.post("/api/jobs", response_model=JobCreated)
def create_job(req: JobCreate):
    if req.type == "test1" or req.type == "test2":
        raise HTTPException(400, "test jobs start from /api/test/{setting} (test-once lock)")
    job, err = RUNNER.submit(req.type, req.args, req.env, req.queue)
    if err == "busy":
        lane = RUNNER.lanes()
        raise HTTPException(409, {"message": "lane busy", "lanes": lane})
    if err:
        raise HTTPException(400, err)
    return {"job_id": job.id, "status": job.status}


@app.get("/api/jobs")
def list_jobs(type: str | None = None, limit: int = 100):
    jobs = RUNNER.list(2000 if type else limit)
    if type:
        types = set(type.split(","))
        jobs = [j for j in jobs if j["type"] in types][:limit]
    return ok({"jobs": jobs, "lanes": RUNNER.lanes()})


@app.get("/api/jobs/{job_id}", response_model=JobMeta)
def get_job(job_id: str):
    m = RUNNER.get_meta(job_id)
    if m is None:
        raise HTTPException(404, "no such job")
    return clean(m)


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, tail: int = 400):
    f = paths.RUNS / job_id / "log.txt"
    if not re.fullmatch(r"[\w-]+", job_id) or not f.exists():
        raise HTTPException(404, "no log")
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"lines": lines[-tail:]}


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    job = RUNNER.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "not a job of this server session")
    job.stop()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    job = RUNNER.jobs.get(job_id)
    if job is None:
        m = RUNNER.get_meta(job_id)
        if m is None:
            raise HTTPException(404, "no such job")

        async def finished():       # a past job: replay its log and its final status
            f = paths.RUNS / job_id / "log.txt"
            for line in (f.read_text(encoding="utf-8", errors="replace").splitlines()[-500:] if f.exists() else []):
                yield {"event": "log", "data": line}
            yield {"event": "progress", "data": json.dumps(clean(m.get("progress", {})))}
            yield {"event": "status", "data": json.dumps({"status": m["status"]})}
        return EventSourceResponse(finished())

    async def stream():
        entry, backlog = job.subscribe()
        try:
            for line in backlog:
                yield {"event": "log", "data": line}
            yield {"event": "progress", "data": json.dumps(clean(job.progress))}
            yield {"event": "status", "data": json.dumps({"status": job.status})}
            if job.status in ("done", "failed", "stopped"):
                return
            q = entry[1]
            while True:
                if await request.is_disconnected():
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    continue
                data = ev["data"] if isinstance(ev["data"], str) else json.dumps(clean(ev["data"]))
                yield {"event": ev["event"], "data": data}
                if ev["event"] == "status" and ev["data"].get("status") in ("done", "failed", "stopped"):
                    return
        finally:
            job.unsubscribe(entry)
    return EventSourceResponse(stream(), ping=15)


# ---------- Stage 1 ---------------------------------------------------------------------------------

@app.get("/api/stage1/runs")
def stage1_runs():
    runs = evaluate.list_runs()
    live = RUNNER.running.get("compute")
    if live and live.type == "train1":
        runs.append({"id": live.id, "source": "app", "status": "running", "date": live.meta()["start"],
                     "env": live.env, "epochs": live.metrics.get("epoch"), "best_val_auc": live.metrics.get("best_val_auc"),
                     "last10": live.metrics.get("last10"), "n_train": live.metrics.get("n_train"),
                     "n_train_cancer": live.metrics.get("n_train_cancer")})
    return ok({"runs": runs})


@app.get("/api/stage1/runs/{run_id}")
def stage1_run(run_id: str):
    run = next((r for r in evaluate.list_runs() if r["id"] == run_id), None)
    job = RUNNER.jobs.get(run_id)
    curve = job.curve if job and job.status == "running" else evaluate.run_curve(run_id)
    if run is None and job is None:
        raise HTTPException(404, "no such run")
    return ok({"run": run, "curve": curve, "metrics": evaluate.load_metrics(run_id),
               "gradcam": evaluate.load_gradcam(run_id)})


@app.post("/api/stage1/freeze/{run_id}")
def freeze(run_id: str):
    run = evaluate.find_run(run_id)
    if run is None or run_id == "stage1_final":
        raise HTTPException(400, "pick a finished run")
    src = paths.ROOT / run["weights"]
    if not src.exists():
        raise HTTPException(400, "this run has no best.pt")
    if paths.STAGE1_MODEL.exists():
        backup = paths.MODEL_DIR / f"stage1_final_before_{datetime.now():%Y%m%d_%H%M%S}.pt"
        shutil.copy2(paths.STAGE1_MODEL, backup)
    shutil.copy2(src, paths.STAGE1_MODEL)
    log = src.parent / "log.csv"
    if log.exists():
        shutil.copy2(log, paths.MODEL_DIR / "stage1_final_log.csv")
    shutil.rmtree(paths.STAGE1_EVAL / "stage1_final", ignore_errors=True)   # cached metrics are now stale
    (paths.APP_DATA / "freeze_log.jsonl").open("a").write(
        json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "run": run_id}) + "\n")
    return {"ok": True, "frozen": run_id}


def todo_total():
    scans = read_csv(paths.COHORT_DIR / "scans.csv")
    nod = read_csv(paths.COHORT_DIR / "control_nodules.csv")
    if scans is None or nod is None:
        return None
    return int((scans["annotated"] | scans["SeriesInstanceUID"].isin(nod["SeriesInstanceUID"])).sum())


def density(index):
    out = {}
    for kind in ("cancer", "benign", "random"):
        rows = index[index["kind"] == kind]
        rows = rows[rows["file"].map(lambda f: (paths.PATCH_DIR / f).exists())]
        if rows.empty:
            continue
        sample = rows.sample(min(200, len(rows)), random_state=0)
        c = [float(np.load(paths.PATCH_DIR / f)[34:38, 34:38, 34:38].mean()) for f in sample["file"]]
        out[kind] = {"median_hu": float(np.median(c)), "solid_share": float(np.mean(np.array(c) > -400)),
                     "n": len(c), "values": np.round(c, 0).tolist()}
    return out


@app.get("/api/stage1/data")
def stage1_data():
    pts = read_csv(paths.COHORT_DIR / "patients.csv")
    step1 = None
    if pts is not None:
        t = pts.groupby(["split", "label"]).size().unstack(fill_value=0)
        step1 = {"updated": fmt_time(mtime(paths.COHORT_DIR / "patients.csv")),
                 "splits": {s: {"cases": int(r.get(1, 0)), "controls": int(r.get(0, 0))} for s, r in t.iterrows()},
                 "patients": len(pts)}
        scans = read_csv(paths.COHORT_DIR / "scans.csv")
        if scans is not None:
            step1["scans"], step1["annotated"] = len(scans), int(scans["annotated"].sum())
    index = read_csv(paths.PATCH_DIR / "index.csv")
    step2 = None
    if index is not None:
        done_f = paths.PATCH_DIR / "done.txt"
        done = len(set(done_f.read_text().split())) if done_f.exists() else 0
        counts = index.groupby(["split", "kind"]).size().unstack(fill_value=0)
        fails = read_csv(paths.PATCH_DIR / "failures.csv")
        reasons = fails["problem"].str.replace(r"\d+", "N", regex=True).value_counts().head(12).to_dict() \
            if fails is not None else {}
        job = RUNNER.running.get("data")
        step2 = {"done": done, "total": todo_total(), "patches": len(index), "patients": int(index["pid"].nunique()),
                 "by_split": {s: {k: int(v) for k, v in r.items()} for s, r in counts.iterrows()},
                 "by_kind": index["kind"].value_counts().to_dict(),
                 "failures": reasons, "n_failures": 0 if fails is None else len(fails),
                 "updated": fmt_time(mtime(paths.PATCH_DIR / "index.csv")),
                 "running": job.id if job and job.type == "extract" else None,
                 "density": cached("density", mtime(paths.PATCH_DIR / "index.csv"), lambda: density(index)),
                 "files_present": any(paths.PATCH_DIR.glob("1*.npy"))}
    return ok({"step1": step1, "step2": step2, "disk_gb": disk_used_gb(), "max_gb": paths.MAX_GB,
               "eyecheck": eyecheck_rates()})


@app.get("/api/stage1/eyecheck/{kind}")
def eyecheck_sample(kind: str, sample: int = 36, seed: int | None = None):
    if kind not in ("cancer", "benign", "random"):
        raise HTTPException(400, "kind")
    index = read_csv(paths.PATCH_DIR / "index.csv")
    rows = index[index["kind"] == kind]
    rows = rows[rows["file"].map(lambda f: (paths.PATCH_DIR / f).exists())]
    pick = rows.sample(min(sample, len(rows)), random_state=seed if seed is not None else int(time.time()) % 100000)
    saved = read_json(paths.EYECHECK / f"{kind}.json") or {"marks": {}}
    return ok({"kind": kind, "tiles": pick[["file", "pid", "study_yr", "size_mm", "split"]].to_dict("records"),
               "saved": saved})


@app.post("/api/stage1/eyecheck/{kind}")
def eyecheck_save(kind: str, body: EyeCheckMarks):
    if kind not in ("cancer", "benign", "random"):
        raise HTTPException(400, "kind")
    f = paths.EYECHECK / f"{kind}.json"
    saved = read_json(f) or {"kind": kind, "marks": {}}
    for k, v in body.marks.items():
        if not re.fullmatch(r"[\w.]+\.npy", k):
            continue
        if v is None:
            saved["marks"].pop(k, None)
        else:
            saved["marks"][k] = bool(v)
    marks = list(saved["marks"].values())
    saved.update(n=len(marks), hits=sum(marks), hit_rate=(sum(marks) / len(marks)) if marks else None,
                 updated=datetime.now().strftime("%Y-%m-%d %H:%M"))
    f.write_text(json.dumps(saved, indent=1))
    return saved


@app.get("/api/stage1/gradcam_patches")
def gradcam_patches():
    return {"files": evaluate.gradcam_files()}


# ---------- Stage 2 ---------------------------------------------------------------------------------

def tracks_summary():
    from step4_check import read_tracks, summary
    df = read_tracks()
    s = summary(df)
    earlier = df[(df["years_before"] > 0) & (df["label"] == 1)]
    near = earlier["nearest_mm"].dropna()
    bins = np.arange(0, 52.5, 2.5)
    s["nearest_hist"] = {"bins": bins.tolist(), "counts": np.histogram(near.clip(upper=50), bins=bins)[0].tolist(),
                         "median": float(near.median()) if len(near) else None,
                         "within_10": float((near <= 10).mean()) if len(near) else None,
                         "within_15": float((near <= 15).mean()) if len(near) else None, "n": int(len(near))}
    return s


@app.get("/api/stage2/tracks/summary")
def stage2_tracks_summary():
    f = paths.TRACK_DIR / "tracks.csv"
    done_f = paths.TRACK_DIR / "done.txt"
    done = len(set(done_f.read_text().split())) if done_f.exists() else 0

    def total():
        try:
            from step4_sequences import make_jobs
            return len(make_jobs())
        except Exception:
            return None
    job = RUNNER.running.get("data")
    return ok({
        "exists": f.exists(),
        "summary": cached("tsum", mtime(f), tracks_summary) if f.exists() else None,
        "check": read_json(paths.CHECK_DIR / "stage2_check.json"),
        "done": done, "total": cached("t_total", mtime(paths.PATCH_DIR / "index.csv"), total),
        "disk_gb": disk_used_gb(), "max_gb": paths.MAX_GB,
        "running": job.id if job and job.type == "tracks" else None,
        "grids": {k: (paths.CHECK_DIR / f"tracks_{k}.png").exists() for k in ("cancer", "benign")},
        "check_updated": mtime(paths.CHECK_DIR / "stage2_check.json"),
    })


@app.get("/api/stage2/tracks")
def stage2_tracks(label: int | None = None, source: str | None = None, low_match: float | None = None,
                  page: int = 0, per_page: int = 12):
    df = read_csv(paths.TRACK_DIR / "tracks.csv")
    if df is None:
        return ok({"total": 0, "tracks": []})
    g = df.groupby("track_id", sort=False).agg(label=("label", "first"), pid=("pid", "first"),
                                               min_match=("match", "min"), n=("study_yr", "size"),
                                               aligned=("source", lambda s: (s == "aligned").any()))
    if label is not None:
        g = g[g["label"] == label]
    if source == "aligned":
        g = g[g["aligned"]]
    elif source == "known":
        g = g[~g["aligned"]]
    if low_match is not None:
        g = g[g["min_match"] < low_match]
    g = g.sort_values(["n", "label"], ascending=False, kind="stable")
    ids = g.index[page * per_page:(page + 1) * per_page]
    out = []
    for tid in ids:
        t = df[df["track_id"] == tid].sort_values("study_yr")
        out.append({"track_id": tid, "pid": int(t["pid"].iloc[0]), "label": int(t["label"].iloc[0]),
                    "split": t["split"].iloc[0], "anchor_yr": int(t["anchor_yr"].iloc[0]),
                    "cubes": [{"study_yr": int(r.study_yr), "source": r.source, "match": r.match,
                               "edge": str(r.edge) == "True", "nearest_mm": r.nearest_mm, "file": r.file,
                               "exists": (paths.TRACK_DIR / r.file).exists()} for r in t.itertuples()]})
    return ok({"total": int(len(g)), "page": page, "per_page": per_page, "tracks": out})


@app.get("/api/stage2/embeddings/summary")
def stage2_embeddings():
    f, t = paths.TRACK_DIR / "embeddings.npz", paths.TRACK_DIR / "tracks.csv"
    e = read_json(paths.CHECK_DIR / "stage2_embed.json")
    emb = embeddings()
    return ok({"exists": f.exists(), "updated": fmt_time(mtime(f)), "n": int(len(emb["files"])) if emb else 0,
               "stale": bool(f.exists() and t.exists() and mtime(f) < mtime(t)),
               "ref": e.get("ref") if e else None, "anchor": e.get("anchor") if e else None})


@app.get("/api/stage2/headroom")
def stage2_headroom():
    e = read_json(paths.CHECK_DIR / "stage2_embed.json")
    return ok({"headroom": (e or {}).get("headroom", []), "ref": (e or {}).get("ref")})


def explorer_data():
    emb, df = embeddings(), read_csv(paths.TRACK_DIR / "tracks.csv")
    if emb is None or df is None or len(df) != len(emb["files"]):
        return None
    c = emb["centre"]
    mu = c.mean(axis=0)
    _, _, vt = np.linalg.svd(c - mu, full_matrices=False)
    pc1 = (c - mu) @ vt[0]
    df = df.assign(logit=emb["logit"], pc1=pc1)
    newest = df.loc[df.groupby("track_id")["study_yr"].idxmax()]
    pts = [{"x": round(float(r.logit), 3), "y": round(float(r.pc1), 3), "label": int(r.label), "pid": int(r.pid),
            "yr": int(r.study_yr), "track_id": r.track_id, "split": r.split} for r in newest.itertuples()]
    multi = df.groupby("track_id").size()
    rng = np.random.default_rng(0)
    cand = [t for t in multi[multi >= 3].index]
    by_label = {lab: [t for t in cand if int(df.loc[df["track_id"] == t, "label"].iloc[0]) == lab] for lab in (0, 1)}
    chosen = [*rng.choice(by_label[1], min(15, len(by_label[1])), replace=False),
              *rng.choice(by_label[0], min(15, len(by_label[0])), replace=False)]
    paths_ = []
    for t in chosen:
        g = df[df["track_id"] == t].sort_values("study_yr")
        paths_.append({"track_id": t, "label": int(g["label"].iloc[0]), "pid": int(g["pid"].iloc[0]),
                       "points": [{"x": round(float(r.logit), 3), "y": round(float(r.pc1), 3), "yr": int(r.study_yr)}
                                  for r in g.itertuples()]})
    return {"points": pts, "paths": paths_}


@app.get("/api/stage2/explorer")
def stage2_explorer():
    return ok(cached("explorer", mtime(paths.TRACK_DIR / "embeddings.npz"), explorer_data))


@app.get("/api/stage2/results")
def stage2_results():
    res = read_csv(paths.MODEL_DIR / "stage2_results.csv")
    if res is None:
        return ok({"rows": []})
    rows = res.to_dict("records")
    for r in rows:
        r["by_anchor"] = json.loads(r["by_anchor"]) if isinstance(r.get("by_anchor"), str) else {}
    return ok({"rows": rows})


@app.get("/api/stage2/movers")
def stage2_movers(setting: str = "k3", split: str = "val"):
    if not re.fullmatch(r"k\d(_early)?(_plain)?(_s\d+)?", setting) or split not in ("val", "test"):
        raise HTTPException(400, "setting")
    f = paths.MODEL_DIR / f"stage2_pred_{setting}_{split}.csv"
    if not f.exists():
        return ok({"setting": setting, "points": [], "available": []})
    d = pd.read_csv(f)
    sig = lambda v: 1 / (1 + np.exp(-v))     # noqa: E731
    pts = [{"track_id": r.track_id, "pid": int(r.pid), "label": int(r.label), "anchor_yr": int(r.anchor_yr),
            "stage1": float(sig(r.stage1)), "tracker": float(sig(r.tracker)), "trend": float(sig(r.trend))}
           for r in d.itertuples()]
    avail = sorted(p.stem.removeprefix("stage2_pred_").removesuffix("_val")
                   for p in paths.MODEL_DIR.glob("stage2_pred_*_val.csv"))
    return ok({"setting": setting, "points": pts, "available": avail})


@app.get("/api/stage2/curve")
def stage2_curve(setting: str):
    if not re.fullmatch(r"k\d(_early)?(_plain)?(_s\d+)?", setting):
        raise HTTPException(400, "setting")
    f = paths.MODEL_DIR / f"tracker_{setting}_log.csv"
    return ok({"setting": setting, "curve": pd.read_csv(f).to_dict("records") if f.exists() else []})


# ---------- Run & Test ------------------------------------------------------------------------------

@app.get("/api/run/stream")
async def run_stream(request: Request, pid: int, mode: str = "cached", locate: str = "records",
                     track: str | None = None, pace: float | None = Query(None, ge=0, le=2)):
    if mode not in ("cached", "live") or locate not in ("records", "boxes"):
        raise HTTPException(400, "mode / locate")
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def worker():
        try:
            for ev in run_patient(pid, track, mode, locate, pace, cancel):
                loop.call_soon_threadsafe(q.put_nowait, ev)
                if cancel.is_set():
                    break
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)
    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=10)
                except asyncio.TimeoutError:
                    continue
                if ev is None:
                    return
                yield {"event": "run", "data": json.dumps(ev, separators=(",", ":"))}
        finally:
            cancel.set()
    return EventSourceResponse(stream(), ping=10)


TEST_SETTINGS = {"stage1", "k1", "k2", "k3", "k2_early", "k3_plain"}


def parse_setting(s):
    m = re.fullmatch(r"k(\d)(_early)?(_plain)?", s)
    return {"scans": int(m.group(1)), "early": bool(m.group(2)), "plain": bool(m.group(3))} if m else None


@app.get("/api/test")
def test_all():
    locks = read_locks()
    out = {}
    for s in sorted(TEST_SETTINGS):
        out[s] = test_one(s)
    return ok({"settings": out, "locks": locks})


def test_one(setting):
    lock = read_locks().get(setting)
    result = None
    if setting == "stage1":
        result = read_json(paths.TEST_RESULTS / "stage1.json")
        weights = paths.STAGE1_MODEL
    else:
        res = read_csv(paths.MODEL_DIR / "stage2_results.csv")
        if res is not None:
            r = res[(res["setting"] == setting) & (res["split"] == "test")]
            if len(r):
                result = r.iloc[-1].to_dict()
                result["by_anchor"] = json.loads(result["by_anchor"]) if isinstance(result.get("by_anchor"), str) else {}
        weights = paths.MODEL_DIR / f"tracker_{setting}.pt"
    running = [j for j in RUNNER.jobs.values() if j.type in ("test1", "test2") and j.status in ("running", "queued")
               and (setting == "stage1") == (j.type == "test1")
               and (j.type == "test1" or tracker_setting(j.args) == setting)]
    return {"setting": setting, "locked": lock is not None, "lock": lock, "result": result,
            "weights_exist": weights.exists(), "running": running[0].id if running else None}


@app.get("/api/test/{setting}")
def test_get(setting: str):
    if setting not in TEST_SETTINGS:
        raise HTTPException(404, "setting")
    return ok(test_one(setting))


@app.post("/api/test/{setting}")
def test_run(setting: str, body: TestRequest):
    if setting not in TEST_SETTINGS:
        raise HTTPException(404, "setting")
    lock = read_locks().get(setting)
    if lock and (body.confirm or "").strip() != CONFIRM:
        raise HTTPException(403, {"message": f"Locked: test already run on {lock['date']}", "confirm": CONFIRM})
    if lock:
        with (paths.APP_DATA / "test_reruns.jsonl").open("a") as f:
            f.write(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "setting": setting,
                                "previous": lock.get("date")}) + "\n")
    if setting == "stage1":
        job, err = RUNNER.submit("test1", {}, {}, queue=True)
    else:
        job, err = RUNNER.submit("test2", parse_setting(setting), {}, queue=True)
    if err:
        raise HTTPException(409, err)
    return {"job_id": job.id, "status": job.status}


# ---------- images ----------------------------------------------------------------------------------

SAFE = re.compile(r"[\w.-]+\.(npy|png)")
IMG_HEADERS = {"Cache-Control": "max-age=3600"}


def _cube_png(folder, file, axis, size, cross, index):
    if not SAFE.fullmatch(file):
        raise HTTPException(400, "file")
    f = folder / file
    if not f.exists():
        raise HTTPException(404, "cube not on disk (training data is not in git)")
    cube = np.load(f, mmap_mode="r")
    return Response(images.slice_png(np.asarray(cube), axis, size=size, cross=cross, index=index),
                    media_type="image/png", headers=IMG_HEADERS)


@app.get("/api/img/patch/{file}")
def img_patch(file: str, axis: int = Query(0, ge=0, le=2), size: int = Query(160, ge=32, le=512),
              cross: bool = True, index: int | None = None):
    return _cube_png(paths.PATCH_DIR, file, axis, size, cross, index)


@app.get("/api/img/track/{file}")
def img_track(file: str, axis: int = Query(0, ge=0, le=2), size: int = Query(160, ge=32, le=512),
              cross: bool = True, index: int | None = None):
    return _cube_png(paths.TRACK_DIR, file, axis, size, cross, index)


@app.get("/api/img/preview/{name}")
def img_preview(name: str):
    if not SAFE.fullmatch(name) or not (paths.PREVIEWS / name).exists():
        raise HTTPException(404, "preview")
    return FileResponse(paths.PREVIEWS / name, headers=IMG_HEADERS)


@app.get("/api/img/gradcam/{run_id}/{i}")
def img_gradcam(run_id: str, i: int):
    f = paths.STAGE1_EVAL / run_id / "gradcam" / f"{i}.png"
    if not re.fullmatch(r"[\w-]+", run_id) or not f.exists():
        raise HTTPException(404, "gradcam")
    return FileResponse(f, headers={"Cache-Control": "no-cache"})


@app.get("/api/img/check/{name}")
def img_check(name: str):
    if not SAFE.fullmatch(name) or not (paths.CHECK_DIR / name).exists():
        raise HTTPException(404, "check image")
    return FileResponse(paths.CHECK_DIR / name, headers={"Cache-Control": "no-cache"})


@app.get("/api/img/run/{run_id}/{name}")
def img_run(run_id: str, name: str):
    f = paths.RUNS / run_id / name
    if not re.fullmatch(r"[\w-]+", run_id) or not SAFE.fullmatch(name) or not f.exists():
        raise HTTPException(404, "run image")
    return FileResponse(f)


# ---------- the web app (production build) ----------------------------------------------------------

if (paths.WEB_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=paths.WEB_DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "no such API route")
    f = paths.WEB_DIST / full_path
    if full_path and f.is_file() and paths.WEB_DIST in f.resolve().parents:
        return FileResponse(f)
    index = paths.WEB_DIST / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return Response("<h1>P5 Studio API</h1><p>Build the web app: <code>cd app/web && npm run build</code>, "
                    "or use the Vite dev server on :5173.</p>", media_type="text/html")
