"""
Watch backtrack.py work, one step at a time, on a random patient.

Nothing is reimplemented: this runs the real backtrack.run_patient() in a thread with a line
tracer on it (sys.settrace). Whenever one of the statements in STOPS has just finished, the
tracer copies the function's own variables into a "step". The page (index.html) shows the steps.

The run never waits for the page: it works ahead while you read, so scans download meanwhile.
Nothing is written to tracks/: the cubes go to a temporary folder that is deleted afterwards.

Reads : cohort/ and patches/index.csv, made by build_cohort.py and extract_patches.py
        tracks/tracks.csv, if it is there, to compare the result with the saved one
Run   : python viewer/server.py        then open http://127.0.0.1:8010
"""
import ast
import math
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
sys.path.insert(0, str(CORE))              # config.py and backtrack.py are one folder up
import backtrack as bt                     # noqa: E402

for needed in (bt.COHORT_DIR / "scans.csv", bt.PATCH_DIR / "index.csv"):
    if not needed.exists():
        sys.exit(f"{needed} is missing: run build_cohort.py and extract_patches.py first")
bt.TMP = bt.TMP_DIR / "viewer"             # its own scratch folder: a running backtrack.py is not disturbed
SAVED = bt.TRACK_DIR / "tracks.csv"

SOURCE = Path(bt.__file__).read_text(encoding="utf-8")
T, S, SNAP = bt.TEMPLATE, bt.SEARCH, bt.SNAP_MM
NEAR = 120                                 # mm shown around a point in the close-up views

# (function, first characters of the statement) -> the step made once that statement has run
STOPS = {
    ("load_scan", "download("): "downloaded",
    ("load_scan", "vol, info = read_series("): "read",
    ("load_scan", "vol = to_1mm("): "resampled",
    ("load_scan", "lungs = lung_mask("): "lungs",
    ("run_patient", "centre = "): "centre",
    ("run_patient", "known = "): "known",
    ("match", "guess = "): "guess",
    ("match", "template = "): "template",
    ("match", "region = "): "region",
    ("match", "ncc = "): "ncc",
    ("match", "edge = "): "best",
    ("run_patient", 't["points"][yr] = '): "decide",
    ("run_patient", "tracks.append("): "new_track",
    ("run_patient", "np.save("): "saved",
    ("run_patient", "problems.append("): "problem",
}


# ---------- 1. Which line belongs to which statement ---------------------------------------

def read_statements():
    """(line -> (first, last) line of its statement, first line -> kind of step)."""
    lines, spans, stops = SOURCE.splitlines(), {}, {}
    for func in ast.parse(SOURCE).body:
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):        # outer statements first, so inner ones overwrite them
            if not isinstance(node, ast.stmt) or node is func:
                continue
            body = getattr(node, "body", None)        # for / if / try: only the header
            last = max(node.lineno, body[0].lineno - 1) if body else node.end_lineno
            for n in range(node.lineno, last + 1):
                spans[n] = (node.lineno, last)
            for (name, start), kind in STOPS.items():
                if name == func.name and lines[node.lineno - 1].strip().startswith(start):
                    stops[node.lineno] = kind
    if sorted(stops.values()) != sorted(STOPS.values()):
        raise SystemExit("backtrack.py has changed: every entry of STOPS in viewer/server.py "
                         f"must match exactly one statement. Found: {stops}")
    return spans, stops


SPANS, STOP_LINES = read_statements()
CODES = {f.__code__ for f in (bt.load_scan, bt.match, bt.run_patient)}


# ---------- 2. One run ----------------------------------------------------------------------

class Cancelled(BaseException):
    """Not an Exception, so that run_patient's own `except Exception` lets it through."""


def mm(p):
    return [round(float(v), 1) for v in p]


def txt(p):
    return "(" + ", ".join(f"{v:g}" for v in mm(p)) + ")"


def clean(v):
    """Numpy -> plain Python, NaN -> None, so it can be sent as JSON."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not math.isfinite(v) else v


class Run:
    lock = threading.Lock()                # one patient at a time
    ready = False

    def __init__(self, job):
        self.id = f"{job['pid']}-{time.time_ns()}"
        self.job, self.steps, self.arrays, self.meta = job, [], {}, {}
        self.state, self.error, self.cancel = "waiting", None, False
        self.now = {"what": "Waiting for the previous run to stop", "line": None, "since": time.time()}
        self.pending, self.ran, self.tracer_error = {}, [], None
        self.cubes = {}                    # (track no, year) -> array name
        self.volumes = {}                  # year -> full 1 mm volume, at most two
        threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        with Run.lock:
            folder = Path(tempfile.mkdtemp(prefix="backtrack_viewer_"))
            try:
                self.state = "running"
                if not Run.ready:
                    self.now = {"what": "Loading the IDC index (first run only)", "line": None, "since": time.time()}
                    bt.start_worker()
                    Run.ready = True
                bt.TRACK_DIR = folder      # np.save writes here, not into tracks/
                self.start_step()
                sys.settrace(self.trace)
                try:
                    rows, problems = bt.run_patient(self.job)
                finally:
                    sys.settrace(None)
                self.result_step(rows, problems)
                self.state = "done"
            except Cancelled:
                self.error = self.tracer_error
                self.state = "failed" if self.error else "cancelled"
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                self.state = "failed"
            finally:
                self.volumes.clear()
                shutil.rmtree(folder, ignore_errors=True)

    # ----- the tracer: Python calls trace() for each new function, line() before each line of ours

    def trace(self, frame, event, arg):
        if self.cancel:
            raise Cancelled
        return self.line if frame.f_code in CODES else None

    def line(self, frame, event, arg):
        if self.cancel:
            raise Cancelled
        if event == "exception":
            self.pending.pop(id(frame), None)          # the statement did not finish
            return self.line
        done = self.pending.get(id(frame))
        here = SPANS.get(frame.f_lineno) if event == "line" else None
        if done and done != here:
            del self.pending[id(frame)]
            self.ran.append(done)
            if done[0] in STOP_LINES:
                try:
                    self.step(STOP_LINES[done[0]], frame, done)
                except Exception as e:     # a viewer bug: run_patient must not blame the scan for it
                    self.tracer_error = f"viewer error in step '{STOP_LINES[done[0]]}': {type(e).__name__}: {e}"
                    raise Cancelled from e
        if here:
            self.pending[id(frame)] = here
            self.now = {"what": frame.f_code.co_name, "line": here[0], "since": time.time()}
        return self.line

    # ----- helpers for the steps

    def array(self, name, data, scale=(1, 1, 1), origin=(0, 0, 0)):
        """Keep an array for the page. `origin` = scan position of voxel 0; `scale` = scan voxels per voxel."""
        if name not in self.arrays:
            data = np.ascontiguousarray(data)
            self.arrays[name] = data.tobytes()
            self.meta[name] = clean({"shape": data.shape, "dtype": str(data.dtype),
                                     "scale": scale, "origin": origin})
        return name

    @staticmethod
    def gray(hu):
        """Hounsfield -> 0..255 with match()'s own limits, -1000 to 400."""
        return ((np.clip(hu, -1000, 400).astype(np.float32) + 1000) / 1400 * 255).astype(np.uint8)

    def cube(self, name, hu, centre, size):
        return self.array(name, self.gray(hu), origin=np.round(centre).astype(int) - size // 2)

    def near(self, name, yr, point):
        """Close-up of a scan around a point, at full 1 mm detail."""
        return self.cube(name, bt.cut(self.volumes[yr], point, NEAR), point, NEAR)

    def add(self, kind, title, text, panels=(), values=(), yr=None, track=None, span=None, func=None):
        self.steps.append(clean({
            "i": len(self.steps), "kind": kind, "title": title, "text": text, "panels": list(panels),
            "values": [[k, str(v)] for k, v in values], "yr": yr, "track": track,
            "span": span, "ran": self.ran, "func": func}))
        self.ran = []

    # ----- the steps

    def start_step(self):
        job = self.job
        n = sum(len(k) for k in job["known"].values())
        self.add("start", "The job", f"This patient has {len(job['screens'])} usable screenings and {n} known lesion "
                 "position(s). The code starts at the newest screening and walks back in time.",
                 [{"type": "job", "screens": [{"yr": yr, "uid": uid, "known": job["known"].get(yr, [])}
                                              for yr, uid in job["screens"]]}],
                 [("pid", job["pid"]), ("split", job["split"]), ("label", job["label"])])

    def step(self, kind, frame, span):
        v = frame.f_locals
        func = frame.f_code.co_name
        outer = v if func == "run_patient" else frame.f_back.f_locals
        yr = outer["yr"]
        no = None
        if func == "match" or kind == "decide":
            no = next(i for i, t in enumerate(outer["tracks"]) if t is outer["t"])
        at = len(self.steps)                           # makes array names unique

        def add(title, text, panels=(), values=(), track=no):
            self.add(kind, title, text, panels, values, yr, track, span, func)

        def tri(title, vol, focus, marks=(), boxes=(), mask=None):
            return {"type": "tri", "title": title, "vol": vol, "focus": mm(focus),
                    "marks": [{"p": mm(p), "label": label, "role": role} for p, label, role in marks],
                    "boxes": [{"c": mm(c), "size": size, "label": label, "role": role}
                              for c, size, label, role in boxes], "mask": mask}

        if kind == "downloaded":
            files = list(v["folder"].rglob("*.dcm"))
            mb = sum(f.stat().st_size for f in files) / 1e6
            add(f"Download the T{yr} scan", f"{len(files)} DICOM files, {mb:.0f} MB, from the Imaging Data Commons. "
                "They are deleted as soon as they have been read.",
                values=[("uid", v["uid"]), ("attempt", v["attempt"]), ("files", len(files))])

        elif kind == "read":
            vol, sp = v["vol"], v["info"]["spacing"]
            name = self.array(f"raw_T{yr}", self.gray(vol[::2, ::2, ::2]), scale=(2, 2, 2))
            add("Stack the slices", f"One 3D array, feet to head. A voxel is {sp[0]:.2f} x {sp[1]:.2f} x {sp[2]:.2f} mm "
                "(z, y, x). Drawn with square voxels, the side views therefore have the wrong proportions.",
                [tri("Voxels as stored", name, np.array(vol.shape) / 2)],
                [("vol.shape", vol.shape), ("spacing (mm)", tuple(round(s, 3) for s in sp)),
                 ("HU range", f"{vol.min()} to {vol.max()}")])

        elif kind == "resampled":
            vol = v["vol"]
            self.volumes[yr] = vol
            for newest in sorted(self.volumes)[2:]:    # like run_patient: two scans at most
                del self.volumes[newest]
            name = self.array(f"vol_T{yr}", self.gray(vol[::2, ::2, ::2]), scale=(2, 2, 2))
            add("Resample to 1 mm voxels", "Every voxel is now 1 x 1 x 1 mm, so positions and distances in voxels are "
                "millimetres and two scans can be compared.", [tri("1 mm scan", name, np.array(vol.shape) / 2)],
                [("vol.shape", vol.shape)])

        elif kind == "lungs":
            lungs = v["lungs"]
            mask = self.array(f"lungs_T{yr}", lungs[::2, ::2, ::2].astype(np.uint8), scale=(2, 2, 2))
            add("Find the lungs", "Air inside the body, keeping only parts over 200 ml, with holes filled in. "
                f"Here {lungs.sum() / 1e6:.1f} litres.",
                [tri("Lung mask", f"vol_T{yr}", np.array(lungs.shape) / 2, mask=mask)],
                [("lungs.sum()", f"{int(lungs.sum()):,} voxels")])

        elif kind == "centre":
            c = v["centre"]
            add("Centre of the lungs", "The centre of mass of the mask. Comparing it between two scans shows how far the "
                "lungs moved.", [tri("Lung centre", f"vol_T{yr}", c, [(c, "lung centre", "centre")],
                                     mask=f"lungs_T{yr}")], [("centre", txt(c))])

        elif kind == "known":
            known = v["known"]
            text = f"{len(known)} known position(s) at T{yr}. " if known else f"No known lesions at T{yr}. "
            text += ("This is the newest usable screening, so there is no track to follow yet."
                     if v["newer"] is None else f"Next, every track from T{v['newer'][0]} is looked for in this scan.")
            marks = [(k, f"known {i}", "known") for i, (k, _) in enumerate(known)]
            add(f"Known lesions at T{yr}", text,
                [tri(f"T{yr}", f"vol_T{yr}", known[0][0] if known else v["centre"], marks)],
                [(f"known[{i}]", f"{txt(k)}  label {lab}") for i, (k, lab) in enumerate(known)])

        elif kind == "guess":
            n_yr, point, shift, guess = outer["n_yr"], v["point"], v["shift"], v["guess"]
            new = self.near(f"near_{at}a", n_yr, point)
            old = self.near(f"near_{at}b", yr, guess)
            add(f"Track {no}: first guess in T{yr}", f"The lungs' centre moved by {txt(shift)} mm (z, y, x) between T{n_yr} and "
                f"T{yr}. The lesion's T{n_yr} position is moved by the same amount.",
                [tri(f"T{n_yr} (newer): where the lesion is", new, point, [(point, f"lesion at T{n_yr}", "point")]),
                 tri(f"T{yr} (older): where it might be", old, guess,
                     [(point, "unshifted", "centre"), (guess, "first guess", "guess")])],
                [("point", txt(point)), ("shift", txt(shift)), ("guess", txt(guess))])

        elif kind == "template":
            n_yr, point = outer["n_yr"], v["point"]
            self.template = self.cube(f"template_{at}", v["template"], point, T)
            add(f"Track {no}: the pattern to look for", f"A {T} mm cube cut from T{n_yr} around the lesion. It is big enough to "
                "include the anatomy around the lesion, such as vessels, airways and chest wall.",
                [tri(f"T{n_yr}: the template", self.template, point, [(point, "lesion", "point")]),
                 tri(f"T{n_yr}: where it comes from", self.near(f"near_{at}", n_yr, point), point,
                     [(point, "lesion", "point")], [(point, T, "template", "point")])],
                [("template.shape", v["template"].shape), ("TEMPLATE", T)])

        elif kind == "region":
            guess, size = v["guess"], T + 2 * S
            self.region = self.cube(f"region_{at}", v["region"], guess, size)
            add(f"Track {no}: the area to search", f"A {size} mm cube of T{yr} around the first guess: the {T} mm template plus "
                f"{S} mm of room on every side. The centre of the match must land inside the dashed box.",
                [tri(f"T{yr}: the search region", self.region, guess, [(guess, "first guess", "guess")],
                     [(guess, 2 * S, "possible centres", "guess")])],
                [("region.shape", v["region"].shape), ("SEARCH", S)])

        elif kind in ("ncc", "best"):
            ncc, guess = v["ncc"], v["guess"]
            peak = np.unravel_index(np.argmax(ncc), ncc.shape) if kind == "ncc" else v["best"]
            if kind == "ncc":
                self.scores = self.array(f"ncc_{at}", ncc.astype(np.float32))
            panel = {"type": "ncc", "ncc": self.scores, "template": self.template, "region": self.region,
                     "best": peak, "guess": guess, "search": S, "size": T, "yr": yr, "nYr": outer["n_yr"],
                     "start": peak if kind == "best" else [S, S, S]}
            if kind == "ncc":
                add(f"Track {no}: slide the template over the region", f"The template is tried at all {ncc.size:,} offsets. Each gets a "
                    "correlation score: 1 is a perfect match, 0 is unrelated. The view opens at the first guess. "
                    "Click or drag on a score map to try another offset.", [panel],
                    [("ncc.shape", ncc.shape), ("ncc.min()", f"{ncc.min():.4f}"), ("ncc.max()", f"{ncc.max():.4f}"),
                     ("score at first guess", f"{ncc[S, S, S]:.4f}")])
            else:
                move = peak - S
                self.found = guess + move              # what match() is about to return
                text = (f"The best score is {ncc.max():.3f}, {np.linalg.norm(move):.1f} mm from the first guess. "
                        f"The match is at {txt(self.found)}.")
                if v["edge"]:
                    text += " It lies on the border of the search area, so the true position may be outside: edge is True."
                add(f"Track {no}: take the best score", text, [panel],
                    [("best", tuple(int(b) for b in peak)), ("best - SEARCH", txt(move)),
                     ("returned position", txt(self.found)), ("score", f"{ncc.max():.4f}"), ("edge", v["edge"])])

        elif kind == "decide":
            known, point, found = v["known"], v["t"]["points"][yr], self.found   # a snap overwrites pos
            snapped = point["source"] == "known"
            if not known:
                text = f"There is no known lesion at T{yr}, so the matched position is kept (source: aligned)."
            elif snapped:
                text = (f"The nearest known lesion is {v['nearest']:.1f} mm away, within {SNAP} mm, so the track "
                        "takes its exact centre (source: known).")
            else:
                text = (f"The nearest known lesion is {v['nearest']:.1f} mm away, more than {SNAP} mm, so it counts as a "
                        "different lesion and the matched position is kept (source: aligned).")
            marks = [(k, f"known {i}", "known") for i, (k, _) in enumerate(known)] + [(found, "match", "match")]
            add(f"Track {no}: {'snap to the known lesion' if snapped else 'keep the match'}", text,
                [tri(f"T{yr}: the circle is {SNAP} mm around the match", self.near(f"near_{at}", yr, found), found, marks,
                     [(found, 2 * SNAP, "", "circle")])],
                [(f"dist[{i}]", f"{d:.1f} mm") for i, d in enumerate(v["dist"])]
                + [("source", point["source"]), ("pos", txt(point["pos"])), ("match", f"{point['match']:.4f}"),
                   ("claimed", sorted(v["claimed"]) or "none")])

        elif kind == "new_track":
            no, p = len(v["tracks"]) - 1, np.array(v["k"])
            add(f"Start track {no}", f"No newer track reached known lesion {v['i']}, so it starts a track of its own, anchored at T{yr}.",
                [tri(f"T{yr}", self.near(f"near_{at}", yr, p), p, [(p, f"known {v['i']}", "known")])],
                [("anchor", yr), ("label", f"{v['label']} ({'cancer' if v['label'] else 'benign'})"), ("pos", txt(p))], no)

        elif kind == "saved":
            no, p = v["no"], v["t"]["points"][yr]["pos"]
            file = bt.TRACK_DIR / f"{v['pid']}_{no}_T{yr}.npy"
            cube = np.load(file)                       # what was really written
            self.cubes[no, yr] = self.cube(f"cube_{no}_T{yr}", cube, p, bt.STORE)
            add(f"Track {no}: cut the T{yr} cube", f"The {bt.STORE} mm cube around the position, saved for the CNN.",
                [tri(file.name, self.cubes[no, yr], p, [(p, "position", "point")])],
                [("file", file.name), ("shape", cube.shape), ("dtype", cube.dtype)], no)

        elif kind == "problem":
            add(f"T{yr} skipped", "This scan could not be used. If there is an older one, it is matched directly "
                "against the last good scan.", values=[("problem", v["problems"][-1])])

    def result_step(self, rows, problems):
        saved, cols = {}, ["study_yr", "source", "match", "edge", "nearest_mm", "z", "y", "x"]
        if SAVED.exists():
            df = pd.read_csv(SAVED)
            saved = {(r.track_id, r.study_yr): r for r in df[df["pid"] == self.job["pid"]].itertuples()}
        tracks, same = {}, 0
        for r in rows:
            no = int(r["track_id"].rsplit("_", 1)[1])
            old = saved.get((r["track_id"], r["study_yr"]))
            equal = old is not None and all(clean(r[c]) == clean(getattr(old, c)) for c in cols)
            same += equal
            t = tracks.setdefault(no, {"id": r["track_id"], "label": r["label"], "cubes": []})
            t["cubes"].append({**{c: r[c] for c in cols}, "vol": self.cubes[no, r["study_yr"]], "same": equal})
        text = f"{len(tracks)} track(s), {len(rows)} cube(s), {len(problems)} problem(s). "
        if not saved:
            text += "There is no saved result for this patient to compare with."
        elif same == len(rows) == len(saved):
            text += f"All {same} rows are the same as in tracks/tracks.csv."
        else:
            text += f"{same} of {len(rows)} rows are the same as in tracks/tracks.csv, which has {len(saved)}."
        self.add("result", "The finished tracks", text, [{"type": "tracks", "tracks": list(tracks.values())}],
                 [("problem", p) for p in problems])


# ---------- 3. The web server ---------------------------------------------------------------

app = FastAPI(title="backtrack.py viewer")
JOBS = {j["pid"]: j for j in bt.make_jobs()}
current: Run | None = None
start_lock = threading.Lock()


@app.get("/")
def page():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/source")
def source():
    return {"lines": SOURCE.splitlines()}


@app.post("/api/run")
def start(pid: int | None = None, kind: str = "any", screens: int = 0):
    """Start on `pid`, or on a random train/validation patient that fits the filters."""
    global current
    if pid is None:
        pool = [j for j in JOBS.values() if j["split"] != "test"
                and (kind == "any" or j["label"] == (kind == "cancer"))
                and (not screens or len(j["screens"]) == screens)]
        if not pool:
            raise HTTPException(404, "No patient fits these filters.")
        job = random.choice(pool)
    elif pid in JOBS:
        job = JOBS[pid]
    else:
        raise HTTPException(404, f"backtrack.py does not handle patient {pid}: "
                                 "it needs a known lesion and at least two screenings.")
    with start_lock:
        if current:
            current.cancel = True
        current = Run(job)
        return {"id": current.id}


def get_run(run_id):
    run = current
    if run is None or run.id != run_id:
        raise HTTPException(410, "This run was replaced by a newer one.")
    return run


def panel_arrays(p):
    if p["type"] == "tri":
        return [n for n in (p["vol"], p["mask"]) if n]
    if p["type"] == "ncc":
        return [p["ncc"], p["template"], p["region"]]
    if p["type"] == "tracks":
        return [c["vol"] for t in p["tracks"] for c in t["cubes"]]
    return []


@app.get("/api/run/{run_id}")
def poll(run_id: str, since: int = 0):
    run = get_run(run_id)
    state = run.state                      # read before the steps: "done" then means all of them
    steps, job, now = run.steps[since:], run.job, run.now
    used = {n for s in steps for p in s["panels"] for n in panel_arrays(p)}
    return {"state": state, "error": run.error, "steps": steps, "arrays": {n: run.meta[n] for n in used},
            "now": {"what": now["what"], "line": now["line"], "seconds": round(time.time() - now["since"], 1)},
            "job": {"pid": job["pid"], "split": job["split"], "label": job["label"],
                    "years": [yr for yr, _ in job["screens"]]}}


@app.get("/api/array/{run_id}/{name}")
def array(run_id: str, name: str):
    run = get_run(run_id)
    if name not in run.arrays:
        raise HTTPException(404, "No such array.")
    return Response(run.arrays[name], media_type="application/octet-stream")


if __name__ == "__main__":
    print(f"{len(JOBS)} patients. Open http://127.0.0.1:8010", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8010, log_level="warning")
