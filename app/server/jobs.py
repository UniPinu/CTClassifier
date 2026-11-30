"""Job runner: two lanes (data, compute), one job running per lane, subprocesses, parsed progress.

Every job gets runs/<yyyymmdd-hhmmss>-<type>/ with log.txt and meta.json; runs/index.json lists them.
Pipeline scripts run as `python -u <script>`; the app's own tasks (evaluation, Grad-CAM, test,
preview, registry) run as `python -u -m app.server.tasks <type> <json>` so they can be stopped too.
"""
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

from . import paths

WINDOWS = sys.platform == "win32"

DATA, COMPUTE = "data", "compute"
TRACKER_FLAGS = ("early", "plain", "overfit")


def _tracker_args(a, test=False):
    k = min(3, max(1, int(a.get("scans", 2))))
    out = ["step4_tracker.py", "--scans", str(k)] + [f"--{f}" for f in TRACKER_FLAGS if a.get(f)]
    if a.get("seed") is not None:
        out += ["--seed", str(int(a["seed"]))]
    return out + (["--test"] if test else [])


def tracker_setting(a) -> str:
    return f"k{int(a.get('scans', 2))}" + "_early" * bool(a.get("early")) + "_plain" * bool(a.get("plain"))


TYPES = {
    "cohort": (DATA, lambda a: ["step1_cohort.py"]),
    "extract": (DATA, lambda a: ["step2_parallel.py", "--workers", str(int(a.get("workers", 6)))]),
    "check2": (DATA, lambda a: ["step2_check.py"]),
    "tracks": (DATA, lambda a: ["step4_sequences.py", "--workers", str(int(a.get("workers", 6)))]
               + (["--limit", str(int(a["limit"]))] if a.get("limit") else [])),
    "check4": (DATA, lambda a: ["step4_check.py"]),
    "preview": (DATA, lambda a: ["-m", "app.server.tasks", "preview", json.dumps(a)]),
    "registry": (DATA, lambda a: ["-m", "app.server.tasks", "registry", "{}"]),
    "overfit1": (COMPUTE, lambda a: ["step3_train.py", "--overfit"]),
    "train1": (COMPUTE, lambda a: ["step3_train.py"]),
    "eval1": (COMPUTE, lambda a: ["-m", "app.server.tasks", "eval1", json.dumps(a)]),
    "gradcam": (COMPUTE, lambda a: ["-m", "app.server.tasks", "gradcam", json.dumps(a)]),
    "test1": (COMPUTE, lambda a: ["-m", "app.server.tasks", "test1", json.dumps(a)]),
    "embed": (COMPUTE, lambda a: ["step4_embed.py"]),
    "overfit2": (COMPUTE, lambda a: _tracker_args({**a, "overfit": True})),
    "train2": (COMPUTE, lambda a: _tracker_args({**a, "overfit": False})),
    "test2": (COMPUTE, lambda a: _tracker_args({**a, "overfit": False}, test=True)),
}
ENV_KEYS = {"P5_EPOCHS", "P5_LEARNING_RATE", "P5_BATCH_SIZE", "P5_SEED", "P5_TRACKER_EPOCHS"}
DOWNLOADS = {"cohort", "extract", "tracks", "preview"}       # jobs that use the network / tmp_dicom
REBUILD_AFTER = {"cohort", "extract", "tracks", "train2", "test2"}

F = r"([\d.]+)"
PARSERS = {
    "extract": [(re.compile(r"^\[(\d+)/(\d+)\] pid (\d+) T(\d): (\d+) patches, (\d+) problems, " + F + " GB used"),
                 ("done", "total", "pid", "yr", "patches", "problems", "gb"))],
    "tracks": [(re.compile(r"^\[(\d+)/(\d+)\] pid (\d+)(?: \((\w+)\))?: (\d+) tracks, (\d+) cubes, (?:(\d+) problems, )?"
                           + F + " GB used"),
                ("done", "total", "pid", "kind", "tracks", "cubes", "problems", "gb"))],
    "overfit1": [(re.compile(r"^epoch\s+(\d+)\s+train loss " + F + r"\s*$"), ("epoch", "train_loss"))],
    "train1": [(re.compile(r"^epoch\s+(\d+)\s+train loss " + F + r"\s+val loss " + F + r"\s+val AUC " + F),
                ("epoch", "train_loss", "val_loss", "val_auc")),
               (re.compile(r"^Training on (\d+) patches \((\d+) cancer\), validating on (\d+)"),
                ("n_train", "n_train_cancer", "n_val"))],
    "check4": [(re.compile(r"cancer\s+all\s+vs radiologist box\s*: n\s+(\d+), median\s+" + F
                           + r" mm, within 10 mm (\d+)%, within 15 mm (\d+)%"),
                ("n", "median_mm", "within_10", "within_15"))],
    "embed": [(re.compile(r"^Embedded (\d+) cubes"), ("cubes",)),
              (re.compile(r"anchor cubes of val tracks\s*: " + F), ("anchor_auc",)),
              (re.compile(r"val patches, cancer vs benign : " + F), ("ref_auc",))],
}
_tracker = [(re.compile(r"^epoch\s+(\d+)\s+train loss " + F + r"(?:\s+val AUC " + F + ")?"),
             ("epoch", "train_loss", "val_auc")),
            (re.compile(r"^(Tracker|Stage 1 \(newest\)|Score trend)\s+" + F + r" \[" + F + ", " + F + r"\]\s+" + F),
             ("which", "auc", "lo", "hi", "spec90")),
            (re.compile(r"^Tracker - Stage 1\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]"),
             ("diff", "diff_lo", "diff_hi"))]
for t in ("overfit2", "train2", "test2"):
    PARSERS[t] = _tracker
PARSERS["overfit1"].append((re.compile(r"Overfit check: final train loss " + F + r".*?: (OK|NOT OK)"),
                            ("final_loss", "verdict")))
PARSERS["overfit2"] = _tracker + [PARSERS["overfit1"][-1]]
NOISE = (" - Disk size", " - Not using s5cmd", " - Successfully downloaded", "Downloading data:")


def _num(v):
    if v is None:
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def sha256(path) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Job:
    def __init__(self, type_, args, env, queued=False):
        self.type, self.args, self.env = type_, dict(args or {}), {k: str(v) for k, v in (env or {}).items()
                                                                     if k in ENV_KEYS and v not in (None, "")}
        self.lane = TYPES[type_][0]
        self.id = f"{datetime.now():%Y%m%d-%H%M%S}-{type_}"
        while (paths.RUNS / self.id).exists():
            time.sleep(1)
            self.id = f"{datetime.now():%Y%m%d-%H%M%S}-{type_}"
        self.folder = paths.RUNS / self.id
        self.folder.mkdir(parents=True)
        self.status = "queued" if queued else "running"
        self.start_ts = self.end_ts = None
        self.proc = None
        self.lines = deque(maxlen=2000)
        self.progress: dict = {}
        self.metrics: dict = {}
        self.curve: list = []
        self.subscribers: list = []
        self.lock = threading.Lock()
        self.returncode = None
        self.stop_requested = False
        self._last_meta = 0.0

    # ----- state -----
    def meta(self) -> dict:
        return {"id": self.id, "type": self.type, "lane": self.lane, "args": self.args, "env": self.env,
                "status": self.status, "start": _fmt(self.start_ts), "end": _fmt(self.end_ts),
                "start_ts": self.start_ts, "end_ts": self.end_ts,
                "seconds": round((self.end_ts or time.time()) - self.start_ts, 1) if self.start_ts else None,
                "progress": self.progress, "metrics": self.metrics, "curve": self.curve,
                "returncode": self.returncode,
                "artifacts": sorted(p.name for p in self.folder.iterdir() if p.name not in ("meta.json", "log.txt"))}

    def write_meta(self, force=False):
        if not force and time.time() - self._last_meta < 2:
            return
        self._last_meta = time.time()
        tmp = self.folder / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta(), default=str))
        os.replace(tmp, self.folder / "meta.json")

    # ----- events to subscribers -----
    def publish(self, event: dict):
        for loop, q in list(self.subscribers):
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except RuntimeError:
                pass

    def subscribe(self):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        entry = (loop, q)
        with self.lock:
            backlog = list(self.lines)
            self.subscribers.append(entry)
        return entry, backlog

    def unsubscribe(self, entry):
        with self.lock:
            if entry in self.subscribers:
                self.subscribers.remove(entry)

    # ----- running -----
    def start(self):
        self.status, self.start_ts = "running", time.time()
        env = {**os.environ, **self.env, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        cmd = [sys.executable, "-u", *TYPES[self.type][1](self.args)]
        self.log_line(f"$ {' '.join(cmd[1:])}" + (f"   env {self.env}" if self.env else ""))
        self.proc = subprocess.Popen(cmd, cwd=paths.REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                     start_new_session=not WINDOWS)
        self.write_meta(force=True)
        self.publish({"event": "status", "data": {"status": self.status}})
        threading.Thread(target=self._pump, daemon=True).start()

    def log_line(self, line):
        stamped = f"{datetime.now():%H:%M:%S}  {line}"
        with self.lock:
            self.lines.append(stamped)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as f:
            f.write(stamped + "\n")
        self.publish({"event": "log", "data": stamped})

    def parse(self, line):
        for rx, names in PARSERS.get(self.type, []):
            m = rx.search(line)
            if not m:
                continue
            vals = {n: _num(v) for n, v in zip(names, m.groups()) if v is not None}
            if "epoch" in vals:
                self.curve.append(vals)
                self.metrics["epoch"] = vals["epoch"]
                if "val_auc" in vals:
                    self.metrics["best_val_auc"] = max(self.metrics.get("best_val_auc", 0), vals["val_auc"])
                    aucs = [c["val_auc"] for c in self.curve if "val_auc" in c]
                    self.metrics["last10"] = sum(aucs[-10:]) / len(aucs[-10:])
                if self.type in ("train2", "test2"):
                    import config
                    vals["total"] = int(self.env.get("P5_TRACKER_EPOCHS", config.TRACKER_EPOCHS))
                elif self.env.get("P5_EPOCHS") or self.type == "overfit1":
                    vals["total"] = int(self.env.get("P5_EPOCHS", 100 if self.type == "overfit1" else 0)) or None
            elif "which" in vals:
                key = {"Tracker": "tracker", "Stage 1 (newest)": "stage1", "Score trend": "trend"}[vals.pop("which")]
                self.metrics.update({f"{key}_{k}": v for k, v in vals.items()})
                continue
            else:
                self.metrics.update(vals)
            self.progress = vals
            self.publish({"event": "progress", "data": vals})

    def _pump(self):
        for raw in self.proc.stdout:
            line = raw.rstrip()
            if not line or any(n in line for n in NOISE):
                continue
            self.log_line(line)
            try:
                self.parse(line)
            except Exception as e:      # a parser must never kill the pump
                self.log_line(f"[parser] {e}")
            self.write_meta()
        self.returncode = self.proc.wait()
        self.end_ts = time.time()
        self.status = "stopped" if self.stop_requested else "done" if self.returncode == 0 else "failed"
        try:
            self.after()
        except Exception as e:
            self.log_line(f"[after] {e}")
            if self.status == "done":
                self.status = "failed"
        self.log_line(f"[{self.status}, exit code {self.returncode}, {self.end_ts - self.start_ts:.0f} s]")
        self.write_meta(force=True)
        self.publish({"event": "status", "data": {"status": self.status}})
        RUNNER.finished(self)

    def after(self):
        """Copy artifacts, record locks, read the results row."""
        if self.status != "done":
            return
        if self.type == "train1":
            for src in (paths.MODEL_DIR / "best.pt", paths.MODEL_DIR / "log.csv",
                        paths.CHECK_DIR / "training_curves.png"):
                if src.exists():
                    shutil.copy2(src, self.folder / src.name)
            self.log_line(f"Copied best.pt, log.csv, training_curves.png to runs/{self.id}/")
        if self.type in ("train2", "test2"):
            import pandas as pd
            f = paths.MODEL_DIR / "stage2_results.csv"
            if f.exists():
                row = pd.read_csv(f).iloc[-1].to_dict()
                from .registry import clean
                self.metrics["result"] = clean(row)
            setting = tracker_setting(self.args)
            for src in (paths.MODEL_DIR / f"tracker_{setting}.pt", paths.MODEL_DIR / f"tracker_{setting}_log.csv"):
                if src.exists():
                    shutil.copy2(src, self.folder / src.name)
        if self.type == "test2":
            setting = tracker_setting(self.args)
            write_lock(setting, paths.MODEL_DIR / f"tracker_{setting}.pt", self.id, self.metrics.get("result"))
        if self.type == "test1":
            write_lock("stage1", paths.STAGE1_MODEL, self.id, None)

    def stop(self):
        if self.status == "queued":
            self.status, self.end_ts = "stopped", time.time()
            self.write_meta(force=True)
            RUNNER.drop(self)
            return
        if not self.proc or self.proc.poll() is not None:
            return
        self.stop_requested = True
        self.log_line("[stop requested]")
        if WINDOWS:      # the venv launcher starts a second python, plus workers: the whole tree
            subprocess.run(["taskkill", "/T", "/PID", str(self.proc.pid)], capture_output=True)
        else:
            import signal
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        def kill_later(proc=self.proc):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if WINDOWS:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                else:
                    import signal
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        threading.Thread(target=kill_later, daemon=True).start()


def _fmt(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None


# ---------- test-once locks -----------------------------------------------------------------------

def read_locks() -> dict:
    try:
        return json.loads(paths.TEST_LOCKS.read_text()) if paths.TEST_LOCKS.exists() else {}
    except ValueError:
        return {}


def write_lock(setting, weights, job_id, result):
    locks = read_locks()
    prev = locks.get(setting)
    entry = {"setting": setting, "sha256": sha256(weights), "weights": str(weights),
             "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "job": job_id, "result": result,
             "history": (prev or {}).get("history", []) + ([{k: prev[k] for k in ("date", "job", "sha256")}]
                                                            if prev else [])}
    locks[setting] = entry
    paths.TEST_LOCKS.write_text(json.dumps(locks, indent=1, default=str))


CONFIRM = "I understand this invalidates the test set"


# ---------- the runner ------------------------------------------------------------------------------

class Runner:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.running: dict[str, Job | None] = {DATA: None, COMPUTE: None}
        self.queues: dict[str, deque] = {DATA: deque(), COMPUTE: deque()}
        self.lock = threading.RLock()
        self._load_history()

    def _load_history(self):
        """Past jobs from runs/*/meta.json; a job that was running when the server died is marked failed."""
        for d in sorted(paths.RUNS.glob("*-*")):
            f = d / "meta.json"
            if not f.exists():
                continue
            try:
                m = json.loads(f.read_text())
            except ValueError:
                continue
            if m.get("status") in ("running", "queued"):
                m["status"] = "failed"
                m["error"] = "server restarted while the job was running"
                f.write_text(json.dumps(m, default=str))
        self.write_index()

    def submit(self, type_, args=None, env=None, queue=False) -> tuple[Job | None, str | None]:
        if type_ not in TYPES:
            return None, f"unknown job type {type_}"
        lane = TYPES[type_][0]
        with self.lock:
            busy = self.running[lane] is not None
            if busy and not queue:
                return None, "busy"
            job = Job(type_, args, env, queued=busy)
            self.jobs[job.id] = job
            if busy:
                self.queues[lane].append(job)
                job.write_meta(force=True)
                job.log_line(f"queued behind {self.running[lane].id}")
            else:
                self.running[lane] = job
                job.start()
        self.write_index()
        return job, None

    def finished(self, job):
        with self.lock:
            if self.running[job.lane] is job:
                self.running[job.lane] = None
            nxt = self.queues[job.lane].popleft() if self.queues[job.lane] else None
            if nxt:
                self.running[job.lane] = nxt
                nxt.start()
        self.write_index()
        if job.status == "done" and job.type in REBUILD_AFTER:
            threading.Thread(target=_rebuild_registry, daemon=True).start()

    def drop(self, job):
        with self.lock:
            if job in self.queues[job.lane]:
                self.queues[job.lane].remove(job)
        self.write_index()

    def lanes(self) -> dict:
        with self.lock:
            return {lane: {"running": j.id if j else None, "type": j.type if j else None,
                           "queue": [q.id for q in self.queues[lane]]} for lane, j in self.running.items()}

    def download_running(self) -> bool:
        j = self.running[DATA]
        return bool(j and j.type in DOWNLOADS)

    def get_meta(self, job_id) -> dict | None:
        if job_id in self.jobs:
            return self.jobs[job_id].meta()
        f = paths.RUNS / job_id / "meta.json"
        if f.exists() and f.resolve().parent.parent == paths.RUNS.resolve():
            try:
                return json.loads(f.read_text())
            except ValueError:
                return None
        return None

    def list(self, limit=200) -> list[dict]:
        out = []
        for d in sorted(paths.RUNS.glob("*-*"), reverse=True)[:limit]:
            if d.name in self.jobs:
                m = self.jobs[d.name].meta()
            else:
                try:
                    m = json.loads((d / "meta.json").read_text())
                except (OSError, ValueError):
                    continue
            m.pop("curve", None)
            out.append(m)
        return out

    def write_index(self):
        try:
            idx = [{k: m.get(k) for k in ("id", "type", "lane", "status", "start", "end", "seconds")}
                   for m in self.list(10_000)]
            tmp = paths.RUNS / "index.json.tmp"
            tmp.write_text(json.dumps(idx, indent=1))
            os.replace(tmp, paths.RUNS / "index.json")
        except OSError:
            pass


def _rebuild_registry():
    try:
        from . import registry
        registry.build(log=lambda *_: None)
    except Exception as e:    # never break the runner over the registry
        print(f"registry rebuild failed: {e}", file=sys.stderr)


RUNNER = Runner()
