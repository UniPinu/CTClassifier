"""Run the whole pipeline on one patient and yield events for the live flow diagram.

    run_patient(pid, track=None, mode="cached", locate="records")  -> iterator of event dicts

cached : cubes and walk-back values from tracks/tracks.csv (step 4a's own output); falls back to
         live when the patient has no cached track.
live   : download every screening up to the anchor (one scan on disk at a time, DICOM deleted right
         after reading), locate the lesion(s) from the trial records or the Sybil boxes, walk back with
         step 4a's template matching, crop, embed, run the tracker.

Pipeline functions are reused, not reimplemented: step4_sequences.load_scan / match / cut,
step2_patches.find_nodule / cancer_centres / LOBE_SIDE, step3_model.PatchCNN / to_unit,
step3_gradcam.grad_cam, step4_tracker.Tracker. Only the GRU is unrolled by hand, to expose h_t, z_t
and r_t (checked against nn.GRU's own output).
"""
import functools
import json
import threading
import time
import uuid

import numpy as np
import pandas as pd

from . import images, paths, registry
from .patient import LOBE, LOBE_LONG, cancer_lobes
from .registry import clean, read_csv

STORE, PATCH = 72, 64
C0 = (STORE - PATCH) // 2
_live_lock = threading.Lock()


# ---------- cached resources -------------------------------------------------------------------

def _mtime(f):
    return f.stat().st_mtime if f.exists() else None


@functools.lru_cache(maxsize=2)
def _annotations(stamp):
    return json.loads(paths.ANNOTATIONS.read_text()) if stamp else {}


def annotations() -> dict:
    return _annotations(_mtime(paths.ANNOTATIONS))


@functools.lru_cache(maxsize=2)
def _embeddings(stamp):
    if not stamp:
        return None
    e = np.load(paths.TRACK_DIR / "embeddings.npz")
    return {k: e[k] for k in e.files}


def embeddings():
    return _embeddings(_mtime(paths.TRACK_DIR / "embeddings.npz"))


@functools.lru_cache(maxsize=2)
def _tracks(stamp):
    return pd.read_csv(paths.TRACK_DIR / "tracks.csv") if stamp else None


def tracks_df():
    return _tracks(_mtime(paths.TRACK_DIR / "tracks.csv"))


@functools.lru_cache(maxsize=2)
def _stage1(stamp):
    import torch

    from step3_model import PatchCNN
    model = PatchCNN()
    model.load_state_dict(torch.load(paths.STAGE1_MODEL, map_location="cpu"))
    model.eval()
    return model


def stage1_model():
    return _stage1(_mtime(paths.STAGE1_MODEL))


@functools.lru_cache(maxsize=8)
def _tracker(path, stamp):
    import torch

    from step4_tracker import Tracker
    state = torch.load(path, map_location="cpu")
    plain = state["gru.weight_ih_l0"].shape[1] == 128
    model = Tracker(plain)
    model.load_state_dict(state)
    model.eval()
    return model


def tracker_model(setting):
    f = paths.MODEL_DIR / f"tracker_{setting}.pt"
    return _tracker(str(f), _mtime(f)) if f.exists() else None


# ---------- per-cube computations ---------------------------------------------------------------

def centre_crop(cube):
    return cube[C0:C0 + PATCH, C0:C0 + PATCH, C0:C0 + PATCH]


def encode(cube):
    """Embedding (128,), logit, score and Grad-CAM overlay of one 72^3 HU cube (centre crop, like PatchDataset)."""
    import torch

    from step3_gradcam import grad_cam
    from step3_model import to_unit
    model = stage1_model()
    x = torch.from_numpy(to_unit(centre_crop(cube)).astype(np.float32))[None, None]
    with _model_lock:                     # grad_cam hooks the shared model: one cube at a time
        t0 = time.perf_counter()
        with torch.no_grad():
            e = model.encoder(x)
            logit = float(model.head(e))
        ms = (time.perf_counter() - t0) * 1000
        cam = grad_cam(model, x)[0].numpy()
    return e[0].numpy(), logit, ms, cam


_model_lock = threading.Lock()


def disk_used_gb() -> float:
    """Patches + track cubes (thousands of files): recounted at most every 30 s."""
    now = time.time()
    if now - _disk["t"] > 30:
        _disk.update(t=now, gb=sum(f.stat().st_size for d in (paths.PATCH_DIR, paths.TRACK_DIR) if d.exists()
                                   for f in d.glob("*.npy")) / 1e9)
    return _disk["gb"]


_disk = {"t": 0.0, "gb": 0.0}


def gru_steps(model, emb: np.ndarray):
    """Unroll the tracker's GRU by hand. emb: (k, 128) oldest first. PyTorch gate order: r, z, n."""
    import torch
    with torch.no_grad():
        e = torch.from_numpy(emb.astype(np.float32))[None]
        x = e if model.plain else torch.cat([e, e - torch.cat([e[:, :1], e[:, :-1]], dim=1)], dim=2)
        g = model.gru
        w_ih, w_hh, b_ih, b_hh = g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0
        H = g.hidden_size
        h = torch.zeros(H)
        steps = []
        for t in range(x.shape[1]):
            gi = w_ih @ x[0, t] + b_ih
            gh = w_hh @ h + b_hh
            r = torch.sigmoid(gi[:H] + gh[:H])
            z = torch.sigmoid(gi[H:2 * H] + gh[H:2 * H])
            n = torch.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1 - z) * n + z * h
            steps.append({"h": h.numpy().copy(), "z": z.numpy().copy(), "r": r.numpy().copy()})
        logit = float(model.head(h[None]))
        ref = float(model(e))                         # nn.GRU's own answer, for the check
    return steps, logit, ref


def sigmoid(v):
    return float(1 / (1 + np.exp(-v)))


def cube_images(cube, big=False):
    s = 192 if big else 112
    return {"axial": images.b64(images.slice_png(cube, 0, size=s)),
            **({"coronal": images.b64(images.slice_png(cube, 1, size=s)),
                "sagittal": images.b64(images.slice_png(cube, 2, size=s))} if big else {})}


def side_of(x_mm, width_mm):
    """Image left = patient right (step 2 refuses other orientations)."""
    if x_mm is None or not width_mm:
        return None
    return "right" if x_mm < width_mm / 2 else "left"


LOBE_SIDE_NAME = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left", 6: "left"}


# ---------- the run -------------------------------------------------------------------------------

class Cancelled(Exception):
    pass


class Run:
    def __init__(self, pid, track, mode, locate, pace, cancel):
        self.pid, self.track_sel, self.mode, self.locate = int(pid), track, mode, locate
        self.pace, self.cancel = pace, cancel or threading.Event()
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-run-{pid}-{uuid.uuid4().hex[:4]}"
        self.t0 = time.time()

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()

    def node(self, nid, status, values=None, images_=None, vector=None, **extra):
        self.check()
        ev = {"type": "node", "id": nid, "status": status}
        if values is not None:
            ev["values"] = clean(values)
        if images_:
            ev["images"] = images_
        if vector is not None:
            ev["vector"] = [round(float(v), 5) for v in vector]
        ev.update(clean(extra))
        return ev

    def sleep(self):
        if self.pace:
            self.cancel.wait(self.pace)
            self.check()

    # ----- shared tail: encoders, embeddings, GRU, scores, outcome -----
    def finish_track(self, tk, t):
        """t: {"years": [...oldest first], "cubes": {yr: cube}, "label", "track_id", "lobe_code", "x", "width"}"""
        years = t["years"]
        emb, logits = {}, {}
        prev = None
        for yr in years:
            yield self.node(f"{tk}/enc:T{yr}", "running")
            e, logit, ms, cam = encode(t["cubes"][yr])
            emb[yr], logits[yr] = e, logit
            mid = PATCH // 2
            cam_png = images.b64(images.overlay_png(centre_crop(t["cubes"][yr])[mid], cam[mid], size=192, cross=True))
            yield self.node(f"{tk}/enc:T{yr}", "done", {"frozen": True, "ms": round(ms, 1)}, {"gradcam": cam_png})
            self.sleep()
            yield self.node(f"{tk}/emb:T{yr}", "running")
            change = float(np.linalg.norm(e - prev)) if prev is not None else None
            top = np.argsort(-e)[:10]
            vals = {"logit": logit, "score": sigmoid(logit), "change": change, "norm": float(np.linalg.norm(e)),
                    "top10": ", ".join(f"{i}:{e[i]:.2f}" for i in top)}
            if t.get("npz_score", {}).get(yr) is not None:
                vals["npz_score"] = t["npz_score"][yr]
            yield self.node(f"{tk}/emb:T{yr}", "done", vals,
                            {"strip": images.b64(images.strip_png(e, "sequential", cell=3, height=12))}, vector=e)
            prev = e
            self.sleep()

        k = min(3, len(years))
        window = years[-k:]
        setting = f"k{k}"
        model = tracker_model(setting)
        if model is None:
            yield {"type": "error", "node": f"{tk}/tracker", "message": f"models/tracker_{setting}.pt not found"}
            return
        steps, logit, ref = gru_steps(model, np.stack([emb[y] for y in window]))
        for yr, st in zip(window, steps):
            yield self.node(f"{tk}/gru:T{yr}", "running")
            self.sleep()
            yield self.node(f"{tk}/gru:T{yr}", "done",
                            {"z_mean": float(st["z"].mean()), "r_mean": float(st["r"].mean()),
                             "h_norm": float(np.linalg.norm(st["h"]))},
                            {"strip": images.b64(images.strip_png(st["h"], "diverging", cell=4, height=12))},
                            vector=st["h"], z=st["z"].round(4).tolist(), r=st["r"].round(4).tolist())
        newest = years[-1]
        s1 = sigmoid(logits[newest])
        yield self.node(f"{tk}/stage1", "running")
        self.sleep()
        yield self.node(f"{tk}/stage1", "done",
                        {"score": s1, "logit": logits[newest], "year": newest},
                        per_year=[{"yr": y, "score": sigmoid(logits[y])} for y in years])
        tr = sigmoid(logit)
        vals = {"score": tr, "logit": logit, "delta": tr - s1, "weights": f"tracker_{setting}.pt", "k": k,
                "plain": model.plain, "check_nn_gru": abs(ref - logit) < 1e-4}
        pred = paths.MODEL_DIR / f"stage2_pred_{setting}_val.csv"
        if t.get("track_id") and pred.exists():
            d = pd.read_csv(pred)
            d = d[d["track_id"] == t["track_id"]]
            if len(d):
                vals["pred_csv_score"] = sigmoid(d["tracker"].iloc[0])
                vals["pred_csv_stage1"] = sigmoid(d["stage1"].iloc[0])
        yield self.node(f"{tk}/tracker", "running")
        self.sleep()
        yield self.node(f"{tk}/tracker", "done", vals)
        yield self.outcome(tk, t)

    def outcome(self, tk, t):
        from .patient import outcome
        o = outcome(self.pid)
        reg = registry.row(self.pid) or {}
        tracked_lobe = t.get("lobe_code")
        tracked_side = LOBE_SIDE_NAME.get(tracked_lobe) if tracked_lobe else side_of(t.get("x"), t.get("width"))
        cl = o.get("lobe_codes") or []
        if not o["cancer"]:
            match = None
        elif tracked_lobe and cl:
            match = "lobe" if tracked_lobe in cl else ("side" if tracked_side in {LOBE_SIDE_NAME.get(c) for c in cl}
                                                       else "no")
        elif tracked_side and cl:
            match = "side" if tracked_side in {LOBE_SIDE_NAME.get(c) for c in cl} else "no"
        else:
            match = None
        last = max([y for y in reg.get("years", "").replace("T", "").split() if y], default=None, key=int)
        return self.node(f"{tk}/outcome", "done", {
            "cancer": o["cancer"], "dx_year": o.get("dx_year"), "days_after_last_screen": o.get("days_after_last_screen"),
            "cancer_lobes": ", ".join(o.get("lobes") or []) or None,
            "tracked_lobe": LOBE_LONG.get(tracked_lobe) if tracked_lobe else None, "tracked_side": tracked_side,
            "lobe_match": match, "split": reg.get("split"), "seen_in_training": reg.get("seen_in_training"),
            "histology": o.get("histology"), "stage": o.get("stage"), "track_label": t.get("label"),
            "last_screen": f"T{last}" if last is not None else None,
        }, details=o)

    # ----- cached -----
    def cached_tracks(self):
        tr = tracks_df()
        if tr is None:
            return []
        t = tr[tr["pid"] == self.pid]
        if t.empty:                       # no step 4a track: the caller falls back to live mode
            return []
        t = t[t["file"].map(lambda f: (paths.TRACK_DIR / f).exists()).astype(bool)]
        if t.empty:
            return []
        return [g.sort_values("study_yr") for _, g in t.groupby("track_id", sort=False)]

    def run_cached(self, groups):
        chosen = registry.chosen_series()
        chosen = chosen[chosen["pid"] == self.pid].set_index("study_yr")
        index = read_csv(paths.PATCH_DIR / "index.csv")
        rec = registry.records()
        rec = rec[rec["pid"] == self.pid]
        emb = embeddings()
        npz = dict(zip(emb["files"], emb["score"])) if emb is not None else {}
        prsn_lobes = cancer_lobes(registry.table("prsn").set_index("pid").loc[self.pid].to_dict()) \
            if self.pid in set(registry.table("prsn")["pid"]) else []

        plan_tracks, tdata = [], []
        for i, g in enumerate(groups):
            a = g.iloc[-1]
            anchor_patch = None
            if index is not None:
                m = index[(index["pid"] == self.pid) & (index["study_yr"] == a["study_yr"]) & (index["z"] == a["z"])
                          & (index["y"] == a["y"]) & (index["x"] == a["x"])]
                anchor_patch = m.iloc[0].to_dict() if len(m) else None
            size = anchor_patch["size_mm"] if anchor_patch else None
            lobe = None
            if int(a["label"]) == 0 and size:
                r = rec[rec["study_yr"] == a["study_yr"]]
                if len(r):
                    lobe = int(r.iloc[(r["sct_long_dia"] - size).abs().argsort().iloc[0]]["sct_epi_loc"])
            elif int(a["label"]) == 1 and len(prsn_lobes) == 1:
                lobe = None    # boxes carry no lobe; the outcome compares sides
            width = None
            yr = int(a["study_yr"])
            if yr in chosen.index:
                c = chosen.loc[yr]
                width = float(c["Columns"] * c["PixelSpacing_row_mm"]) if pd.notna(c["Columns"]) else None
            plan_tracks.append({"id": f"t{i}", "track_id": a["track_id"], "lobe": LOBE.get(lobe) if lobe else None,
                                "size_mm": size, "label": int(a["label"]),
                                "screenings": [int(y) for y in g["study_yr"]],
                                "source": "box" if int(a["label"]) == 1 else "record"})
            tdata.append({"g": g, "lobe_code": lobe, "x": float(a["x"]), "width": width, "size": size,
                          "anchor_patch": anchor_patch})

        sel = self._select(plan_tracks)
        all_years = sorted({y for p in plan_tracks for y in p["screenings"]})
        yield {"type": "plan", "screenings": all_years, "anchor_year": max(plan_tracks[sel]["screenings"]),
               "tracks": plan_tracks, "selected": f"t{sel}"}
        if self.locate == "records" and any(p["label"] == 1 for p in plan_tracks):
            yield {"type": "notice", "message": "Cached cancer tracks were located from the Sybil boxes (step 2). "
                                                 "Use live mode to locate them from the trial records."}

        order = [sel] + [i for i in range(len(groups)) if i != sel]
        for i in order:
            tk, d = f"t{i}", tdata[i]
            g = d["g"]
            years = [int(y) for y in g["study_yr"]]
            cubes = {}
            for j, r in enumerate(reversed(list(g.itertuples()))):      # anchor first, then walk back
                yr = int(r.study_yr)
                yield self.node(f"{tk}/scan:T{yr}", "running")
                c = chosen.loc[yr] if yr in chosen.index else None
                self.sleep()
                yield self.node(f"{tk}/scan:T{yr}", "done", None if c is None else {
                    "series": "…" + str(c["SeriesInstanceUID"])[-10:], "uid": c["SeriesInstanceUID"],
                    "slices": c["instanceCount"], "thickness_mm": c["SliceThickness"], "kernel": c["ConvolutionKernel"],
                    "manufacturer": c["Manufacturer"], "model": c["ManufacturerModelName"], "mb": c["series_size_MB"],
                    "cached": True})
                if j == 0:
                    ap = d["anchor_patch"] or {}
                    rr = rec[rec["study_yr"] == yr]
                    yield self.node(f"{tk}/anchor", "done", {
                        "source": "Sybil box (step 2)" if int(r.label) == 1 else "trial record + blob finder (step 2)",
                        "lobe": LOBE_LONG.get(d["lobe_code"]) if d["lobe_code"] else None,
                        "recorded_size_mm": float(rr.iloc[(rr["sct_long_dia"] - d["size"]).abs().argsort().iloc[0]][
                            "sct_long_dia"]) if int(r.label) == 0 and d["size"] and len(rr) else None,
                        "blob_size_mm": ap.get("size_mm"), "z": int(r.z), "y": int(r.y), "x": int(r.x),
                        "kind": ap.get("kind"), "patch": ap.get("file")})
                else:
                    newer = years[years.index(yr) + 1]
                    eid = f"{tk}/walk:T{newer}->T{yr}"
                    yield self.node(eid, "running")
                    self.sleep()
                    yield self.node(eid, "done", {"match": r.match, "edge": str(r.edge) == "True",
                                                  "snapped": r.source == "known", "source": r.source,
                                                  "nearest_mm": r.nearest_mm, "lung_shift_mm": None})
                yield self.node(f"{tk}/cube:T{yr}", "running")
                cube = np.load(paths.TRACK_DIR / r.file)
                cubes[yr] = cube
                self.sleep()
                yield self.node(f"{tk}/cube:T{yr}", "done",
                                {"z": int(r.z), "y": int(r.y), "x": int(r.x), "file": r.file,
                                 "hu_centre": float(cube[34:38, 34:38, 34:38].mean())},
                                cube_images(cube, big=True))
            yield from self.finish_track(tk, {
                "years": years, "cubes": cubes, "label": int(g["label"].iloc[0]), "track_id": g["track_id"].iloc[0],
                "lobe_code": d["lobe_code"], "x": d["x"], "width": d["width"],
                "npz_score": {int(r.study_yr): float(npz[r.file]) for r in g.itertuples() if r.file in npz}})

    def _select(self, plan_tracks):
        if self.track_sel is None:
            return 0
        for i, p in enumerate(plan_tracks):
            if self.track_sel in (p["id"], p.get("track_id"), str(i)):
                return i
        return 0

    # ----- live -----
    def run_live(self):
        from scipy import ndimage

        import step4_sequences as s4
        from config import SNAP_MM
        from step2_patches import LOBE_SIDE, cancer_centres

        from .jobs import RUNNER
        if RUNNER.download_running():
            yield {"type": "error", "message": "The data lane is running a download job; live mode would compete "
                                               "for tmp_dicom and bandwidth. Stop it or use cached mode."}
            return
        if not _live_lock.acquire(blocking=False):
            yield {"type": "error", "message": "Another live run is in progress (one scan on disk at a time)."}
            return
        try:
            yield from self._live(ndimage, s4, SNAP_MM, LOBE_SIDE, cancer_centres)
        finally:
            _live_lock.release()

    def _locate(self, yr, vol, lungs, info, uid, find_nodule, LOBE_SIDE, cancer_centres, ndimage, rec, want_stages):
        """Known lesions in one screening: [(centre, size, lobe_code, extra)]."""
        out = []
        if self.locate == "boxes":
            boxes = annotations().get(uid)
            if boxes:
                for centre, size in cancer_centres(boxes, info):
                    out.append((np.array(centre), float(size), None, {"source": "Sybil box"}))
            return out
        midline = int(ndimage.center_of_mass(lungs)[2])
        for r in rec[rec["study_yr"] == yr].itertuples():
            z = info["number_to_z"].get(int(r.sct_slice_num))
            if z is None:
                continue
            side = LOBE_SIDE.get(r.sct_epi_loc, "any")
            zmm = round(z * info["spacing"][0])
            c = find_nodule(vol, lungs, midline, zmm, side, r.sct_long_dia)
            if c is None:
                continue
            extra = {"source": "trial record + blob finder", "slice": int(r.sct_slice_num),
                     "recorded_size_mm": float(r.sct_long_dia), "record_lobe": LOBE_LONG.get(int(r.sct_epi_loc))
                     if pd.notna(r.sct_epi_loc) else None}
            if want_stages:
                extra["stages"] = blob_stages(vol, lungs, midline, zmm, side, r.sct_long_dia, c)
                extra["blob_size_mm"] = extra["stages"].pop("size")
            out.append((np.array(c), float(r.sct_long_dia),
                        int(r.sct_epi_loc) if pd.notna(r.sct_epi_loc) else None, extra))
        return out

    def _live(self, ndimage, s4, SNAP_MM, LOBE_SIDE, cancer_centres):
        from step2_patches import find_nodule
        reg = registry.row(self.pid) or {}
        chosen = registry.chosen_series()
        chosen = chosen[chosen["pid"] == self.pid].set_index("study_yr")
        rec = registry.records()
        rec = rec[rec["pid"] == self.pid]
        sybil = registry.table("sybil")
        sy = sybil[(sybil["pid"] == self.pid) & sybil["SeriesInstanceUID"].notna()]
        if self.locate == "boxes":
            box_uid = {int(r.study_yr): r.SeriesInstanceUID for r in sy.itertuples()}
            loc_years = sorted(box_uid)
        else:
            box_uid = {}
            loc_years = sorted(set(int(y) for y in rec["study_yr"]))
        loc_years = [y for y in loc_years if y in chosen.index or y in box_uid]
        if not loc_years:
            yield {"type": "error", "message": f"No screening with {'a Sybil box' if self.locate == 'boxes' else 'a valid trial record'} "
                                               "and a usable series."}
            return
        anchor = max(loc_years)
        years = sorted(y for y in set(chosen.index) | set(box_uid) if y <= anchor)
        uid_of = {y: box_uid.get(y, chosen.loc[y]["SeriesInstanceUID"] if y in chosen.index else None) for y in years}

        used = disk_used_gb()
        series = registry.table("series").set_index("SeriesInstanceUID")
        biggest = max(float(series.loc[u]["series_size_MB"]) if u in series.index else 0 for u in uid_of.values())
        if used + biggest / 1000 > paths.MAX_GB:
            yield {"type": "error", "message": f"Disk budget: {used:.1f} GB used, one more scan would pass {paths.MAX_GB} GB."}
            return

        if s4.client is None:
            s4.start_worker()

        def meta(yr, info, seconds, vol_shape):
            u = uid_of[yr]
            sr = series.loc[u] if u in series.index else None
            if isinstance(sr, pd.DataFrame):
                sr = sr.iloc[0]
            return {"series": "…" + u[-10:], "uid": u, "slices": int(sr["instanceCount"]) if sr is not None else None,
                    "thickness_mm": float(sr["SliceThickness"]) if sr is not None and pd.notna(sr["SliceThickness"]) else None,
                    "kernel": sr["ConvolutionKernel"] if sr is not None else None,
                    "manufacturer": sr["Manufacturer"] if sr is not None else None,
                    "model": sr["ManufacturerModelName"] if sr is not None else None,
                    "mb": float(sr["series_size_MB"]) if sr is not None else None, "seconds": round(seconds, 1),
                    "spacing": ", ".join(f"{s:.2f}" for s in info["spacing"]), "volume_mm": " × ".join(map(str, vol_shape)),
                    "dicom_deleted": not (paths.TMP_DIR / "step4" / u).exists()}

        # 1. anchor scan: load, locate, plan
        yield {"type": "notice", "message": f"Live: {len(years)} screening(s) up to the anchor T{anchor}, "
                                            f"lesions from {'Sybil boxes' if self.locate == 'boxes' else 'trial records'}."}
        tk0 = "t0"      # provisional plan: one track until the anchor's lesions are located
        yield {"type": "plan", "screenings": years, "anchor_year": anchor, "selected": tk0, "provisional": True,
               "tracks": [{"id": tk0, "track_id": None, "lobe": None, "size_mm": None, "label": None,
                           "screenings": years, "source": self.locate}]}
        yield self.node(f"{tk0}/scan:T{anchor}", "running")
        t0 = time.time()
        try:
            vol, lungs, info = s4.load_scan(uid_of[anchor])
        except Exception as e:
            yield {"type": "error", "node": f"{tk0}/scan:T{anchor}", "message": f"T{anchor}: {e}"}
            return
        anchor_meta = meta(anchor, info, time.time() - t0, vol.shape)
        known = self._locate(anchor, vol, lungs, info, uid_of[anchor], find_nodule, LOBE_SIDE, cancer_centres,
                             ndimage, rec, True)
        if not known:
            yield self.node(f"{tk0}/scan:T{anchor}", "done", anchor_meta)
            yield {"type": "error", "node": f"{tk0}/anchor",
                   "message": f"No lesion located at T{anchor} ({'no boxes on this series' if self.locate == 'boxes' else 'the blob finder found no blob for the records'})."}
            return
        width = vol.shape[2]
        tracks = [{"points": {anchor: {"pos": c, "source": "known"}}, "size": size, "lobe_code": lobe,
                   "extra": extra} for c, size, lobe, extra in known]
        plan_tracks = [{"id": f"t{i}", "track_id": None, "lobe": LOBE.get(t["lobe_code"]) if t["lobe_code"] else None,
                        "size_mm": t["size"], "label": None, "screenings": years, "source": t["extra"]["source"]}
                       for i, t in enumerate(tracks)]
        sel = self._select(plan_tracks)
        yield {"type": "plan", "screenings": years, "anchor_year": anchor, "tracks": plan_tracks, "selected": f"t{sel}"}
        for i, t in enumerate(tracks):
            tk = f"t{i}"
            yield self.node(f"{tk}/scan:T{anchor}", "done", anchor_meta)
            ex = dict(t["extra"])
            stages = ex.pop("stages", None)
            c = t["points"][anchor]["pos"]
            yield self.node(f"{tk}/anchor", "done", {
                **ex, "lobe": LOBE_LONG.get(t["lobe_code"]) if t["lobe_code"] else None,
                "z": int(round(c[0])), "y": int(round(c[1])), "x": int(round(c[2])), "size_mm": t["size"]},
                stages)
            cube = s4.cut(vol, c, STORE)
            t["cubes"] = {anchor: cube}
            yield self.node(f"{tk}/cube:T{anchor}", "done",
                            {"z": int(round(c[0])), "y": int(round(c[1])), "x": int(round(c[2])),
                             "hu_centre": float(cube[34:38, 34:38, 34:38].mean())}, cube_images(cube, big=True))
        newer = (anchor, vol, np.array(ndimage.center_of_mass(lungs)))
        del lungs

        # 2. walk back, newest to oldest
        for yr in reversed(years[:-1]):
            for i in range(len(tracks)):
                yield self.node(f"t{i}/scan:T{yr}", "running")
            t0 = time.time()
            try:
                vol, lungs, info = s4.load_scan(uid_of[yr])
            except Exception as e:
                for i in range(len(tracks)):
                    yield self.node(f"t{i}/scan:T{yr}", "failed", {"error": str(e)})
                yield {"type": "error", "node": f"t0/scan:T{yr}", "message": f"T{yr}: {e} (matched across it)"}
                continue
            m = meta(yr, info, time.time() - t0, vol.shape)
            centre = np.array(ndimage.center_of_mass(lungs))
            known = self._locate(yr, vol, lungs, info, uid_of[yr], find_nodule, LOBE_SIDE, cancer_centres,
                                 ndimage, rec, False)
            n_yr, n_vol, n_centre = newer
            shift = centre - n_centre
            for i, t in enumerate(tracks):
                tk = f"t{i}"
                yield self.node(f"{tk}/scan:T{yr}", "done", m)
                eid = f"{tk}/walk:T{n_yr}->T{yr}"
                if n_yr not in t["points"]:
                    continue
                yield self.node(eid, "running")
                p = t["points"][n_yr]["pos"]
                pos, score, edge = s4.match(n_vol, vol, p, shift)
                dist = [float(np.linalg.norm(pos - k[0])) for k in known]
                nearest = min(dist) if dist else None
                snapped = bool(dist) and nearest <= SNAP_MM
                pre = pos.copy()
                if snapped:
                    pos = known[int(np.argmin(dist))][0]
                t["points"][yr] = {"pos": pos, "source": "known" if snapped else "aligned"}
                tmpl = s4.cut(n_vol, p, 48)
                found = s4.cut(vol, pre, 48)
                yield self.node(eid, "done", {
                    "lung_shift_mm": float(np.linalg.norm(shift)), "match": score, "edge": edge, "snapped": snapped,
                    "source": "known" if snapped else "aligned", "nearest_mm": nearest,
                    "snap_distance_mm": nearest if snapped else None, "known_lesions": len(known)},
                    {"template": images.b64(images.slice_png(tmpl, 0, size=144)),
                     "match": images.b64(images.slice_png(found, 0, size=144))})
                cube = s4.cut(vol, pos, STORE)
                t["cubes"][yr] = cube
                yield self.node(f"{tk}/cube:T{yr}", "done",
                                {"z": int(round(pos[0])), "y": int(round(pos[1])), "x": int(round(pos[2])),
                                 "hu_centre": float(cube[34:38, 34:38, 34:38].mean())}, cube_images(cube, big=True))
            newer = (yr, vol, centre)
            del lungs
        del newer, vol

        # 3. encoders, GRU, scores, outcome: selected track first
        for i in [sel] + [j for j in range(len(tracks)) if j != sel]:
            t = tracks[i]
            ys = sorted(t["cubes"])
            yield from self.finish_track(f"t{i}", {"years": ys, "cubes": t["cubes"], "label": None,
                                                   "lobe_code": t["lobe_code"], "x": float(t["points"][anchor]["pos"][2]),
                                                   "width": width})

    def events(self):
        yield {"type": "started", "run_id": self.id, "pid": self.pid, "mode": self.mode, "locate": self.locate}
        reg = registry.row(self.pid)
        if reg is None:
            yield {"type": "error", "message": f"pid {self.pid} is not an NLST CT patient"}
            yield {"type": "finished", "seconds": round(time.time() - self.t0, 1)}
            return
        yield {"type": "patient", "registry": reg}
        try:
            if self.mode == "cached":
                groups = self.cached_tracks()
                if groups:
                    yield from self.run_cached(groups)
                else:
                    yield {"type": "notice", "message": "No cached track for this patient: switching to live mode."}
                    self.mode = "live"
                    yield from self.run_live()
            else:
                yield from self.run_live()
        except Cancelled:
            yield {"type": "notice", "message": "Stopped."}
        except Exception as e:     # report, don't crash the stream
            import traceback
            traceback.print_exc()
            yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        yield {"type": "finished", "seconds": round(time.time() - self.t0, 1)}


def blob_stages(vol, lungs, midline, z, side, diameter, centre, window=15):
    """The blob finder's stages on the slice through the found centre (for the anchor inspector)."""
    from scipy import ndimage

    from step2_patches import ball
    z0, z1 = max(0, z - window), min(len(vol), z + window + 1)
    near = ndimage.binary_dilation(lungs[z0:z1], iterations=2)
    side_mask = near.copy()
    if side == "right":
        side_mask[:, :, midline:] = False
    if side == "left":
        side_mask[:, :, :midline] = False
    solid = (vol[z0:z1] > -400) & side_mask
    opened = ndimage.binary_opening(solid, structure=ball(max(1, round(diameter / 4))))
    k = int(round(centre[0])) - z0
    k = min(max(k, 0), len(solid) - 1)
    labels, _ = ndimage.label(opened)
    lab = labels[tuple(np.clip(np.round(np.array(centre) - [z0, 0, 0]).astype(int), 0, np.array(labels.shape) - 1))]
    size = None
    if lab:
        box = ndimage.find_objects((labels == lab).astype(np.int32))[0]
        size = max(s.stop - s.start for s in box)
    return {"slice": images.b64(images.slice_png(vol[z0 + k][None], 0, size=120, cross=False)),
            "lung_side": images.b64(images.mask_png(side_mask[k])),
            "solid": images.b64(images.mask_png(solid[k])),
            "opened": images.b64(images.mask_png(opened[k])), "size": size}


def run_patient(pid, track=None, mode="cached", locate="records", pace=None, cancel=None):
    if pace is None:
        pace = 0.12 if mode == "cached" else 0.0
    return Run(pid, track, mode, locate, pace, cancel).events()
