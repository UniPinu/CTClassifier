"""Everything the patient page shows, assembled from the cached tables and the pipeline outputs."""
import numpy as np
import pandas as pd

from . import paths, registry
from .registry import clean, read_csv

LOBE = {1: "RUL", 2: "RML", 3: "RLL", 4: "LUL", 5: "lingula", 6: "LLL", 8: "other"}
LOBE_LONG = {1: "right upper", 2: "right middle", 3: "right lower", 4: "left upper", 5: "lingula",
             6: "left lower", 8: "other"}
MARGINS = {1: "spiculated", 2: "smooth", 3: "poorly defined", 9: "unknown"}
ATTENUATION = {1: "soft tissue", 2: "ground glass", 3: "mixed", 4: "fluid / water", 6: "fat", 7: "other",
               9: "unknown"}
YES_NO = {1: "no", 2: "yes", 9: "unknown"}
TOPOG = {"C34.0": "main bronchus", "C34.1": "upper lobe", "C34.2": "middle lobe", "C34.3": "lower lobe",
         "C34.8": "overlapping lesion", "C34.9": "lung, NOS", "C38.3": "mediastinum"}
HISTOLOGY = {8140: "adenocarcinoma", 8070: "squamous cell carcinoma", 8041: "small cell carcinoma",
             8046: "non-small cell carcinoma", 8250: "bronchioloalveolar carcinoma", 8012: "large cell carcinoma",
             8010: "carcinoma, NOS", 8013: "large cell neuroendocrine carcinoma", 8560: "adenosquamous carcinoma",
             8071: "squamous cell carcinoma, keratinising", 8252: "BAC, non-mucinous", 8253: "BAC, mucinous",
             8254: "BAC, mixed", 8255: "adenocarcinoma, mixed subtypes", 8480: "mucinous adenocarcinoma",
             8550: "acinar adenocarcinoma", 8260: "papillary adenocarcinoma", 8240: "carcinoid",
             8072: "squamous cell carcinoma, large cell", 8000: "neoplasm, NOS", 8020: "undifferentiated carcinoma",
             8042: "oat cell carcinoma", 8045: "combined small cell carcinoma", 8230: "solid adenocarcinoma"}
STAGE = {110: "IA", 120: "IB", 210: "IIA", 220: "IIB", 310: "IIIA", 320: "IIIB", 400: "IV", 888: "not applicable",
         900: "unknown", 994: "carcinoid, unstaged", 999: "unknown"}
# lobe flags in nlst_prsn -> the lobe codes used in nlst_ctab
PRSN_LOBES = {"locrup": 1, "locrmid": 2, "locrlow": 3, "loclup": 4, "loclin": 5, "locllow": 6}


def word(mapping, v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    try:
        return mapping.get(int(float(v)), str(v))
    except (TypeError, ValueError):
        return mapping.get(v, str(v))


def cancer_lobes(prsn_row) -> list[int]:
    return [code for col, code in PRSN_LOBES.items() if prsn_row is not None and prsn_row.get(col) == 1]


def outcome(pid: int) -> dict:
    prsn = registry.table("prsn")
    p = prsn[prsn["pid"] == pid]
    p = p.iloc[0].to_dict() if len(p) else None
    canc = registry.table("canc")
    c = canc[canc["pid"] == pid].sort_values("lc_order") if len(canc) else canc
    first = c.iloc[0].to_dict() if len(c) else {}
    scr_days = [p.get(f"scr_days{k}") for k in range(3)] if p else []
    last_scr = max([d for d in scr_days if d is not None and not pd.isna(d)], default=None)
    cancer = bool(p and (p.get("can_scr") or 0) > 0)
    dx_days = p.get("candx_days") if p else None
    lobes = cancer_lobes(p)
    return clean({
        "cancer": cancer,
        "can_scr": p.get("can_scr") if p else None,
        "dx_year": p.get("cancyr") if p else None,
        "dx_days": dx_days,
        "days_after_last_screen": (dx_days - last_scr) if cancer and dx_days is not None and last_scr is not None
        and not pd.isna(dx_days) else None,
        "scr_days": scr_days,
        "lobes": [LOBE_LONG[c] for c in lobes],
        "lobe_codes": lobes,
        "topography": word(TOPOG, first.get("lc_topog")) if first else None,
        "histology": word(HISTOLOGY, first.get("de_type") if first else (p or {}).get("de_type")),
        "stage": word(STAGE, first.get("de_stag") if first else (p or {}).get("de_stag")),
        "lesion_size": first.get("lesionsize") if first else None,
        "canc_free_days": p.get("canc_free_days") if p else None,
        "age": p.get("age") if p else None,
        "gender": {1: "male", 2: "female"}.get(int(p["gender"])) if p and p.get("gender") is not None
        and not pd.isna(p.get("gender")) else None,
        "n_cancers": len(c),
        "cancers": [{k: v for k, v in r.items() if k in ("study_yr", "candx_days", "lc_topog", "de_type",
                                                      "de_stag", "lesionsize", "lc_order")}
                    for r in c.to_dict("records")],
    })


def nodules(pid: int) -> list[dict]:
    ctab = registry.table("ctab")
    rec = registry.records(ctab[ctab["pid"] == pid])
    ctabc = registry.table("ctabc")
    comp = ctabc[ctabc["pid"] == pid][["study_yr", "sct_ab_num", "sct_ab_preexist", "sct_ab_gwth", "sct_ab_attn",
                                       "visible_days"]]
    rec = rec.merge(comp, on=["study_yr", "sct_ab_num"], how="left").sort_values(["study_yr", "sct_ab_num"])
    out = []
    for r in rec.to_dict("records"):
        out.append(clean({
            "study_yr": r["study_yr"], "num": r["sct_ab_num"], "slice": r["sct_slice_num"],
            "lobe": word(LOBE, r["sct_epi_loc"]), "lobe_code": r["sct_epi_loc"],
            "long_mm": r["sct_long_dia"], "perp_mm": r["sct_perp_dia"],
            "margins": word(MARGINS, r["sct_margins"]), "density": word(ATTENUATION, r["sct_pre_att"]),
            "preexisting": word(YES_NO, r.get("sct_ab_preexist")), "growth": word(YES_NO, r.get("sct_ab_gwth")),
            "density_change": word(YES_NO, r.get("sct_ab_attn")), "visible_days": r.get("visible_days"),
            "found_after_comparison": r.get("sct_found_after_comp") == 1,
        }))
    return out


def timeline(pid: int) -> list[dict]:
    series = registry.table("series")
    s = series[series["pid"] == pid]
    chosen = registry.chosen_series()
    chosen = chosen[chosen["pid"] == pid].set_index("study_yr")
    sybil = registry.table("sybil")
    sy = sybil[sybil["pid"] == pid]
    rec = registry.records(registry.table("ctab"))
    rec = rec[rec["pid"] == pid]
    out = []
    for yr in sorted(set(int(v) for v in s["study_yr"])):
        ss = s[s["study_yr"] == yr]
        c = chosen.loc[yr] if yr in chosen.index else None
        b = sy[sy["study_yr"] == yr]
        out.append(clean({
            "study_yr": yr,
            "n_series": int(len(ss)), "n_usable": int(ss["usable"].sum()),
            "series": None if c is None else {
                "uid": c["SeriesInstanceUID"], "thickness": c["SliceThickness"], "slices": c["instanceCount"],
                "size_mb": c["series_size_MB"], "kernel": c["ConvolutionKernel"], "manufacturer": c["Manufacturer"],
                "model": c["ManufacturerModelName"], "pixel_mm": c["PixelSpacing_row_mm"],
            },
            "n_records": int((rec["study_yr"] == yr).sum()),
            "box": bool(len(b)),
            "box_slices": int(b["n_slices"].fillna(0).sum()) if len(b) else 0,
            "box_count": int(b["n_boxes"].fillna(0).sum()) if len(b) else 0,
        }))
    return out


def boxes(pid: int) -> list[dict]:
    """Per screening: annotated slices and lesions (grouped like step2_patches.cancer_centres)."""
    sybil = registry.table("sybil")
    sy = sybil[(sybil["pid"] == pid) & sybil["SeriesInstanceUID"].notna()]
    if sy.empty or not paths.ANNOTATIONS.exists():
        return [clean({"study_yr": r["study_yr"], "n_slices": None, "lesions": []}) for r in sy.to_dict("records")]
    from .engine import annotations
    ann = annotations()
    out = []
    for r in sy.to_dict("records"):
        slices = ann.get(r["SeriesInstanceUID"], {})
        boxes = [b for bs in slices.values() for b in bs]
        ext = max((max(b["width"], b["height"]) for b in boxes), default=0)
        out.append(clean({"study_yr": r["study_yr"], "series": r["SeriesInstanceUID"],
                          "n_slices": sum(1 for b in slices.values() if b), "n_boxes": len(boxes),
                          "max_extent_frac": ext}))
    return out


def patches(pid: int) -> list[dict]:
    index = read_csv(paths.PATCH_DIR / "index.csv")
    if index is None:
        return []
    p = index[index["pid"] == pid].copy()
    preds = read_csv(paths.MODEL_DIR / "stage1_val_predictions.csv")
    if preds is not None and len(p):
        p = p.merge(preds[["file", "score"]], on="file", how="left")
        p["score"] = 1 / (1 + np.exp(-p["score"]))
    out = []
    for r in p.sort_values(["study_yr", "kind"]).to_dict("records"):
        r["exists"] = (paths.PATCH_DIR / r["file"]).exists()
        out.append(clean({k: r.get(k) for k in ("file", "study_yr", "kind", "label", "size_mm", "z", "y", "x",
                                                  "split", "score", "exists")}))
    return out


def tracks(pid: int) -> list[dict]:
    t = read_csv(paths.TRACK_DIR / "tracks.csv")
    if t is None:
        return []
    t = t[t["pid"] == pid]
    scores = {}
    emb = paths.TRACK_DIR / "embeddings.npz"
    if emb.exists() and len(t):
        from .engine import embeddings
        e = embeddings()
        if e is not None:
            scores = {f: float(s) for f, s in zip(e["files"], e["score"]) if f in set(t["file"])}
    trk = {}
    for setting in registry.PRED_ORDER:
        f = paths.MODEL_DIR / f"stage2_pred_{setting}_val.csv"
        if f.exists():
            d = pd.read_csv(f)
            for r in d[d["pid"] == pid].to_dict("records"):
                trk.setdefault(r["track_id"], {})[setting] = float(1 / (1 + np.exp(-r["tracker"])))
    out = []
    for tid, g in t.groupby("track_id", sort=False):
        g = g.sort_values("study_yr")
        out.append(clean({
            "track_id": tid, "label": g["label"].iloc[0], "anchor_yr": g["anchor_yr"].iloc[0],
            "split": g["split"].iloc[0],
            "cubes": [{"study_yr": r["study_yr"], "source": r["source"], "match": r["match"],
                       "edge": str(r["edge"]) == "True", "nearest_mm": r["nearest_mm"], "file": r["file"],
                       "z": r["z"], "y": r["y"], "x": r["x"], "exists": (paths.TRACK_DIR / r["file"]).exists(),
                       "score": scores.get(r["file"])} for r in g.to_dict("records")],
            "tracker": trk.get(tid, {}),
        }))
    return out


def previews(pid: int) -> list[str]:
    return sorted(f.name for f in paths.PREVIEWS.glob(f"{pid}_T*.png"))


def detail(pid: int) -> dict | None:
    row = registry.row(pid)
    if row is None:
        return None
    return {"registry": row, "outcome": outcome(pid), "timeline": timeline(pid), "nodules": nodules(pid),
            "boxes": boxes(pid), "patches": patches(pid), "tracks": tracks(pid), "previews": previews(pid)}
