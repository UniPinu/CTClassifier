"""Step 6 (FUTURE.md): the cohort rules and the fixed-sensitivity threshold, on tiny synthetic tables."""
import numpy as np
import pandas as pd

from step5_movers import at_sens, threshold
from step6_cohort import CONTROL_MARGIN, anchors


def tables():
    prsn = pd.DataFrame([
        # case: diagnosed at day 1000; screenings at 0, 365, 730; cancer in the right upper lobe
        {"pid": 1, "scr_days0": 0, "scr_days1": 365, "scr_days2": 730, "candx_days": 1000, "canc_free_days": np.nan,
         "can_scr": 4, "locrup": 1},
        # case diagnosed at day 500: T2 (day 730) is after the diagnosis and must not be the anchor
        {"pid": 2, "scr_days0": 0, "scr_days1": 365, "scr_days2": 730, "candx_days": 500, "canc_free_days": np.nan,
         "can_scr": 1, "locrup": 1},
        # control, followed long enough after T2
        {"pid": 3, "scr_days0": 0, "scr_days1": 365, "scr_days2": 730, "candx_days": np.nan,
         "canc_free_days": 730 + CONTROL_MARGIN, "can_scr": 0, "locrup": 0},
        # control, follow-up too short after T2 but long enough after T1
        {"pid": 4, "scr_days0": 0, "scr_days1": 365, "scr_days2": 730, "candx_days": np.nan,
         "canc_free_days": 365 + CONTROL_MARGIN, "can_scr": 0, "locrup": 0},
    ])
    rec = pd.DataFrame([
        {"pid": 1, "study_yr": 2, "sct_slice_num": 50, "sct_epi_loc": 1, "sct_long_dia": 9.0},   # right upper: counts
        {"pid": 1, "study_yr": 2, "sct_slice_num": 80, "sct_epi_loc": 4, "sct_long_dia": 15.0},  # other lobe: ignored
        {"pid": 2, "study_yr": 2, "sct_slice_num": 50, "sct_epi_loc": 1, "sct_long_dia": 7.0},
        {"pid": 2, "study_yr": 1, "sct_slice_num": 40, "sct_epi_loc": 1, "sct_long_dia": 6.0},
        {"pid": 3, "study_yr": 2, "sct_slice_num": 60, "sct_epi_loc": 3, "sct_long_dia": 5.0},
        {"pid": 4, "study_yr": 2, "sct_slice_num": 60, "sct_epi_loc": 3, "sct_long_dia": 5.0},
        {"pid": 4, "study_yr": 1, "sct_slice_num": 61, "sct_epi_loc": 3, "sct_long_dia": 4.5},
    ])
    thinnest = pd.DataFrame([{"pid": p, "study_yr": y, "SeriesInstanceUID": f"{p}.{y}", "series_size_MB": 100}
                             for p in (1, 2, 3, 4) for y in (0, 1, 2)])
    return prsn, rec, thinnest


def test_case_anchor_rules():
    prsn, rec, th = tables()
    c = anchors(prsn[prsn.pid.isin([1, 2])], rec, th, 1).set_index("pid")
    assert c.loc[1, "anchor_yr"] == 2 and c.loc[1, "long_dia"] == 9.0     # same lobe, not the bigger other-lobe one
    assert c.loc[1, "days_to_dx"] == 1000 - 730
    assert c.loc[2, "anchor_yr"] == 1                                     # T2 is after the diagnosis


def test_control_margin():
    prsn, rec, th = tables()
    c = anchors(prsn[prsn.pid.isin([3, 4])], rec, th, 0).set_index("pid")
    assert c.loc[3, "anchor_yr"] == 2
    assert c.loc[4, "anchor_yr"] == 1                                     # T2 lacks the follow-up margin


def test_needs_an_earlier_scan():
    prsn, rec, th = tables()
    th = th[~((th.pid == 1) & (th.study_yr < 2))]                         # only T2 usable: no history
    assert anchors(prsn[prsn.pid == 1], rec, th, 1).empty


def test_threshold_keeps_95_percent():
    y = np.array([1] * 20 + [0] * 10)
    s = np.concatenate([np.linspace(0.5, 1, 20), np.linspace(0, 0.6, 10)])
    t = threshold(y, s)
    assert (s[y == 1] >= t).sum() == 19                                   # ceil(0.95 * 20) = 19
    r = at_sens(y, s)
    assert r["cancers_kept"] == 19 and r["benign_rejected"] == int((s[y == 0] < t).sum())
