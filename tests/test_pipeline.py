"""Code-level tests of TESTING.md section 12: fast, no GPU, no downloads.

Run: python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest
import torch

from conftest import ROOT, need
from step3_evaluate import bootstrap_samples, delong, sens_at_spec, spec_at_sens
from step3_model import PatchCNN, PatchDataset
from step4_tracker import Tracker, make_windows
from step5_ablation import MLP, MLPDiff, matched_width, n_weights, view


# ---------- windows ---------------------------------------------------------------------------

def test_windows_have_exactly_k_screenings_oldest_first(toy_tracks):
    t = toy_tracks
    info, rows = make_windows(t, k=2, early=False)
    assert rows.shape == (2, 2)
    assert (t.loc[rows[:, 0], "study_yr"].values < t.loc[rows[:, 1], "study_yr"].values).all()
    info3, rows3 = make_windows(t, k=3, early=False)
    assert rows3.shape == (1, 3) and list(info3["track_id"]) == ["a"]
    assert list(t.loc[rows3[0], "study_yr"]) == [0, 1, 2]


def test_early_windows_never_contain_the_anchor(toy_tracks):
    t = toy_tracks
    info, rows = make_windows(t, k=2, early=True)
    assert list(info["track_id"]) == ["a"]                  # "b" is too short once T2 is dropped
    assert (t.loc[rows.ravel(), "study_yr"] < t.loc[rows.ravel(), "anchor_yr"]).all()
    assert (info["newest_yr"] < info["anchor_yr"]).all()


# ---------- models ----------------------------------------------------------------------------

def test_weight_counts():
    assert n_weights(PatchCNN()) == 291_345
    assert n_weights(Tracker(plain=False)) == 61_889
    assert n_weights(Tracker(plain=True)) == 37_313
    for target in (61_889, 37_313):
        for d_in in (128, 256, 384):
            mlp = MLP(d_in, matched_width(d_in, target))
            assert abs(n_weights(mlp) - target) / target < 0.01
    assert n_weights(MLP(128, 0)) == 129                     # linear_new = Stage 1's head size
    diff = MLPDiff(matched_width(256, 61_889))
    assert abs(n_weights(diff) - 61_889) / 61_889 < 0.01


def test_mlp_diff_input():
    torch.manual_seed(0)
    m = MLPDiff(4).eval()
    e = torch.randn(3, 3, 128)
    manual = m.net(torch.cat([e[:, -1], e[:, -1] - e[:, -2]], dim=1))
    assert torch.equal(m(e), manual) and m(e).shape == (3, 1)


def test_views():
    x = torch.arange(24.).reshape(2, 3, 4)
    assert torch.equal(view(x, "new")[:, 0], x[:, -1]) and view(x, "new").shape == (2, 1, 4)
    rep = view(x, "repeat")
    assert rep.shape == x.shape and all(torch.equal(rep[:, i], x[:, -1]) for i in range(3))
    assert torch.equal(view(x, "reversed")[:, 0], x[:, -1]) and torch.equal(view(x, "reversed")[:, -1], x[:, 0])
    assert torch.equal(view(x, "full"), x)
    aug = torch.arange(2 * 3 * 8 * 4.).reshape(2, 3, 8, 4)  # training input keeps its augmentation axis
    assert view(aug, "repeat").shape == aug.shape and torch.equal(view(aug, "repeat")[:, 0], aug[:, -1])


def test_tracker_change_input_is_zero_for_repeated_screenings():
    """gru_repeat with the change input: the change at step 2 is exactly 0 (TESTING.md 4.1)."""
    e = torch.randn(4, 1, 128).repeat(1, 2, 1)
    change = e - torch.cat([e[:, :1], e[:, :-1]], dim=1)
    assert torch.count_nonzero(change) == 0


def test_centre_crop(tmp_path):
    cube = np.random.default_rng(0).integers(-1000, 400, (72, 72, 72)).astype(np.int16)
    np.save(tmp_path / "x.npy", cube)
    ds = PatchDataset.__new__(PatchDataset)                 # skip __init__: no index.csv needed
    ds.df = pd.DataFrame({"file": ["x.npy"], "label": [1]})
    ds.augment, ds.folder = False, tmp_path
    x, y = ds[0]
    expected = (np.clip(cube[4:68, 4:68, 4:68], -1000, 400) + 1000) / 1400
    assert x.shape == (1, 64, 64, 64) and float(y) == 1.0
    assert np.allclose(x[0].numpy(), expected, atol=1e-6)


# ---------- metrics ---------------------------------------------------------------------------

def test_spec_at_sens():
    labels = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.95, *np.linspace(0.4, 0.99, 10)]
    # catching 9 of 10 cancers needs a threshold <= the 2nd-lowest cancer (0.466): 3 of 4 benign below
    assert spec_at_sens(labels, scores, 0.9) == pytest.approx(0.75)
    assert spec_at_sens([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert sens_at_spec([0, 0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.9, 0.5, 0.95], 0.75) == 1.0
    assert sens_at_spec([0, 0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.9, 0.5, 0.95], 1.0) == 0.5


def test_delong():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60), np.zeros(200)]
    a = y + rng.normal(0, 1, len(y))
    diff, z, p = delong(y, a, a)
    assert diff == 0 and p == 1.0                           # identical scores: no difference
    b = y + rng.normal(0, 3, len(y))                        # much noisier
    diff, z, p = delong(y, a, b)
    assert diff > 0 and p < 0.05
    assert delong(y, b, a)[2] == pytest.approx(p)           # symmetric


def test_bootstrap_keeps_patients_together():
    df = pd.DataFrame({"pid": [1, 1, 1, 2, 2, 3, 4, 4], "label": [1, 0, 0, 1, 0, 0, 1, 0],
                       "row": range(8)})
    size = df.groupby("pid").size()
    seen = []

    def stat(sample):
        seen.append(sample)
        return 0.0

    bootstrap_samples(df, stat, n=200)
    assert seen
    for sample in seen:
        per_pid = sample.groupby("pid")["row"].agg(list)
        for pid, rows in per_pid.items():
            assert len(rows) % size[pid] == 0                # whole participants, possibly twice
            assert set(rows) == set(df.loc[df.pid == pid, "row"])


# ---------- step 5 helpers --------------------------------------------------------------------

def test_size_measure_on_a_sphere():
    from step5_size import lesion_mask, measure, C
    vol = np.full((72, 72, 72), -900, dtype=np.int16)
    z, y, x = np.mgrid[:72, :72, :72] - 35.5
    vol[np.sqrt(z ** 2 + y ** 2 + x ** 2) <= 5] = 40       # a 10 mm solid nodule at the centre
    m = measure(*lesion_mask(vol[C:C + 64, C:C + 64, C:C + 64], -400))
    assert 9 <= m["diam_long"] <= 11 and 9 <= m["diam_equiv"] <= 11 and not m["border"]
    empty = measure(*lesion_mask(np.full((64, 64, 64), -900, dtype=np.int16), -400))
    assert empty["diam_equiv"] == 0


def test_gpu_augmentation_matches_patchdataset_steps():
    """The vectorised outer-CV augmentation equals the per-cube PatchDataset steps for the same draws."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from step5_outer_cv import DEV, augment, augment_reference
    g = torch.Generator(device="cpu").manual_seed(0)
    c = torch.randint(-1000, 400, (8, 72, 72, 72), dtype=torch.int16, generator=g).to(DEV)
    off = torch.randint(0, 9, (8, 3), generator=g).to(DEV)
    fl = (torch.rand(8, 3, generator=g) < 0.5).to(DEV)
    k = torch.randint(0, 4, (8,), generator=g).to(DEV)
    ref = torch.stack([augment_reference(c[i], off[i], fl[i], k[i]) for i in range(8)])
    assert torch.equal(augment(c, (off, fl, k))[:, 0], ref)


# ---------- data tests (skip when the data is not here) ---------------------------------------

def test_splits_disjoint():
    need("cohort/patients.csv", "patches/index.csv", "tracks/tracks.csv")
    pat = pd.read_csv(ROOT / "cohort/patients.csv")
    assert pat["pid"].is_unique
    split = pat.set_index("pid")["split"]
    for f in ("patches/index.csv", "tracks/tracks.csv"):
        df = pd.read_csv(ROOT / f)
        assert (df["split"] == df["pid"].map(split)).all(), f
        assert (df.groupby("pid")["split"].nunique() == 1).all(), f


def test_no_future_cubes():
    need("tracks/tracks.csv")
    t = pd.read_csv(ROOT / "tracks/tracks.csv")
    assert (t["study_yr"] <= t["anchor_yr"]).all()
    assert (t.groupby("track_id")["label"].nunique() == 1).all()
    assert (t.groupby("track_id")["study_yr"].max() == t.groupby("track_id")["anchor_yr"].first()).all()


def test_stage1_frozen():
    need("models/stage1_final.pt")
    from step3_evaluate import load_stage1
    model = load_stage1()
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())


def test_embeddings_match_tracks():
    need("tracks/embeddings.npz", "tracks/tracks.csv")
    emb = np.load(ROOT / "tracks/embeddings.npz")
    tracks = pd.read_csv(ROOT / "tracks/tracks.csv")
    assert (emb["files"] == tracks["file"].to_numpy(dtype=str)).all()
    assert emb["centre"].shape == (len(tracks), 128) and emb["aug"].shape[1:] == (8, 128)


def test_claims_traceable():
    """Every number in results/claims.csv is found, unrounded, in its source file (TESTING.md 14.6)."""
    need("results/claims.csv")
    claims = pd.read_csv(ROOT / "results/claims.csv")
    assert claims["claim_id"].is_unique
    for c in claims.itertuples():
        path = ROOT / c.source_file
        assert path.exists(), f"{c.claim_id}: {c.source_file} missing"
        values = pd.read_csv(path).select_dtypes("number").to_numpy(dtype=float).ravel()
        for v in (c.value, c.ci_lo, c.ci_hi):
            if pd.notna(v):
                assert np.isclose(values, v, rtol=0, atol=1e-12).any(), f"{c.claim_id}: {v} not in {c.source_file}"


def test_width_options():
    """step5_width.py: a narrower CNN gives a 64-number embedding; the tracker and MLPs follow it."""
    narrow = PatchCNN((8, 16, 32, 64))
    assert n_weights(narrow) < n_weights(PatchCNN()) / 3
    assert narrow.encoder(torch.zeros(2, 1, 64, 64, 64)).shape == (2, 64)
    assert n_weights(Tracker(d=64)) == 3 * (128 * 64 + 64 * 64 + 2 * 64) + 65
    assert Tracker(d=64)(torch.zeros(3, 2, 64)).shape == (3, 1)
    assert MLPDiff(4, d=64)(torch.zeros(3, 2, 64)).shape == (3, 1)
