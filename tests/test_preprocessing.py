import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hand_features import FINGERS, build_hand_features
from sharpen_filters import FILTERS, evaluate_filters
from ssim_dedup import select_frames


def _frames(n_static=30, n_moving=10):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    frames = [base.copy() for _ in range(n_static)]
    for i in range(n_moving):
        f = base.copy(); f[:, i * 10:(i * 10) + 40] = 255 - f[:, i * 10:(i * 10) + 40]
        frames.append(f)
    return frames


def test_ssim_removes_static_frames():
    r = select_frames(_frames())
    assert r.total_frames == 40
    assert len(r.kept_indices) <= 12 and r.kept_indices[0] == 0
    assert r.reduction > 0.6


def test_filters_keep_shape_and_rank():
    frames = _frames(3, 2)
    for fn in FILTERS.values():
        assert fn(frames[0]).shape == frames[0].shape
    est = lambda img: (np.tile([[10.0, 20.0]], (21, 1)), np.full(21, img.mean() / 255))
    df = evaluate_filters(frames, est, conf_thresh=0.0)
    assert set(df["filter"]) == set(FILTERS) and (df["detection_rate"] == 1).all()


def test_hand_features_are_40_dim():
    rng = np.random.default_rng(0)
    kps = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow"]
    for side in ("left", "right"):
        kps += [f"{side}_hand_wrist"] + [f"{side}_{f}_{j}" for f in FINGERS for j in (1, 2, 3)] \
               + [f"{side}_{f}_4_tip" for f in FINGERS]
    wide = pd.DataFrame({f"{k}_{a}": rng.normal(size=50) for k in set(kps) for a in "xy"})
    feats = build_hand_features(wide)
    assert feats.shape == (50, 40) and np.isfinite(feats.to_numpy()).all()
    groups = {"dist": 14, "bend": 12, "spread": 2, "palm_size": 2, "extension": 10}
    cols = list(feats.columns)
    n_angle = sum(c.endswith("_bend") for c in cols)
    n_ext = sum(c.endswith("_extension") for c in cols)
    n_spread = sum(c.endswith("_spread") for c in cols)
    n_palm = sum(c.endswith("_palm_size") for c in cols)
    assert (n_angle, n_spread, n_palm, n_ext) == (12, 2, 2, 10)
    assert len(cols) - n_angle - n_spread - n_palm - n_ext == groups["dist"]
