"""Feature extraction for action classification.

Per frame  : angles (8) and/or mid-hip/torso-normalised keypoints (34).
Per window : for each per-frame feature -> nanmean, nanstd, nanmin, nanmax over W frames,
             plus the fraction of valid values. std over time captures motion (e.g. waving).
"""
from __future__ import annotations

import warnings

import numpy as np

from .geometry import ANGLE_NAMES, KPT_NAMES, angles_vector, normalize_keypoints

ACTIONS = ["standing", "sitting", "squatting", "raising_hands", "waving"]
ACTIONS_VI = {
    "standing": "Dung",
    "sitting": "Ngoi",
    "squatting": "Ngoi xom / Squat",
    "raising_hands": "Gio tay",
    "waving": "Vay tay",
}


def frame_features(kpts, scores, feature_set="both", thr=0.3) -> np.ndarray:
    parts = []
    if feature_set in ("angles", "both"):
        parts.append(angles_vector(kpts, scores, thr) / 180.0)  # scale to ~[0, 1]
    if feature_set in ("kpts", "both"):
        parts.append(normalize_keypoints(kpts, scores, thr).reshape(-1))
    if not parts:
        raise ValueError(feature_set)
    return np.concatenate(parts).astype(np.float32)


def frame_feature_names(feature_set="both"):
    names = []
    if feature_set in ("angles", "both"):
        names += [f"ang_{n}" for n in ANGLE_NAMES]
    if feature_set in ("kpts", "both"):
        names += [f"{n}_{c}" for n in KPT_NAMES for c in "xy"]
    return names


def sequence_features(kpts_seq, scores_seq, feature_set="both", thr=0.3) -> np.ndarray:
    """(T,17,2),(T,17) -> (T,F)."""
    return np.stack([frame_features(k, s, feature_set, thr) for k, s in zip(kpts_seq, scores_seq)])


def window_stats(win: np.ndarray) -> np.ndarray:
    """win (W, F) -> (5F,) nan-aware stats; all-NaN columns become 0 with valid ratio 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(win, 0)
        std = np.nanstd(win, 0)
        mn = np.nanmin(win, 0)
        mx = np.nanmax(win, 0)
    valid = np.isfinite(win).mean(0)
    feats = np.concatenate([mean, std, mn, mx, valid])
    return np.nan_to_num(feats, nan=0.0).astype(np.float32)


def window_feature_names(feature_set="both"):
    base = frame_feature_names(feature_set)
    return [f"{s}_{b}" for s in ("mean", "std", "min", "max", "valid") for b in base]


def sliding_windows(T: int, window: int, stride: int):
    """Start indices of windows; a clip shorter than `window` gives one (shorter) window."""
    if T <= 0:
        return []
    if T < window:
        return [0]
    return list(range(0, T - window + 1, max(1, stride)))
