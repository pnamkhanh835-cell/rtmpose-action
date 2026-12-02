"""Load extracted keypoint clips and turn them into window-level samples."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import ACTIONS, sequence_features, sliding_windows, window_stats
from .filters import filter_sequence
from .geometry import angles_vector, normalize_keypoints


def load_clips(kpt_dir: str | Path, actions=ACTIONS) -> list[dict]:
    """Expects <kpt_dir>/<label>/<person>_<anything>.npz (created by tools/extract_keypoints.py).

    The person id (text before the first '_') is used for person-wise splits.
    """
    clips = []
    for label in actions:
        for f in sorted(Path(kpt_dir, label).glob("*.npz")):
            d = np.load(f)
            clips.append({
                "label": label, "clip": f"{label}/{f.stem}", "person": f.stem.split("_")[0],
                "kpts": d["kpts"].astype(np.float32), "scores": d["scores"].astype(np.float32),
                "fps": float(d["fps"]) if "fps" in d else 30.0,
            })
    if not clips:
        raise FileNotFoundError(f"No .npz clips found in {kpt_dir}/<label>/")
    return clips


def preprocess_clip(clip: dict, filter_name="none", thr=0.3, **filter_kw):
    """Mask unreliable joints with NaN, then smooth over time."""
    k = clip["kpts"].copy()
    k[clip["scores"] < thr] = np.nan
    k = filter_sequence(k, filter_name, fps=clip["fps"], **filter_kw)
    return k, clip["scores"]


def build_dataset(clips, feature_set="both", window=16, stride=4, filter_name="none",
                  thr=0.3, with_rule_inputs=False, **filter_kw):
    X, y, groups_person, groups_clip, rule_inputs = [], [], [], [], []
    for c in clips:
        k, s = preprocess_clip(c, filter_name, thr, **filter_kw)
        s_eff = np.where(np.isfinite(k).all(-1), s, 0.0)  # NaN joints count as invisible
        k0 = np.nan_to_num(k, nan=0.0)
        F = sequence_features(k0, s_eff, feature_set, thr)
        if with_rule_inputs:
            ang = np.stack([angles_vector(a, b, thr) for a, b in zip(k0, s_eff)])
            nk = np.stack([normalize_keypoints(a, b, thr) for a, b in zip(k0, s_eff)])
        for st in sliding_windows(len(F), window, stride):
            sl = slice(st, st + window)
            X.append(window_stats(F[sl]))
            y.append(c["label"])
            groups_person.append(c["person"])
            groups_clip.append(c["clip"])
            if with_rule_inputs:
                rule_inputs.append((ang[sl], nk[sl]))
    out = {"X": np.stack(X), "y": np.array(y), "person": np.array(groups_person),
           "clip": np.array(groups_clip)}
    if with_rule_inputs:
        out["rule_inputs"] = rule_inputs
    return out
