"""Rule-based action classifier (the 'baseline' for the action-analysis part).

Works on a window of frames, using only joint angles and torso-normalised keypoints.
Thresholds are deliberately simple and readable; they are a reference point that the
learned classifiers (RandomForest / SVM / MLP) should beat.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .geometry import ANGLE_NAMES, K


@dataclass
class RuleThresholds:
    wave_x_std: float = 0.25      # std of wrist x (in torso units) over the window
    hand_above: float = 0.0       # wrist above shoulder: (y_wrist - y_shoulder)/torso < this
    squat_knee: float = 90.0      # mean knee angle (deg) below -> squatting
    sit_knee: float = 140.0       # mean knee angle below -> sitting (if not squatting)
    sit_hip: float = 140.0        # mean hip angle below -> sitting


def _nanmean(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def classify_window(angles_win: np.ndarray, nkpts_win: np.ndarray,
                    th: RuleThresholds = RuleThresholds()) -> str:
    """angles_win (W, 8) degrees; nkpts_win (W, 17, 2) normalised keypoints (y down)."""
    ang = {n: angles_win[:, i] for i, n in enumerate(ANGLE_NAMES)}

    # --- arm actions (checked first: arms can move while standing or sitting) ---
    for wrist, shoulder in (("left_wrist", "left_shoulder"), ("right_wrist", "right_shoulder")):
        rel_y = nkpts_win[:, K[wrist], 1] - nkpts_win[:, K[shoulder], 1]
        valid = np.isfinite(rel_y)
        above = float((rel_y[valid] < th.hand_above).mean()) if valid.any() else 0.0
        xs = nkpts_win[:, K[wrist], 0]
        x_std = float(np.nanstd(xs)) if np.isfinite(xs).sum() >= 3 else 0.0
        if above > 0.5 and x_std > th.wave_x_std:
            return "waving"
    up = []
    for wrist, shoulder in (("left_wrist", "left_shoulder"), ("right_wrist", "right_shoulder")):
        rel_y = nkpts_win[:, K[wrist], 1] - nkpts_win[:, K[shoulder], 1]
        up.append(_nanmean(rel_y) < th.hand_above if np.isfinite(rel_y).any() else False)
    if all(up):
        return "raising_hands"

    # --- leg / body posture ---
    knee = _nanmean(np.concatenate([ang["l_knee"], ang["r_knee"]]))
    hip = _nanmean(np.concatenate([ang["l_hip"], ang["r_hip"]]))
    if np.isfinite(knee) and knee < th.squat_knee:
        return "squatting"
    if (np.isfinite(knee) and knee < th.sit_knee) and (not np.isfinite(hip) or hip < th.sit_hip):
        return "sitting"
    if not np.isfinite(knee) and np.isfinite(hip) and hip < th.sit_hip:
        # legs hidden (e.g. behind a desk) but torso bent -> most likely sitting
        return "sitting"
    return "standing"
