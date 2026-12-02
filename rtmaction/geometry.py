"""COCO-17 skeleton definitions, joint angles and keypoint normalisation.

All functions are pure numpy so they can be unit-tested without mmpose.
Image coordinates: x to the right, y DOWN.
"""
from __future__ import annotations

import numpy as np

KPT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
K = {n: i for i, n in enumerate(KPT_NAMES)}

SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

# angle name -> (A, B, C): angle at B between BA and BC
ANGLE_DEFS = {
    "l_elbow":    ("left_shoulder", "left_elbow", "left_wrist"),
    "r_elbow":    ("right_shoulder", "right_elbow", "right_wrist"),
    "l_shoulder": ("left_hip", "left_shoulder", "left_elbow"),
    "r_shoulder": ("right_hip", "right_shoulder", "right_elbow"),
    "l_hip":      ("left_shoulder", "left_hip", "left_knee"),
    "r_hip":      ("right_shoulder", "right_hip", "right_knee"),
    "l_knee":     ("left_hip", "left_knee", "left_ankle"),
    "r_knee":     ("right_hip", "right_knee", "right_ankle"),
}
ANGLE_NAMES = list(ANGLE_DEFS)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees, in [0, 180]. Returns NaN for degenerate input."""
    ba = np.asarray(a, float) - np.asarray(b, float)
    bc = np.asarray(c, float) - np.asarray(b, float)
    nba, nbc = np.linalg.norm(ba), np.linalg.norm(bc)
    if not np.isfinite(nba * nbc) or nba < 1e-6 or nbc < 1e-6:
        return float("nan")
    cos = np.clip(np.dot(ba, bc) / (nba * nbc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def compute_angles(kpts: np.ndarray, scores: np.ndarray, thr: float = 0.3) -> dict:
    """kpts (17,2), scores (17,) -> {angle_name: degrees or NaN if a joint is unreliable}."""
    out = {}
    for name, (a, b, c) in ANGLE_DEFS.items():
        ia, ib, ic = K[a], K[b], K[c]
        if min(scores[ia], scores[ib], scores[ic]) < thr:
            out[name] = float("nan")
        else:
            out[name] = joint_angle(kpts[ia], kpts[ib], kpts[ic])
    return out


def angles_vector(kpts, scores, thr=0.3) -> np.ndarray:
    d = compute_angles(kpts, scores, thr)
    return np.array([d[n] for n in ANGLE_NAMES], dtype=np.float32)


def body_center_scale(kpts: np.ndarray, scores: np.ndarray, thr: float = 0.3):
    """Center = mid-hip (fallback mid-shoulder / mean of visible); scale = torso length."""
    vis = scores >= thr
    def mid(i, j):
        if vis[i] and vis[j]:
            return (kpts[i] + kpts[j]) / 2
        return None
    hip = mid(K["left_hip"], K["right_hip"])
    sho = mid(K["left_shoulder"], K["right_shoulder"])
    if hip is not None:
        center = hip
    elif sho is not None:
        center = sho
    elif vis.any():
        center = kpts[vis].mean(0)
    else:
        return None, None
    if hip is not None and sho is not None:
        scale = float(np.linalg.norm(sho - hip))
    elif vis.sum() >= 2:
        pts = kpts[vis]
        scale = float(np.linalg.norm(pts.max(0) - pts.min(0))) / 3.0
    else:
        scale = 0.0
    if scale < 1e-3:
        return center, None
    return center, scale


def normalize_keypoints(kpts: np.ndarray, scores: np.ndarray, thr: float = 0.3) -> np.ndarray:
    """Translate to mid-hip and divide by torso length -> (17,2); unreliable joints = NaN.

    Makes features invariant to the person's position and distance from the camera.
    """
    center, scale = body_center_scale(kpts, scores, thr)
    out = np.full((17, 2), np.nan, dtype=np.float32)
    if center is None or scale is None:
        return out
    norm = (kpts - center) / scale
    vis = scores >= thr
    out[vis] = norm[vis]
    return out


def bbox_from_keypoints(kpts, scores, thr=0.3, expand=1.25):
    """xyxy box around visible keypoints, enlarged by `expand` (used for skip-frame detection)."""
    vis = scores >= thr
    if vis.sum() < 3:
        return None
    pts = kpts[vis]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * expand, (y1 - y0) * expand
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)
