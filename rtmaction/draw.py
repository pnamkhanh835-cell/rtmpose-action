"""OpenCV drawing helpers: skeleton, joint angles, HUD."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import ANGLE_DEFS, K, SKELETON

LEFT = {5, 7, 9, 11, 13, 15, 1, 3}
COLOR_L, COLOR_R, COLOR_C = (255, 128, 0), (0, 128, 255), (0, 255, 0)


def draw_skeleton(img, kpts, scores, thr=0.3, thickness=2):
    for a, b in SKELETON:
        if scores[a] >= thr and scores[b] >= thr:
            color = COLOR_L if (a in LEFT and b in LEFT) else COLOR_R if (a not in LEFT and b not in LEFT and a > 4) else COLOR_C
            cv2.line(img, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])), color, thickness, cv2.LINE_AA)
    for i, (p, s) in enumerate(zip(kpts, scores)):
        if s >= thr:
            cv2.circle(img, tuple(map(int, p)), 3, COLOR_L if i in LEFT else COLOR_R, -1, cv2.LINE_AA)
    return img


def draw_angles(img, kpts, angles: dict, names=("l_elbow", "r_elbow", "l_knee", "r_knee")):
    for n in names:
        v = angles.get(n)
        if v is None or not np.isfinite(v):
            continue
        j = K[ANGLE_DEFS[n][1]]
        x, y = map(int, kpts[j])
        cv2.putText(img, f"{v:.0f}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"{v:.0f}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_hud(img, lines, origin=(10, 25)):
    x, y = origin
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        y += 26
    return img


def draw_bbox(img, bbox, color=(200, 200, 200)):
    x0, y0, x1, y1 = map(int, bbox[:4])
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
    return img
