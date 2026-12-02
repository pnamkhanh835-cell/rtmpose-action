"""Synthetic COCO-17 keypoint clips for each action.

Used ONLY to smoke-test the action pipeline (features, rules, classifiers, experiment scripts)
before real clips are recorded. Never report results on synthetic data as real results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# template poses, pixel offsets relative to mid-hip, y down. Order = COCO-17.
_HEAD = [(0, -170), (8, -178), (-8, -178), (16, -172), (-16, -172)]


def _stand(arms="down"):
    sh = [(40, -130), (-40, -130)]
    if arms == "down":
        el, wr = [(45, -75), (-45, -75)], [(48, -25), (-48, -25)]
    elif arms == "up":
        el, wr = [(48, -185), (-48, -185)], [(52, -235), (-52, -235)]
    else:  # waving: right arm up, wrist position animated later
        el, wr = [(45, -75), (-70, -150)], [(48, -25), (-80, -210)]
    legs = [(25, 0), (-25, 0), (27, 90), (-27, 90), (28, 180), (-28, 180)]
    return np.array(_HEAD + sh + [el[0], el[1], wr[0], wr[1]] + legs, float)


def _side(kind):
    # side view: x forward. left/right joints nearly overlap.
    if kind == "sitting":
        sh, hip, knee, ank = (0, -130), (0, 0), (90, 0), (105, 88)
        head = [(5, -170), (10, -176), (10, -176), (0, -172), (0, -172)]
    else:  # squatting
        sh, hip, knee, ank = (20, -120), (0, 0), (70, -10), (40, 80)
        head = [(30, -158), (36, -164), (36, -164), (24, -160), (24, -160)]
    el, wr = (sh[0] + 20, sh[1] + 55), (sh[0] + 50, sh[1] + 85)
    pts = head + [sh, (sh[0] - 4, sh[1]), el, (el[0] - 4, el[1]), wr, (wr[0] - 4, wr[1]),
                  hip, (hip[0] - 4, hip[1]), knee, (knee[0] - 4, knee[1]), ank, (ank[0] - 4, ank[1])]
    return np.array(pts, float)


TEMPLATES = {
    "standing": lambda: _stand("down"),
    "raising_hands": lambda: _stand("up"),
    "waving": lambda: _stand("wave"),
    "sitting": lambda: _side("sitting"),
    "squatting": lambda: _side("squatting"),
}


def make_clip(action, T=90, fps=30.0, rng=None, noise_px=3.0, miss_p=0.03, body_scale=1.0):
    rng = rng or np.random.default_rng()
    base = TEMPLATES[action]() * body_scale
    scale = rng.uniform(0.7, 1.3)
    origin = np.array([rng.uniform(200, 440), rng.uniform(260, 320)])
    t = np.arange(T) / fps
    kpts = np.repeat(base[None], T, 0)
    if action == "waving":
        f = rng.uniform(1.5, 2.5)
        kpts[:, 10, 0] += 60 * body_scale * np.sin(2 * np.pi * f * t)
        kpts[:, 8, 0] += 20 * body_scale * np.sin(2 * np.pi * f * t)
    kpts += 6 * np.sin(2 * np.pi * 0.3 * t)[:, None, None]  # slow body sway
    kpts = kpts * scale + origin + rng.normal(0, noise_px, kpts.shape)
    scores = rng.uniform(0.6, 0.95, (T, 17))
    scores[rng.random((T, 17)) < miss_p] = rng.uniform(0.0, 0.25)
    return kpts.astype(np.float32), scores.astype(np.float32)


def write_dataset(out_dir, persons=("p1", "p2", "p3", "p4"), clips_per_action=3, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    for pi, person in enumerate(persons):
        body = 0.9 + 0.08 * pi
        for action in TEMPLATES:
            for c in range(clips_per_action):
                k, s = make_clip(action, T=int(rng.integers(60, 120)), rng=rng, body_scale=body)
                d = out / action
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{person}_{c:02d}.npz", kpts=k, scores=s, fps=30.0)
    return out
