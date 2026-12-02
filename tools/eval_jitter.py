"""Jitter vs. responsiveness of temporal filters (experiment A4, quantitative part).

- jitter  : mean |2nd difference| of keypoints / torso length on STATIC clips (standing, sitting)
            -> lower = more stable skeleton
- lag/err : mean |filtered - raw| / torso on DYNAMIC clips (waving) -> higher = filter lags behind fast motion

  python tools/eval_jitter.py --kpt-dir data/keypoints/rtmpose_m
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.action_dataset import load_clips  # noqa: E402
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.filters import filter_sequence, jitter  # noqa: E402
from rtmaction.geometry import body_center_scale  # noqa: E402

FILTERS = [("none", {}), ("ema", {"alpha": 0.7}), ("ema", {"alpha": 0.5}), ("ema", {"alpha": 0.3}),
           ("oneeuro", {"min_cutoff": 1.0, "beta": 0.05}), ("oneeuro", {"min_cutoff": 0.5, "beta": 0.05}),
           ("oneeuro", {"min_cutoff": 1.0, "beta": 0.3})]


def torso_scale(clip, thr):
    s = []
    for k, sc in zip(clip["kpts"], clip["scores"]):
        _, scale = body_center_scale(np.nan_to_num(k), sc, thr)
        s.append(scale if scale else np.nan)
    s = np.array(s, float)
    return np.where(np.isfinite(s), s, np.nanmedian(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kpt-dir", default=str(PROJECT_ROOT / "data/keypoints/rtmpose_m"))
    ap.add_argument("--static", nargs="*", default=["standing", "sitting"])
    ap.add_argument("--dynamic", nargs="*", default=["waving"])
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results/filter_jitter.csv"))
    args = ap.parse_args()

    clips = load_clips(args.kpt_dir)
    rows = []
    for name, kw in FILTERS:
        jit, lag = [], []
        for c in clips:
            k = c["kpts"].copy(); k[c["scores"] < args.thr] = np.nan
            f = filter_sequence(k, name, fps=c["fps"], **kw)
            sc = torso_scale(c, args.thr)
            if c["label"] in args.static:
                jit.append(jitter(f, sc))
            if c["label"] in args.dynamic:
                lag.append(float(np.nanmean(np.linalg.norm(f - k, axis=-1) / sc[:, None])))
        row = {"filter": name, "params": " ".join(f"{a}={b}" for a, b in kw.items()),
               "jitter_static": round(float(np.nanmean(jit)), 5) if jit else None,
               "lag_dynamic": round(float(np.nanmean(lag)), 5) if lag else None}
        print(row); rows.append(row)
    base = rows[0]["jitter_static"]
    for r in rows:
        r["jitter_reduction_%"] = round(100 * (1 - r["jitter_static"] / base), 1) if base and r["jitter_static"] is not None else None
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
