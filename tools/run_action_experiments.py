"""Hyper-parameter / component experiments for the action-analysis part (rubric item 4).

  A1  classifier        : rules | rf | svm | mlp
  A2  temporal window W : 1, 8, 16, 32 frames
  A3  feature set       : angles | kpts | both
  A4  smoothing filter  : none | ema | oneeuro
  A5  pose model        : keypoints extracted by different RTMPose sizes (pass several --kpt-dirs)

One-factor-at-a-time around a default setting (rf, W=16, both, oneeuro) plus a small
full grid over (model x window) so that interactions are visible. Results -> results/action_experiments.csv

  python tools/run_action_experiments.py --kpt-dirs data/keypoints/rtmpose_m data/keypoints/rtmpose_t
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.action_dataset import build_dataset, load_clips  # noqa: E402
from rtmaction.classifiers import cross_validate  # noqa: E402
from rtmaction.common import PROJECT_ROOT  # noqa: E402

DEFAULT = dict(model="rf", window=16, feature_set="both", filter="oneeuro")


def settings():
    s = []
    for m in ["rules", "rf", "svm", "mlp"]:
        s.append(("A1_classifier", {**DEFAULT, "model": m}))
    for w in [1, 8, 16, 32]:
        s.append(("A2_window", {**DEFAULT, "window": w}))
        s.append(("A2_window_rules", {**DEFAULT, "window": w, "model": "rules"}))
    for f in ["angles", "kpts", "both"]:
        s.append(("A3_features", {**DEFAULT, "feature_set": f}))
    for flt in ["none", "ema", "oneeuro"]:
        s.append(("A4_filter", {**DEFAULT, "filter": flt}))
        s.append(("A4_filter_rules", {**DEFAULT, "filter": flt, "model": "rules"}))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kpt-dirs", nargs="+", default=[str(PROJECT_ROOT / "data/keypoints/rtmpose_m")])
    ap.add_argument("--split", choices=["person", "clip"], default="person")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results/action_experiments.csv"))
    args = ap.parse_args()

    rows, cache = [], {}
    for kd in args.kpt_dirs:
        clips = load_clips(kd)
        exps = settings() if kd == args.kpt_dirs[0] else []
        if len(args.kpt_dirs) > 1:
            exps.append(("A5_pose_model", dict(DEFAULT)))
        for group, s in exps:
            key = (kd, s["window"], s["feature_set"], s["filter"], s["model"] == "rules")
            if key not in cache:
                cache[key] = build_dataset(clips, s["feature_set"], s["window"], args.stride, s["filter"],
                                           with_rule_inputs=(s["model"] == "rules"))
            _, m = cross_validate(cache[key], s["model"], args.split, args.folds)
            row = {"group": group, "pose_kpts": Path(kd).name, **s, "split": args.split,
                   "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
                   "ms_per_window": round(m["ms_per_window"], 3), "n_windows": m["n_samples"]}
            row.update({f"f1_{k}": round(v, 3) for k, v in m["per_class_f1"].items()})
            print(row)
            rows.append(row)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
