"""Run the full pipeline on the hard test clips (failure-case analysis).

For every clip in data/test_videos/ it runs RTMDet + RTMPose, smooths the main person's
keypoints, and classifies every frame with BOTH the rule baseline and the trained classifier
(sliding window of W frames). Outputs, in results/test_videos/:
  <clip>.mp4          annotated video (skeleton, angles, both labels, keypoint confidence)
  <clip>.csv          per-frame: persons, mean keypoint score, rules label, model label
  frames/<clip>_*.jpg one annotated frame per second (for the report / slides)
  summary.csv         per clip: expected label, % frames correct for rules and model, majority label

  python tools/run_test_videos.py --classifier results/action/final_mlp/model.joblib
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.draw import draw_angles, draw_bbox, draw_hud, draw_skeleton  # noqa: E402
from rtmaction.features import ACTIONS_VI, sequence_features, window_stats  # noqa: E402
from rtmaction.filters import build_filter  # noqa: E402
from rtmaction.geometry import angles_vector, compute_angles, normalize_keypoints  # noqa: E402
from rtmaction.pose_estimator import PoseEstimator  # noqa: E402
from rtmaction.rules import classify_window  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(PROJECT_ROOT / "data/test_videos"))
    ap.add_argument("--labels", default=str(PROJECT_ROOT / "configs/test_videos.yaml"))
    ap.add_argument("--classifier", default=str(PROJECT_ROOT / "results/action/final_mlp/model.joblib"))
    ap.add_argument("--pose", default="rtmpose_m")
    ap.add_argument("--det", default="rtmdet_m_person")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results/test_videos"))
    args = ap.parse_args()

    import joblib
    clf = joblib.load(args.classifier)
    W, thr, fset = clf["window"], clf["kpt_thr"], clf["feature_set"]
    meta = {}
    if Path(args.labels).exists():
        meta = yaml.safe_load(open(args.labels, encoding="utf-8"))["videos"]

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    est = PoseEstimator(args.pose, args.det, device=args.device, kpt_thr=thr)
    vids = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        sys.exit(f"no videos in {args.videos}")

    summary = []
    for vp in vids:
        name = vp.stem
        cap = cv2.VideoCapture(str(vp))
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        flt = build_filter(clf["filter"], fps=fps)
        buf_k, buf_s = collections.deque(maxlen=W), collections.deque(maxlen=W)
        est.frame_idx, est.prev = 0, []
        writer, rows, n = None, [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            persons = est(frame)
            rule_lab = model_lab = "-"
            mean_score = 0.0
            if persons:
                p = persons[0]
                mean_score = float(np.mean(p["scores"]))
                k = p["kpts"].copy()
                k[p["scores"] < thr] = np.nan
                k = flt(k, n / fps)
                s = np.where(np.isfinite(k).all(-1), p["scores"], 0.0)
                k0 = np.nan_to_num(k)
                buf_k.append(k0); buf_s.append(s)
                if len(buf_k) >= min(W, 4):
                    K_, S_ = np.stack(buf_k), np.stack(buf_s)
                    ang = np.stack([angles_vector(a, b, thr) for a, b in zip(K_, S_)])
                    nk = np.stack([normalize_keypoints(a, b, thr) for a, b in zip(K_, S_)])
                    rule_lab = classify_window(ang, nk)
                    model_lab = clf["model"].predict(window_stats(sequence_features(K_, S_, fset, thr))[None])[0]
                for q in persons[1:]:
                    draw_skeleton(frame, q["kpts"], q["scores"], thr, 2)
                draw_bbox(frame, p["bbox"], (0, 255, 255))
                draw_skeleton(frame, k0, s, thr, 4)
                draw_angles(frame, k0, compute_angles(k0, s, thr))
            else:
                flt.reset(); buf_k.clear(); buf_s.clear()
            exp = meta.get(name, {}).get("expected", "?")
            draw_hud(frame, [
                f"Model (MLP): {ACTIONS_VI.get(model_lab, model_lab)}",
                f"Luat: {ACTIONS_VI.get(rule_lab, rule_lab)}",
                f"Dung: {ACTIONS_VI.get(exp, exp)} | nguoi: {len(persons)} | conf {mean_score:.2f}",
            ])
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
            if n % int(round(fps)) == 0:
                small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
                cv2.imwrite(str(out / "frames" / f"{name}_{n:04d}.jpg"), small)
            rows.append({"frame": n, "persons": len(persons), "mean_kpt_score": round(mean_score, 3),
                         "rules": rule_lab, "model": model_lab})
            n += 1
        cap.release()
        if writer:
            writer.release()
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)

        exp = meta.get(name, {}).get("expected", "?")
        lab_rows = [r for r in rows if r["model"] != "-"]
        def frac(key):
            return round(100 * np.mean([r[key] == exp for r in lab_rows]), 1) if lab_rows else 0.0
        def major(key):
            c = collections.Counter(r[key] for r in lab_rows)
            return " / ".join(f"{k} {100*v/len(lab_rows):.0f}%" for k, v in c.most_common(3)) if lab_rows else "-"
        row = {"clip": name, "scenario": meta.get(name, {}).get("scenario", ""), "expected": exp,
               "frames": n, "mean_persons": round(np.mean([r["persons"] for r in rows]), 2),
               "mean_kpt_score": round(np.mean([r["mean_kpt_score"] for r in rows]), 3),
               "rules_correct_%": frac("rules"), "model_correct_%": frac("model"),
               "rules_labels": major("rules"), "model_labels": major("model")}
        print(row)
        summary.append(row)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(summary[0])); w_.writeheader(); w_.writerows(summary)
    print("saved ->", out / "summary.csv")


if __name__ == "__main__":
    main()
