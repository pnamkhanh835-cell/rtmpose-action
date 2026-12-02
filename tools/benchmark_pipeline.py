"""End-to-end FPS of the real-time pipeline on a video: detector + pose (+ pre/post-processing).

Grid: pose model x detection interval (skip-frame detection, as in the RTMPose paper).

  python tools/benchmark_pipeline.py --video data/demo.mp4 --poses rtmpose_t rtmpose_m --intervals 1 3 5
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.pose_estimator import PoseEstimator, default_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--poses", nargs="*", default=["rtmpose_t", "rtmpose_s", "rtmpose_m"])
    ap.add_argument("--det", default="rtmdet_nano_person")
    ap.add_argument("--intervals", nargs="*", type=int, default=[1, 3, 5])
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device or default_device()

    frames = []
    cap = cv2.VideoCapture(args.video)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # phone videos: apply rotation metadata
    while len(frames) < args.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit("cannot read video")

    rows = []
    for pose in args.poses:
        est = PoseEstimator(pose, args.det, device=device)
        ref = None
        for k in args.intervals:
            est.det_interval, est.frame_idx, est.prev = k, 0, []
            for f in frames[:10]:  # warm-up
                est(f)
            est.frame_idx, est.prev = 0, []
            tot, det, pos, kp = [], [], [], []
            for f in frames:
                persons = est(f)
                t = est.last_timing
                tot.append(t["total_ms"]); det.append(t["det_ms"]); pos.append(t["pose_ms"])
                kp.append(persons[0]["kpts"] if persons else np.full((17, 2), np.nan))
            kp = np.stack(kp)
            if k == args.intervals[0]:
                ref = kp
            # drift vs. running the detector every frame (in pixels): cost of skipping detection
            drift = float(np.nanmean(np.linalg.norm(kp - ref, axis=-1))) if ref is not None else 0.0
            row = {"pose": pose, "detector": args.det, "det_interval": k, "device": device,
                   "fps": round(1000 / np.mean(tot), 1), "total_ms": round(np.mean(tot), 2),
                   "det_ms_avg": round(np.mean(det), 2), "pose_ms_avg": round(np.mean(pos), 2),
                   "kpt_drift_px_vs_interval1": round(drift, 2), "frames": len(frames)}
            print(row)
            rows.append(row)
        del est
    out = Path(args.out or PROJECT_ROOT / "results/pipeline_fps.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
