"""Real-time demo: webcam / video -> RTMDet + RTMPose -> skeleton, joint angles, action label.

  python demo.py --input 0 --show                                   # webcam, rule-based actions
  python demo.py --input data/demo.mp4 --output results/demo_out.mp4
  python demo.py --input 0 --show --classifier results/action/<run>/model.joblib
  python demo.py --input 0 --show --pose rtmpose_t --det rtmdet_nano_person --det-interval 3   # CPU-friendly

Keys (with --show): q = quit.
"""
from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np

from rtmaction.draw import draw_angles, draw_bbox, draw_hud, draw_skeleton
from rtmaction.features import ACTIONS_VI, sequence_features, window_stats
from rtmaction.filters import build_filter
from rtmaction.geometry import angles_vector, compute_angles, normalize_keypoints
from rtmaction.pose_estimator import PoseEstimator
from rtmaction.rules import classify_window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="0", help="camera index or video path")
    ap.add_argument("--pose", default="rtmpose_m")
    ap.add_argument("--det", default="rtmdet_nano_person")
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-interval", type=int, default=1)
    ap.add_argument("--filter", choices=["none", "ema", "oneeuro"], default="oneeuro")
    ap.add_argument("--classifier", default="rules", help="'rules' or path to model.joblib")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--kpt-thr", type=float, default=0.3)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--output", default=None, help="save annotated video")
    ap.add_argument("--save-kpts", default=None, help="save main-person keypoints to .npz")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--display-height", type=int, default=860, help="resize the preview window to this height")
    args = ap.parse_args()

    clf = None
    if args.classifier != "rules":
        import joblib
        clf = joblib.load(args.classifier)
        args.window, args.filter, args.kpt_thr = clf["window"], clf["filter"], clf["kpt_thr"]
        print(f"classifier: {args.classifier} (W={args.window}, filter={args.filter}, feats={clf['feature_set']})")

    src = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(src)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # phone videos: apply rotation metadata
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"opened {args.input}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {fps_in:.1f} fps", flush=True)
    est = PoseEstimator(args.pose, args.det, device=args.device, det_interval=args.det_interval,
                        kpt_thr=args.kpt_thr)
    flt = build_filter(args.filter, fps=fps_in)
    buf_k, buf_s = collections.deque(maxlen=args.window), collections.deque(maxlen=args.window)
    writer, fps_ema, n = None, None, 0
    log_k, log_s = [], []
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        persons = est(frame)
        action, angles = "-", {}
        if persons:
            p = persons[0]
            k = p["kpts"].copy()
            k[p["scores"] < args.kpt_thr] = np.nan
            k = flt(k, time.perf_counter() - t_start if isinstance(src, int) else n / fps_in)
            s = np.where(np.isfinite(k).all(-1), p["scores"], 0.0)
            k0 = np.nan_to_num(k)
            buf_k.append(k0); buf_s.append(s)
            log_k.append(k0); log_s.append(s)
            angles = compute_angles(k0, s, args.kpt_thr)
            if len(buf_k) >= min(args.window, 4):
                K_, S_ = np.stack(buf_k), np.stack(buf_s)
                if clf is None:
                    ang = np.stack([angles_vector(a, b, args.kpt_thr) for a, b in zip(K_, S_)])
                    nk = np.stack([normalize_keypoints(a, b, args.kpt_thr) for a, b in zip(K_, S_)])
                    action = classify_window(ang, nk)
                else:
                    x = window_stats(sequence_features(K_, S_, clf["feature_set"], args.kpt_thr))
                    action = clf["model"].predict(x[None])[0]
            for q in persons[1:]:
                draw_skeleton(frame, q["kpts"], q["scores"], args.kpt_thr, 1)
            draw_bbox(frame, p["bbox"])
            draw_skeleton(frame, k0, s, args.kpt_thr)
            draw_angles(frame, k0, angles)
        else:
            flt.reset(); buf_k.clear(); buf_s.clear()
            log_k.append(np.full((17, 2), np.nan, np.float32)); log_s.append(np.zeros(17, np.float32))

        dt = time.perf_counter() - t0
        fps_ema = 1 / dt if fps_ema is None else 0.9 * fps_ema + 0.1 / dt
        tm = est.last_timing
        draw_hud(frame, [
            f"Action: {ACTIONS_VI.get(action, action)}",
            f"FPS {fps_ema:.1f} | det {tm.get('det_ms', 0):.1f}ms pose {tm.get('pose_ms', 0):.1f}ms",
            f"{args.pose} | det every {args.det_interval} | filter {args.filter} | persons {len(persons)}",
        ])
        if args.output:
            if writer is None:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            writer.write(frame)
        if args.show:
            view = frame
            if args.display_height and frame.shape[0] > args.display_height:
                sc = args.display_height / frame.shape[0]
                view = cv2.resize(frame, (int(frame.shape[1] * sc), args.display_height))
            cv2.imshow("RTMPose action demo", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if args.save_kpts:
        np.savez_compressed(args.save_kpts, kpts=np.stack(log_k), scores=np.stack(log_s), fps=fps_in)
    print(f"processed {n} frames, avg FPS ~ {fps_ema or 0:.1f}")


if __name__ == "__main__":
    main()
