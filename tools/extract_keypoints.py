"""Run RTMDet + RTMPose on every labelled clip and save raw keypoints.

Input : data/actions/<label>/<person>_<id>.mp4
Output: data/keypoints/<pose_model>/<label>/<person>_<id>.npz
        kpts (T,17,2) px, scores (T,17), bbox (T,4), fps, size
Only the main (largest) person per frame is kept; frames without a person get NaN / score 0.

  python tools/extract_keypoints.py --pose rtmpose_m
  python tools/extract_keypoints.py --pose rtmpose_t      # for the 'pose model -> action accuracy' experiment
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.features import ACTIONS  # noqa: E402
from rtmaction.pose_estimator import PoseEstimator  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def open_video(path, rotate):
    cap = cv2.VideoCapture(str(path))
    if rotate == "auto" and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # apply phone rotation metadata
    return cap


def read_frame(cap, rotate):
    ok, f = cap.read()
    if ok and rotate not in ("auto", "0"):
        f = cv2.rotate(f, ROT[int(rotate)])
    return ok, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(PROJECT_ROOT / "data/actions"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--pose", default="rtmpose_m")
    ap.add_argument("--det", default="rtmdet_m_person")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--rotate", default="auto", choices=["auto", "0", "90", "180", "270"],
                    help="phone videos: 'auto' uses rotation metadata; force 90/180/270 if people appear sideways")
    ap.add_argument("--preview", action="store_true",
                    help="only save one frame per action with the skeleton to results/preview/ and stop")
    args = ap.parse_args()
    out_root = Path(args.out or PROJECT_ROOT / "data/keypoints" / args.pose)

    est = PoseEstimator(args.pose, args.det, device=args.device, det_interval=1)
    vids = [(l, p) for l in ACTIONS for p in sorted(Path(args.videos, l).glob("*")) if p.suffix.lower() in VIDEO_EXT]
    if not vids:
        sys.exit(f"no videos in {args.videos}/<label>/")
    if args.preview:
        from rtmaction.draw import draw_skeleton
        pdir = PROJECT_ROOT / "results/preview"
        pdir.mkdir(parents=True, exist_ok=True)
        done = set()
        for label, vp in vids:
            if label in done:
                continue
            cap = open_video(vp, args.rotate)
            f = None
            for _ in range(30):  # ~1 s into the clip
                ok, fr = read_frame(cap, args.rotate)
                if ok:
                    f = fr
            cap.release()
            if f is None:
                print("[warn] cannot read", vp); continue
            persons = est(f)
            for p in persons[:1]:
                draw_skeleton(f, p["kpts"], p["scores"], 0.3, 4)
            out = pdir / f"{label}_{vp.stem}.jpg"
            cv2.imwrite(str(out), f)
            print(f"{out}  size={f.shape[1]}x{f.shape[0]}  persons={len(persons)}")
            done.add(label); est.prev = []
        print("Open the images: the person must be UPRIGHT with the skeleton on the body.")
        return
    for label, vp in tqdm(vids, desc="clips"):
        dst = out_root / label / f"{vp.stem}.npz"
        if dst.exists() and not args.overwrite:
            continue
        cap = open_video(vp, args.rotate)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        K, S, B = [], [], []
        est.frame_idx, est.prev = 0, []
        size = None
        while True:
            ok, f = read_frame(cap, args.rotate)
            if not ok:
                break
            size = f.shape[:2]
            persons = est(f)
            if persons:
                p = persons[0]
                K.append(p["kpts"]); S.append(p["scores"]); B.append(p["bbox"][:4])
            else:
                K.append(np.full((17, 2), np.nan, np.float32)); S.append(np.zeros(17, np.float32))
                B.append(np.full(4, np.nan, np.float32))
        cap.release()
        if not K:
            print("[warn] empty video", vp)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, kpts=np.stack(K), scores=np.stack(S), bbox=np.stack(B),
                            fps=fps, size=np.array(size), pose_model=args.pose)
    print("done ->", out_root)


if __name__ == "__main__":
    main()
