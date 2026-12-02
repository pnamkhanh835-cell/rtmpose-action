"""Record labelled action clips from a webcam.

Keys: 1..5 = start recording that action (after a 2 s countdown), SPACE = stop, q = quit.
Files are saved as data/actions/<label>/<person>_<timestamp>.mp4 — the <person> prefix is
used later for person-wise train/test splits, so use a different --person for each subject.

  python tools/record_clips.py --person an --seconds 6
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.features import ACTIONS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="subject id, no underscores (e.g. an, binh)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=6.0, help="auto-stop after N seconds")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data/actions"))
    args = ap.parse_args()
    assert "_" not in args.person, "--person must not contain '_'"

    cap = cv2.VideoCapture(args.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer, label, t_start, countdown_until = None, None, 0, 0
    print("Keys:", {i + 1: a for i, a in enumerate(ACTIONS)}, "SPACE=stop q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if label and writer is None and now >= countdown_until:
            d = Path(args.out, label); d.mkdir(parents=True, exist_ok=True)
            path = d / f"{args.person}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            t_start = now
            print("recording ->", path)
        if writer is not None:
            writer.write(frame)
            if now - t_start >= args.seconds:
                writer.release(); writer, label = None, None
        disp = frame.copy()
        msg = ("REC " + label) if writer is not None else (f"{label} in {countdown_until - now:.1f}s" if label else "1-5: record")
        cv2.putText(disp, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("record", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and writer is not None:
            writer.release(); writer, label = None, None
        if ord("1") <= key <= ord(str(len(ACTIONS))) and writer is None:
            label = ACTIONS[key - ord("1")]
            countdown_until = now + 2.0
    if writer is not None:
        writer.release()
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
