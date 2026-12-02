"""Move phone videos into the layout the project expects, renaming them <person>_<NN>.<ext>.

Before running, sort the raw files by hand into:
    raw/<person>/<action>/IMG_xxxx.MOV
e.g. raw/an/standing/IMG_9802.MOV, raw/an/waving/IMG_9819.MOV, raw/binh/sitting/...
<action> must be one of: standing sitting squatting raising_hands waving

Then:
    python tools/organize_clips.py --raw raw
Result:
    data/actions/standing/an_01.mov, data/actions/standing/an_02.mov, ...
Files are COPIED (the originals stay in raw/). Use --check to also test that OpenCV can read each video.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.features import ACTIONS  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(PROJECT_ROOT / "raw"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data/actions"))
    ap.add_argument("--check", action="store_true", help="open every video with OpenCV and print frames/fps")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        sys.exit(f"Folder {raw} not found. Create raw/<person>/<action>/ and put the videos there.")
    counts = {}
    for person_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        person = person_dir.name.replace("_", "").replace(" ", "").lower()
        for action_dir in sorted(p for p in person_dir.iterdir() if p.is_dir()):
            action = action_dir.name.lower()
            if action not in ACTIONS:
                print(f"[skip] {action_dir}: folder name must be one of {ACTIONS}")
                continue
            vids = sorted(p for p in action_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
            dst_dir = Path(args.out) / action
            dst_dir.mkdir(parents=True, exist_ok=True)
            for i, v in enumerate(vids, 1):
                dst = dst_dir / f"{person}_{i:02d}{v.suffix.lower()}"
                shutil.copy2(v, dst)
                counts[(person, action)] = counts.get((person, action), 0) + 1
                info = ""
                if args.check:
                    import cv2
                    cap = cv2.VideoCapture(str(dst))
                    ok, frame = cap.read()
                    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
                    info = (f"  frames={n} fps={fps:.0f} size={frame.shape[1]}x{frame.shape[0]}" if ok
                            else "  !! OpenCV cannot read this file")
                    cap.release()
                print(f"{v.name} -> {dst.relative_to(PROJECT_ROOT) if dst.is_relative_to(PROJECT_ROOT) else dst}{info}")

    if not counts:
        sys.exit("No videos found.")
    people = sorted({p for p, _ in counts})
    print("\nClips per person x action:")
    print("person".ljust(10) + "".join(a[:9].ljust(11) for a in ACTIONS))
    for p in people:
        print(p.ljust(10) + "".join(str(counts.get((p, a), 0)).ljust(11) for a in ACTIONS))
    if len(people) < 3:
        print(f"\n[warning] only {len(people)} person(s): person-wise cross-validation needs >= 3 for stable results.")


if __name__ == "__main__":
    main()
