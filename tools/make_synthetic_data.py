"""Write synthetic keypoint clips to data/keypoints/synthetic for a smoke test of the
action pipeline (no camera, no GPU). Do NOT report these numbers as real results.

  python tools/make_synthetic_data.py
  python tools/run_action_experiments.py --kpt-dirs data/keypoints/synthetic --out results/smoke_action.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402
from rtmaction.synthetic import write_dataset  # noqa: E402

if __name__ == "__main__":
    out = write_dataset(PROJECT_ROOT / "data/keypoints/synthetic")
    print("synthetic clips ->", out)
