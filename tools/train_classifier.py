"""Train + evaluate one action-classification setting, save metrics, confusion matrix and model.

  python tools/train_classifier.py --kpt-dir data/keypoints/rtmpose_m --model rf --window 16 --filter oneeuro
  python tools/train_classifier.py --model rules          # rule-based baseline

Outputs in results/action/<run_name>/: metrics.json, confusion.png, model.joblib (for app/demo.py)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.action_dataset import build_dataset, load_clips  # noqa: E402
from rtmaction.classifiers import MODELS, build_model, cross_validate  # noqa: E402
from rtmaction.common import PROJECT_ROOT  # noqa: E402


def plot_confusion(m: dict, path: Path, title: str):
    cm = np.array(m["confusion"], float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    labels = m["labels"]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kpt-dir", default=str(PROJECT_ROOT / "data/keypoints/rtmpose_m"))
    ap.add_argument("--model", choices=MODELS, default="rf")
    ap.add_argument("--feature-set", choices=["angles", "kpts", "both"], default="both")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--filter", choices=["none", "ema", "oneeuro"], default="oneeuro")
    ap.add_argument("--kpt-thr", type=float, default=0.3)
    ap.add_argument("--split", choices=["person", "clip"], default="person")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    clips = load_clips(args.kpt_dir)
    data = build_dataset(clips, args.feature_set, args.window, args.stride, args.filter, args.kpt_thr,
                         with_rule_inputs=(args.model == "rules"))
    print(f"{len(clips)} clips, {len(data['y'])} windows, {len(set(data['person']))} persons, "
          f"feature dim {data['X'].shape[1]}")
    _, m = cross_validate(data, args.model, args.split, args.folds)
    m.update(vars(args))

    name = args.name or f"{Path(args.kpt_dir).name}_{args.model}_{args.feature_set}_w{args.window}_{args.filter}_{args.split}"
    out = PROJECT_ROOT / "results/action" / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    plot_confusion(m, out / "confusion.png", f"{name}\nacc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}")
    print(json.dumps({k: m[k] for k in ["accuracy", "macro_f1", "per_class_f1", "ms_per_window"]}, indent=2))

    if args.model != "rules":  # final model on all data, for the live demo
        model = build_model(args.model).fit(data["X"], data["y"])
        joblib.dump({"model": model, "feature_set": args.feature_set, "window": args.window,
                     "filter": args.filter, "kpt_thr": args.kpt_thr}, out / "model.joblib")
        print("model ->", out / "model.joblib")


if __name__ == "__main__":
    main()
