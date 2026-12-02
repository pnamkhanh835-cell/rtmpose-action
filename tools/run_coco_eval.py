"""Run the COCO val2017 experiments in configs/coco_experiments.yaml with mmpose tools/test.py.

Every run's full stdout is saved to logs/coco/<name>.log; parsed metrics are appended to
results/coco_results.csv (one row per experiment), so results are reproducible and auditable.

Usage:
  python tools/run_coco_eval.py                       # all experiments
  python tools/run_coco_eval.py --only rtmpose_m_gt hm_res50_gt
  python tools/run_coco_eval.py --group E2_flip_test
  python tools/run_coco_eval.py --det-file data/coco/person_detection_results/rtmdet_m_val2017.json
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT, checkpoint_path, config_path, mmpose_root, pose_model  # noqa: E402

METRIC_RE = re.compile(r"coco/(AP \.5|AP \.75|AP \(M\)|AP \(L\)|AR \.5|AR \.75|AR \(M\)|AR \(L\)|AP|AR):\s*([0-9.]+)")
COLS = ["name", "group", "model", "family", "input_size", "bbox", "flip",
        "AP", "AP .5", "AP .75", "AP (M)", "AP (L)", "AR", "ref_ap", "eval_seconds", "log"]


def parse_metrics(text: str) -> dict:
    out = {}
    for k, v in METRIC_RE.findall(text):
        out[k] = float(v)  # last occurrence wins
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=str(PROJECT_ROOT / "configs/coco_experiments.yaml"))
    ap.add_argument("--only", nargs="*", help="experiment names to run")
    ap.add_argument("--group", nargs="*", help="experiment groups to run")
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data/coco") + "/")
    ap.add_argument("--det-file", default=str(PROJECT_ROOT / "data/coco/person_detection_results/rtmdet_m_val2017.json"))
    ap.add_argument("--det-score-thr", type=float, default=0.3,
                    help="det experiments: drop detector boxes below this score (0 = keep all, very slow)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results/coco_results.csv"))
    ap.add_argument("--dry-run", action="store_true", help="print commands only")
    args = ap.parse_args()

    exps = yaml.safe_load(open(args.experiments, encoding="utf-8"))["experiments"]
    if args.only:
        exps = [e for e in exps if e["name"] in args.only]
    if args.group:
        exps = [e for e in exps if e["group"] in args.group]
    if not exps:
        sys.exit("No experiment selected.")

    log_dir = PROJECT_ROOT / "logs/coco"
    log_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()

    data_root = args.data_root.replace("\\", "/")
    if not data_root.endswith("/"):
        data_root += "/"
    for e in exps:
        m = pose_model(e["model"])
        if e["bbox"] == "det" and not Path(args.det_file).exists():
            print(f"[skip] {e['name']}: detection file {args.det_file} missing "
                  "(run tools/gen_person_dets.py first)")
            continue
        bbox_opt = "None" if e["bbox"] == "gt" else args.det_file.replace("\\", "/")
        cfg_opts = [
            f"model.test_cfg.flip_test={e['flip']}",
            f"test_dataloader.dataset.data_root={data_root}",
            # AIC+COCO configs use other relative paths (coco/annotations, detection/coco/val2017):
            # force the standard COCO layout for every model
            "test_dataloader.dataset.ann_file=annotations/person_keypoints_val2017.json",
            "test_dataloader.dataset.data_prefix.img=val2017/",
            f"test_dataloader.dataset.bbox_file={bbox_opt}",
            f"test_evaluator.ann_file={data_root}annotations/person_keypoints_val2017.json",
            f"test_dataloader.batch_size={args.batch_size}",
            f"test_dataloader.num_workers={args.workers}",
            f"test_dataloader.persistent_workers={args.workers > 0}",
        ]
        if e["bbox"] == "det" and args.det_score_thr > 0:
            cfg_opts.append(f"test_dataloader.dataset.filter_cfg.bbox_score_thr={args.det_score_thr}")
        cmd = [sys.executable, str(mmpose_root() / "tools/test.py"), config_path(m["config"]),
               checkpoint_path(m["checkpoint"]), "--work-dir", str(PROJECT_ROOT / "work_dirs" / e["name"]),
               "--cfg-options", *cfg_opts]
        print(f"\n=== {e['name']} ===\n" + " ".join(cmd))
        if args.dry_run:
            continue
        t0 = time.time()
        log_path = log_dir / f"{e['name']}.log"
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    cwd=str(mmpose_root()))
            text = []
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
                text.append(line)
            proc.wait()
        if proc.returncode != 0:
            print(f"[error] {e['name']} failed, see {log_path}")
            continue
        met = parse_metrics("".join(text))
        row = {"name": e["name"], "group": e["group"], "model": e["model"], "family": m["family"],
               "input_size": "x".join(map(str, m["input_size"])), "bbox": e["bbox"], "flip": e["flip"],
               "ref_ap": m.get("ref_ap"), "eval_seconds": round(time.time() - t0, 1),
               "log": str(log_path.relative_to(PROJECT_ROOT))}
        row.update({k: met.get(k) for k in ["AP", "AP .5", "AP .75", "AP (M)", "AP (L)", "AR"]})
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new_file:
                w.writeheader()
                new_file = False
            w.writerow(row)
        print(f"[ok] {e['name']}: AP={row['AP']}  (mmpose reference: {row['ref_ap']})")


if __name__ == "__main__":
    main()
