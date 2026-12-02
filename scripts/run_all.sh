#!/usr/bin/env bash
# Reproduce every number in the report. Run from the project root after installation.
# Approximate time on one RTX 3060: COCO part ~1.5-2 h, action part ~10 min.
set -euo pipefail
DEVICE=${DEVICE:-cuda:0}

echo "== 0. unit tests (no GPU needed)"
python -m pytest -q

echo "== 1. person detections on COCO val2017 (for experiment E3)"
python tools/gen_person_dets.py --det rtmdet_m_person --device "$DEVICE"

echo "== 2. COCO val2017 evaluation: baselines vs RTMPose + E1/E2/E3"
python tools/run_coco_eval.py

echo "== 3. params / FLOPs / latency"
python tools/benchmark_speed.py --device "$DEVICE"
python tools/benchmark_speed.py --device cpu --iters 50 --models rtmpose_t rtmpose_s rtmpose_m hm_res50 simcc_res50

echo "== 4. end-to-end pipeline FPS (skip-frame detection)"
VIDEO=${VIDEO:-$(ls data/actions/*/*.mp4 | head -n 1)}
python tools/benchmark_pipeline.py --video "$VIDEO" --device "$DEVICE"

echo "== 5. action analysis"
python tools/extract_keypoints.py --pose rtmpose_m --device "$DEVICE"
python tools/extract_keypoints.py --pose rtmpose_t --device "$DEVICE"
python tools/run_action_experiments.py --kpt-dirs data/keypoints/rtmpose_m data/keypoints/rtmpose_t
python tools/eval_jitter.py --kpt-dir data/keypoints/rtmpose_m
python tools/train_classifier.py --kpt-dir data/keypoints/rtmpose_m --model rules
python tools/train_classifier.py --kpt-dir data/keypoints/rtmpose_m --model rf --name final_rf

echo "== 6. figures + tables for the report"
python tools/plot_results.py
echo "done. See results/tables.md and results/figures/"
