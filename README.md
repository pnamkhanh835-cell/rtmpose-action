# Real-Time Human Pose Estimation and Simple Action Analysis using RTMPose

Bài tập lớn môn Thị giác máy tính. Nội dung gồm hai phần:

1. **Đánh giá RTMPose** (Jiang et al., 2023) so với 3 baseline (SimpleBaseline-R50, HRNet-W32, SimCC-R50) trên COCO val2017: AP, tham số, GFLOPs, latency GPU/CPU, kèm các thí nghiệm thay đổi tham số.
2. **Ứng dụng thời gian thực**: từ webcam hoặc video, vẽ khung xương 17 điểm, tính góc khuỷu tay/gối và phân loại 5 hành động (đứng, ngồi, squat, giơ tay, vẫy tay).

Không huấn luyện lại RTMPose; dùng checkpoint pretrained chính thức của [MMPose](https://github.com/open-mmlab/mmpose).

## Kết quả chính

Phần cứng: laptop RTX 3050 6GB Laptop GPU, Intel Core i5-13450HX, 24 GB RAM.

**COCO val2017** (GT box, có flip test; latency = forward thuần, batch 1):

| Mô hình | AP | Params (M) | GFLOPs | GPU (ms) | CPU (ms) |
|---|---|---|---|---|---|
| SimpleBaseline-R50 | 73.7 | 34.0 | 5.45 | 5.8 | 61.8 |
| HRNet-W32 | 77.1 | 28.5 | 7.69 | 32.2 | 157.1 |
| SimCC-R50 | 73.9 | 36.8 | 5.50 | 6.6 | 61.7 |
| RTMPose-t | 69.7 | 3.3 | 0.36 | 5.0 | 19.8 |
| RTMPose-s | 73.3 | 5.5 | 0.68 | 5.3 | 27.1 |
| RTMPose-m | 76.6 | 13.6 | 1.93 | 7.3 | 45.4 |
| RTMPose-l | 77.7 | 27.7 | 4.16 | 9.2 | — |

**Phân loại hành động** (99 clip của 4 người, cross-validation theo người, tức luôn kiểm tra trên người chưa thấy):

| Bộ phân loại | Accuracy | Macro-F1 |
|---|---|---|
| Luật (baseline) | 65.7% | 0.637 |
| RandomForest | 89.3% | 0.890 |
| SVM | 94.7% | 0.945 |
| **MLP** | **95.4%** | **0.953** |

**Pipeline realtime** (RTMDet-nano + RTMPose-t, GPU): 31.8 FPS, lên 57.4 FPS khi chạy detector mỗi 5 frame.

Log đầy đủ của mọi lần chạy nằm trong `logs/`, số liệu ở `results/*.csv`.

## Cấu trúc

```
configs/models.yaml           model, link checkpoint chính thức, AP công bố
configs/coco_experiments.yaml 15 thí nghiệm COCO (E0–E3)
rtmaction/                    thư viện: pose_estimator, geometry (góc), filters (EMA, One-Euro),
                              features, rules, classifiers
tools/                        mỗi script là một bước thí nghiệm, ghi CSV vào results/
demo.py                       demo webcam / video
tests/                        unit test, chạy không cần GPU
```

## Cài đặt (Windows, Miniconda)

```
conda create -n rtmpose python=3.10 -y
conda activate rtmpose
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install mmengine "mmcv==2.1.0" "mmdet==3.2.0"
```

Tải mmpose (https://github.com/open-mmlab/mmpose, Code → Download ZIP), giải nén vào `third_party/mmpose` (phải có `third_party/mmpose/tools/test.py`). Sau đó:

```
pip install json_tricks munkres scipy xtcocotools pillow
pip install -e third_party/mmpose --no-deps
pip install -r requirements.txt
pip install "numpy<2"
python -m pytest -q
```

Kết quả đúng: `6 passed`. Máy không có GPU: dùng `--index-url https://download.pytorch.org/whl/cpu` khi cài torch. Checkpoint tự tải vào `checkpoints/` ở lần chạy đầu.

## Chạy demo

```
python demo.py --input 0 --show --pose rtmpose_t --det rtmdet_nano_person
python demo.py --input video.mov --output results/demo.mp4 --classifier results/action/final_mlp/model.joblib
```

Bấm `q` để thoát. Video quay bằng điện thoại được tự xoay đúng chiều.

## Tái lập kết quả

### Phần COCO
Tải `val2017.zip` và `annotations_trainval2017.zip` từ https://cocodataset.org, giải nén vào `data/coco/` (để có `data/coco/val2017/` và `data/coco/annotations/`).

```
python tools/gen_person_dets.py
python tools/run_coco_eval.py --workers 0
python tools/benchmark_speed.py --device cuda:0
python tools/benchmark_speed.py --device cpu --iters 50 --models rtmpose_t rtmpose_s rtmpose_m hm_res50 hm_hrnet_w32 simcc_res50
```

`run_coco_eval.py` luôn đặt nguồn box tường minh (GT hoặc RTMDet) cho mọi model, vì config gốc của RTMPose và HRNet/SimCC mặc định dùng nguồn box khác nhau. Có thể chạy từng nhóm bằng `--group E0_baseline_vs_rtmpose` (hoặc `E1_resolution`, `E2_flip_test`, `E3_bbox_source`).

### Phần hành động
1. Quay video: mỗi người × 5 hành động × 4 clip, mỗi clip 6 giây, thấy toàn thân. Dùng `python tools/record_clips.py --person <tên>` hoặc quay bằng điện thoại.
2. Video điện thoại: xếp vào `raw/<tên>/<hành động>/` rồi chạy `python tools/organize_clips.py --raw raw --check`. Tên thư mục hành động phải là một trong: `standing sitting squatting raising_hands waving`.
3. Kiểm tra xoay ảnh: `python tools/extract_keypoints.py --pose rtmpose_m --preview` (ảnh lưu ở `results/preview/`, người phải đứng thẳng; nếu không, thêm `--rotate 90|180|270`).
4. Trích keypoint và chạy thí nghiệm:

```
python tools/extract_keypoints.py --pose rtmpose_m
python tools/extract_keypoints.py --pose rtmpose_t
python tools/run_action_experiments.py --kpt-dirs data/keypoints/rtmpose_m data/keypoints/rtmpose_t
python tools/eval_jitter.py --kpt-dir data/keypoints/rtmpose_m
python tools/train_classifier.py --model rules
python tools/train_classifier.py --model mlp --name final_mlp
python tools/benchmark_pipeline.py --video data/actions/waving/<clip>.mov
python tools/plot_results.py
```

Dữ liệu video, ảnh người và checkpoint không được đưa lên repo (xem `.gitignore`).

## Lỗi hay gặp

| Lỗi | Cách sửa |
|---|---|
| `mmcv` build rất lâu | torch phải đúng 2.1.x để có wheel build sẵn |
| `MMCV==2.2.0 ... incompatible` | `mim install "mmcv==2.1.0"` |
| lỗi liên quan numpy 2 | `pip install "numpy<2"` |
| `CUDA out of memory` khi chạy COCO | thêm `--batch-size 8` |
| `mmpose requires chumpy` | cảnh báo, bỏ qua được |

## Tài liệu tham khảo
- T. Jiang et al., *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose*, arXiv:2303.07399, 2023.
- Y. Li et al., *SimCC*, ECCV 2022 · K. Sun et al., *HRNet*, CVPR 2019 · B. Xiao et al., *Simple Baselines*, ECCV 2018.
- G. Casiez et al., *1€ Filter*, CHI 2012 · COCO: https://cocodataset.org
