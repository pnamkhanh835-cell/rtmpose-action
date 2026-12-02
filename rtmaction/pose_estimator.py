"""Top-down pose pipeline: RTMDet (person boxes) -> RTMPose (17 COCO keypoints).

Implements the 'skip-frame detection' trick from the RTMPose paper: the detector runs
only every `det_interval` frames; in between, person boxes are derived from the
previous frame's keypoints, which saves most of the detector cost.
"""
from __future__ import annotations

import time

import numpy as np

from .common import checkpoint_path, config_path, detector, pose_model
from .geometry import bbox_from_keypoints


def default_device() -> str:
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class PoseEstimator:
    def __init__(self, pose_key="rtmpose_m", det_key="rtmdet_m_person", device=None,
                 det_interval=1, bbox_thr=0.5, nms_thr=0.3, kpt_thr=0.3, max_persons=10):
        from mmdet.apis import inference_detector, init_detector
        from mmpose.apis import inference_topdown, init_model
        from mmpose.evaluation.functional import nms
        from mmpose.utils import adapt_mmdet_pipeline

        self._inference_detector = inference_detector
        self._inference_topdown = inference_topdown
        self._nms = nms
        self.device = device or default_device()

        d = detector(det_key)
        self.det = init_detector(config_path(d["config"]), checkpoint_path(d["checkpoint"]),
                                 device=self.device)
        self.det.cfg = adapt_mmdet_pipeline(self.det.cfg)

        p = pose_model(pose_key)
        self.pose_info = p
        self.pose = init_model(config_path(p["config"]), checkpoint_path(p["checkpoint"]),
                               device=self.device)

        self.det_interval = max(1, int(det_interval))
        self.bbox_thr, self.nms_thr, self.kpt_thr = bbox_thr, nms_thr, kpt_thr
        self.max_persons = max_persons
        self.frame_idx = 0
        self.prev = []
        self.last_timing = {}

    def _sync(self):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def detect(self, img) -> np.ndarray:
        res = self._inference_detector(self.det, img)
        pred = res.pred_instances.cpu().numpy()
        b = np.concatenate([pred.bboxes, pred.scores[:, None]], axis=1)
        b = b[(pred.labels == 0) & (pred.scores > self.bbox_thr)]
        if len(b) == 0:
            return np.zeros((0, 4), np.float32)
        b = b[self._nms(b, self.nms_thr)]
        b = b[np.argsort(-b[:, 4])][: self.max_persons]
        return b[:, :4].astype(np.float32)

    def __call__(self, img_bgr) -> list[dict]:
        """Returns persons sorted by box area (largest first): {bbox, kpts(17,2), scores(17)}."""
        t0 = time.perf_counter()
        run_det = (self.frame_idx % self.det_interval == 0) or not self.prev
        bboxes = None
        if not run_det:
            boxes = [bbox_from_keypoints(p["kpts"], p["scores"], self.kpt_thr) for p in self.prev]
            if any(b is None for b in boxes):
                run_det = True
            else:
                bboxes = np.stack(boxes)
        if run_det:
            bboxes = self.detect(img_bgr)
        self._sync()
        t1 = time.perf_counter()

        persons = []
        if len(bboxes):
            results = self._inference_topdown(self.pose, img_bgr, bboxes, bbox_format="xyxy")
            for bb, r in zip(bboxes, results):
                inst = r.pred_instances
                persons.append({
                    "bbox": bb,
                    "kpts": np.asarray(inst.keypoints[0], np.float32),
                    "scores": np.asarray(inst.keypoint_scores[0], np.float32),
                })
        self._sync()
        t2 = time.perf_counter()

        persons.sort(key=lambda p: -(p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]))
        self.prev = persons
        self.frame_idx += 1
        self.last_timing = {"det_ms": (t1 - t0) * 1e3 if run_det else 0.0,
                            "pose_ms": (t2 - t1) * 1e3, "ran_det": run_det,
                            "total_ms": (t2 - t0) * 1e3}
        return persons
