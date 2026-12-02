"""Generate person boxes on COCO val2017 with RTMDet, in the format mmpose expects for
`bbox_file` (list of {image_id, category_id, bbox[x,y,w,h], score}).

Also reports the detector's own person-box AP, so the report can relate
'detector quality' to the drop from GT boxes to detected boxes (experiment E3).

  python tools/gen_person_dets.py --det rtmdet_m_person --score-thr 0.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT, checkpoint_path, config_path, detector  # noqa: E402
from rtmaction.pose_estimator import default_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="rtmdet_m_person")
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data/coco"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--score-thr", type=float, default=0.0,
                    help="keep low-score boxes too; mmpose filters by det_bbox_thr (default 0) and OKS-NMS")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from mmdet.apis import inference_detector, init_detector
    from mmpose.utils import adapt_mmdet_pipeline
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    root = Path(args.data_root)
    ann = root / "annotations/person_keypoints_val2017.json"
    out = Path(args.out or root / f"person_detection_results/{args.det.replace('_person', '')}_val2017.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    d = detector(args.det)
    model = init_detector(config_path(d["config"]), checkpoint_path(d["checkpoint"]),
                          device=args.device or default_device())
    model.cfg = adapt_mmdet_pipeline(model.cfg)

    coco = COCO(str(ann))
    img_ids = sorted(coco.getImgIds())
    dets = []
    for iid in tqdm(img_ids, desc="detect"):
        info = coco.loadImgs(iid)[0]
        res = inference_detector(model, str(root / "val2017" / info["file_name"]))
        p = res.pred_instances.cpu().numpy()
        for (x0, y0, x1, y1), s, l in zip(p.bboxes, p.scores, p.labels):
            if l == 0 and s >= args.score_thr:
                dets.append({"image_id": iid, "category_id": 1,
                             "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                             "score": float(s)})
    json.dump(dets, open(out, "w"))
    print(f"saved {len(dets)} boxes -> {out}")

    # person-box AP of the detector on val2017
    gt = COCO(str(root / "annotations/instances_val2017.json")) if (root / "annotations/instances_val2017.json").exists() else coco
    E = COCOeval(gt, gt.loadRes(str(out)), "bbox")
    E.params.catIds = [1]
    E.params.imgIds = img_ids
    E.evaluate(); E.accumulate(); E.summarize()
    print(f"Detector person AP = {E.stats[0]:.3f}")


if __name__ == "__main__":
    main()
