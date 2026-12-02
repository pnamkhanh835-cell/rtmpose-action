"""Params, FLOPs and pure-network latency of each pose model (accuracy–complexity trade-off).

Latency = forward pass of the network only (model._forward on a random tensor), batch 1,
after warm-up, with CUDA synchronisation. End-to-end FPS (with detector, pre/post-processing)
is measured separately by tools/benchmark_pipeline.py.

  python tools/benchmark_speed.py --device cuda:0
  python tools/benchmark_speed.py --device cpu --iters 50
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT, config_path, load_registry, mmpose_root, pose_model  # noqa: E402

DEFAULT = ["hm_res50", "hm_hrnet_w32", "simcc_res50", "rtmpose_t", "rtmpose_s", "rtmpose_m",
           "rtmpose_l", "rtmpose_m_aic_384"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from mmengine.analysis import get_model_complexity_info
    from mmpose.apis import init_model

    # mmpose resolves dataset metainfo ('configs/_base_/datasets/coco.py') relative to its repo root
    import os
    os.chdir(mmpose_root())
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA not available; use --device cpu")
    hw = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.processor() or platform.machine()
    out = Path(args.out or PROJECT_ROOT / f"results/speed_{'gpu' if 'cuda' in args.device else 'cpu'}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.models:
        m = pose_model(key)
        h, w = m["input_size"]
        model = init_model(config_path(m["config"]), checkpoint=None, device=args.device)
        model.eval()
        fwd = model._forward
        # get_model_complexity_info calls model.forward; route it to the tensor-mode forward
        model.forward = fwd
        info = get_model_complexity_info(model, (3, h, w), show_table=False, show_arch=False)
        x = torch.randn(1, 3, h, w, device=args.device)
        times = []
        with torch.no_grad():
            for i in range(args.warmup + args.iters):
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                fwd(x)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= args.warmup:
                    times.append((time.perf_counter() - t0) * 1e3)
        row = {"model": key, "family": m["family"], "input": f"{h}x{w}",
               "params_M": round(info["params"] / 1e6, 2), "GFLOPs": round(info["flops"] / 1e9, 2),
               "latency_ms_mean": round(float(np.mean(times)), 2),
               "latency_ms_p95": round(float(np.percentile(times, 95)), 2),
               "fps_network": round(1000 / float(np.mean(times)), 1),
               "ref_ap": m.get("ref_ap"), "device": args.device, "hardware": hw}
        print(row)
        rows.append(row)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
