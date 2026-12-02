"""Make the figures/tables for the report from the CSV files in results/.

  python tools/plot_results.py
Outputs: results/figures/*.png and results/tables.md (markdown tables to paste in the report).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.common import PROJECT_ROOT  # noqa: E402

R = PROJECT_ROOT / "results"
FIG = R / "figures"


def md(df: pd.DataFrame, title: str) -> str:
    return f"\n### {title}\n\n" + df.to_markdown(index=False) + "\n"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = ["# Result tables (auto-generated)\n"]

    coco = R / "coco_results.csv"
    speed = next((p for p in [R / "speed_gpu.csv", R / "speed_cpu.csv"] if p.exists()), None)
    if coco.exists():
        c = pd.read_csv(coco).drop_duplicates("name", keep="last")
        cols = ["name", "family", "input_size", "bbox", "flip", "AP", "AP .5", "AP .75", "AP (M)", "AP (L)", "AR", "ref_ap"]
        for g, df in c.groupby("group"):
            out.append(md(df[cols], g))
        if speed is not None:
            s = pd.read_csv(speed)
            e0 = c[c.group == "E0_baseline_vs_rtmpose"].merge(s, on="model", how="inner")
            if len(e0):
                fig, ax = plt.subplots(figsize=(6, 4.2))
                for fam, d in e0.groupby("family_x"):
                    ax.scatter(d.latency_ms_mean, d.AP * 100, s=d.GFLOPs * 25 + 20, label=fam, alpha=.8)
                    for _, r in d.iterrows():
                        ax.annotate(r.model, (r.latency_ms_mean, r.AP * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")
                ax.set_xlabel(f"Network latency (ms, batch 1, {s.hardware.iloc[0]})")
                ax.set_ylabel("COCO val2017 AP (%) — GT boxes")
                ax.set_title("Accuracy–speed trade-off (marker size ∝ GFLOPs)")
                ax.grid(alpha=.3); ax.legend(fontsize=7)
                fig.tight_layout(); fig.savefig(FIG / "ap_vs_latency.png", dpi=160); plt.close(fig)
                out.append(md(e0[["model", "family_x", "params_M", "GFLOPs", "latency_ms_mean", "fps_network", "AP"]]
                              .rename(columns={"family_x": "family"}), "Accuracy vs complexity"))
    if speed is not None and not coco.exists():
        out.append(md(pd.read_csv(speed), "Speed"))

    pipe = R / "pipeline_fps.csv"
    if pipe.exists():
        p = pd.read_csv(pipe)
        out.append(md(p, "End-to-end pipeline FPS (skip-frame detection)"))
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for pose, d in p.groupby("pose"):
            ax.plot(d.det_interval, d.fps, marker="o", label=pose)
        ax.set_xlabel("Detection interval K (detector every K frames)"); ax.set_ylabel("FPS")
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "fps_vs_det_interval.png", dpi=160); plt.close(fig)

    act = R / "action_experiments.csv"
    if act.exists():
        a = pd.read_csv(act)
        for g, df in a.groupby("group"):
            out.append(md(df.drop(columns=[c for c in df.columns if c.startswith("f1_")]), g))
        w = a[a.group.isin(["A2_window", "A2_window_rules"])]
        if len(w):
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            for m, d in w.groupby("model"):
                ax.plot(d.window, d.macro_f1, marker="o", label=m)
            ax.set_xlabel("Window size W (frames)"); ax.set_ylabel("Macro-F1 (person-wise CV)")
            ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "f1_vs_window.png", dpi=160); plt.close(fig)
        f1cols = [c for c in a.columns if c.startswith("f1_")]
        a1 = a[a.group == "A1_classifier"]
        if len(a1) and f1cols:
            ax = a1.set_index("model")[f1cols].T.plot.bar(figsize=(6.5, 3.8), rot=20)
            ax.set_ylabel("F1 per class"); ax.grid(alpha=.3, axis="y")
            plt.tight_layout(); plt.savefig(FIG / "per_class_f1.png", dpi=160); plt.close()

    jit = R / "filter_jitter.csv"
    if jit.exists():
        out.append(md(pd.read_csv(jit), "Filter jitter vs lag"))

    (R / "tables.md").write_text("".join(out), encoding="utf-8")
    print("figures ->", FIG, "\ntables ->", R / "tables.md")


if __name__ == "__main__":
    main()
