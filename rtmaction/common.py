"""Shared helpers: model registry, paths, checkpoint download."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def mmpose_root() -> Path:
    root = Path(os.environ.get("MMPOSE_ROOT", PROJECT_ROOT / "third_party" / "mmpose"))
    if not (root / "tools" / "test.py").exists():
        raise FileNotFoundError(
            f"mmpose repo not found at {root}. Clone it (see README) or set MMPOSE_ROOT."
        )
    return root


def load_registry() -> dict:
    with open(PROJECT_ROOT / "configs" / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_path(rel: str) -> str:
    return str(mmpose_root() / rel)


def checkpoint_path(url: str, download: bool = True) -> str:
    """Return the local path of a checkpoint, downloading it once if needed."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    dst = CKPT_DIR / url.rsplit("/", 1)[-1]
    if not dst.exists():
        if not download:
            raise FileNotFoundError(dst)
        print(f"[download] {url}")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    return str(dst)


def pose_model(key: str) -> dict:
    reg = load_registry()["pose_models"]
    if key not in reg:
        raise KeyError(f"Unknown pose model '{key}'. Choices: {list(reg)}")
    m = dict(reg[key])
    m["key"] = key
    return m


def detector(key: str) -> dict:
    reg = load_registry()["detectors"]
    m = dict(reg[key])
    m["key"] = key
    return m
