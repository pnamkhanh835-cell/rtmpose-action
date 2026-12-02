"""Unit tests that run without mmpose / GPU:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtmaction.action_dataset import build_dataset, load_clips  # noqa: E402
from rtmaction.classifiers import cross_validate  # noqa: E402
from rtmaction.features import ACTIONS, window_feature_names  # noqa: E402
from rtmaction.filters import EMAFilter, OneEuroFilter, filter_sequence, jitter  # noqa: E402
from rtmaction.geometry import compute_angles, joint_angle, normalize_keypoints  # noqa: E402
from rtmaction.synthetic import TEMPLATES, write_dataset  # noqa: E402


def test_joint_angle_basic():
    assert joint_angle([1, 0], [0, 0], [0, 1]) == pytest.approx(90)
    assert joint_angle([1, 0], [0, 0], [-1, 0]) == pytest.approx(180)
    assert joint_angle([1, 1], [0, 0], [1, 1]) == pytest.approx(0, abs=1e-4)
    assert np.isnan(joint_angle([0, 0], [0, 0], [1, 1]))


def test_template_angles():
    s = np.ones(17)
    stand = compute_angles(TEMPLATES["standing"](), s)
    assert stand["l_knee"] > 170 and stand["l_elbow"] > 160
    sit = compute_angles(TEMPLATES["sitting"](), s)
    assert 85 < sit["l_hip"] < 95 and 95 < sit["l_knee"] < 105
    sq = compute_angles(TEMPLATES["squatting"](), s)
    assert sq["l_knee"] < 70


def test_low_score_gives_nan():
    s = np.ones(17); s[13] = 0.1  # left knee
    a = compute_angles(TEMPLATES["standing"](), s)
    assert np.isnan(a["l_knee"]) and np.isnan(a["l_hip"]) and np.isfinite(a["r_knee"])


def test_normalization_invariance():
    k, s = TEMPLATES["standing"](), np.ones(17)
    a = normalize_keypoints(k, s)
    b = normalize_keypoints(k * 2.5 + np.array([100, -40]), s)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_filters_reduce_jitter_and_handle_nan():
    rng = np.random.default_rng(0)
    seq = np.repeat(TEMPLATES["standing"]()[None], 200, 0) + rng.normal(0, 3, (200, 17, 2))
    raw = jitter(seq)
    assert jitter(filter_sequence(seq, "ema", alpha=0.3)) < 0.5 * raw
    assert jitter(filter_sequence(seq, "oneeuro")) < 0.8 * raw
    for f in (EMAFilter(0.5), OneEuroFilter()):
        f(np.zeros((17, 2)))
        x = np.ones((17, 2)); x[3] = np.nan
        out = f(x)
        assert np.isfinite(out).all()


def test_end_to_end_synthetic(tmp_path):
    write_dataset(tmp_path, clips_per_action=2)
    clips = load_clips(tmp_path)
    assert len(clips) == 4 * len(ACTIONS) * 2
    data = build_dataset(clips, "both", window=16, stride=8, filter_name="oneeuro", with_rule_inputs=True)
    assert data["X"].shape[1] == len(window_feature_names("both"))
    _, m_rules = cross_validate(data, "rules")
    _, m_rf = cross_validate(data, "rf", split="person", folds=4)
    # synthetic poses are clean: both should be well above chance (0.2)
    assert m_rules["accuracy"] > 0.8, m_rules
    assert m_rf["accuracy"] > 0.9, m_rf
