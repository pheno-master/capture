import numpy as np
import pytest

from capture.core.board_check import BoardObservation, summarize


def obs(normal, height):
    n = np.asarray(normal, float)
    return BoardObservation("scan", 0, n / np.linalg.norm(n), np.array([0.1, -0.2, height]))


def test_summary_of_consistent_planes():
    s = summarize([obs([0, 0, 1], -0.747), obs([0, 0, 1], -0.745), obs([0, 0, 1], -0.749)])
    assert s.frames == 3
    assert s.tilt_max_deg == pytest.approx(0, abs=1e-6)
    assert s.height_range_mm == pytest.approx(4.0)
    assert s.height_median_m == pytest.approx(-0.747)
    assert s.normal_from_vertical_deg == pytest.approx(0, abs=1e-6)


def test_summary_reports_tilt_between_frames():
    tilt = np.radians(2.0)
    s = summarize([obs([0, 0, 1], -0.7), obs([np.sin(tilt), 0, np.cos(tilt)], -0.7)])
    assert s.tilt_max_deg == pytest.approx(1.0, abs=0.01)
    assert s.normal_from_vertical_deg == pytest.approx(1.0, abs=0.01)


def test_summary_needs_observations():
    with pytest.raises(ValueError):
        summarize([])
