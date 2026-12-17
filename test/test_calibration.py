import cv2
import numpy as np
import pytest

from capture.core.calibration import GridView, calibrate, handedness, homography_error, normalized


def projected_view(frame_id, K, dist, rvec, tvec, cols=6, rows=4):
    view = GridView(frame_id, np.zeros((cols * rows, 2), np.float32), cols, rows)
    corners, _ = cv2.projectPoints(view.object_points(), np.array(rvec, float), np.array(tvec, float), K, dist)
    return GridView(frame_id, corners.reshape(-1, 2).astype(np.float32), cols, rows)


K = np.array([[950.0, 0, 338], [0, 948.0, 299], [0, 0, 1]])
DIST = np.array([-0.42, 0.19, 0, 0, 0])


def synthetic_views():
    rng = np.random.default_rng(0)
    views = []
    for i in range(15):
        rvec = rng.normal(0, 0.3, 3)
        tvec = [rng.uniform(-0.08, 0.0), rng.uniform(-0.06, 0.0), rng.uniform(0.3, 0.45)]
        views.append(projected_view(i, K, DIST, rvec, tvec))
    return views


def test_perfect_grid_fits_a_homography():
    view = synthetic_views()[0]
    assert homography_error(GridView(0, view.corners, 6, 4)) < 15   # with distortion, still a near-plane


def test_mirrored_labelling_is_normalized():
    view = synthetic_views()[0]
    mirrored = GridView(0, view.corners.reshape(4, 6, 2)[::-1].reshape(-1, 2).copy(), 6, 4)
    assert handedness(view) == -handedness(mirrored)
    assert handedness(normalized(mirrored)) == handedness(normalized(view)) > 0


def test_calibrate_recovers_the_intrinsics_and_drops_a_bad_view():
    views = [normalized(v) for v in synthetic_views()]
    bad = views[3]
    views[3] = GridView(bad.frame_id, bad.corners + np.random.default_rng(1).normal(0, 6, bad.corners.shape).astype(np.float32),
                        bad.cols, bad.rows)
    result = calibrate(views, (640, 480))
    assert [frame for frame, _ in result.dropped] == [3]
    k = result.intrinsics
    assert k.fx == pytest.approx(950, abs=2) and k.fy == pytest.approx(948, abs=2)
    assert k.cx == pytest.approx(338, abs=2) and k.cy == pytest.approx(299, abs=2)
    assert k.distortion[0] == pytest.approx(-0.42, abs=0.02) and k.distortion[2:] == (0.0, 0.0, 0.0)
    assert result.rms_px < 0.05
