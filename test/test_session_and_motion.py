import numpy as np
import pytest

from fakes import FakeClock, FakeMover, MemorySink
from capture.core.geometry import look_at
from capture.core.model import CapturedFrame, CaptureFailure
from capture.core.motion import RollSearchMover, roll_about_optical_axis
from capture.core.session import ScanSession


class ScriptedCapturer:
    """Returns pre-defined outcomes in order."""

    def __init__(self, clock, outcomes, duration_s=0.7):
        self.clock, self.outcomes, self.duration = clock, list(outcomes), duration_s

    def capture(self):
        self.clock.advance(self.duration)
        return self.outcomes.pop(0)


def frame(T):
    return CapturedFrame(np.zeros((2, 2, 3), np.uint8), 0.0, T)


@pytest.fixture
def views():
    return [look_at(np.array([0.3 * np.cos(a), 0.3 * np.sin(a), 0.3]), np.zeros(3)) for a in np.linspace(0, 3, 4)]


def test_all_views_captured(views):
    clock, sink = FakeClock(), MemorySink()
    capturer = ScriptedCapturer(clock, [frame(T) for T in views])
    summary = ScanSession(FakeMover(clock, duration_s=2.0), capturer, sink, clock, lambda *a: None).run(views)
    assert summary.captured == 4 and summary.planned == 4 and not summary.failures
    assert len(sink.frames) == 4
    assert summary.motion_time_s == pytest.approx(8.0)
    assert summary.capture_time_s == pytest.approx(2.8)
    assert summary.total_time_s == pytest.approx(10.8)


def test_unreachable_and_failed_captures_are_recorded(views):
    clock, sink = FakeClock(), MemorySink()
    unreachable = {id(views[1])}
    mover = FakeMover(clock, reachable=lambda T: id(T) not in unreachable)
    capturer = ScriptedCapturer(clock, [frame(views[0]), CaptureFailure("no image"), frame(views[3])])
    progress = []
    summary = ScanSession(mover, capturer, sink, clock, lambda i, n, s: progress.append(s)).run(views)
    assert summary.captured == 2
    assert [(f.view_index, f.reason) for f in summary.failures] == [(1, "unreachable or motion failed"),
                                                                    (2, "no image")]
    assert sink.failures == summary.failures
    assert progress[0] == "captured" and progress[1].startswith("skipped")


def test_roll_keeps_viewing_direction(pose):
    rolled = roll_about_optical_axis(pose, 90)
    assert np.allclose(rolled[:3, 3], pose[:3, 3])
    assert np.allclose(rolled[:3, 2], pose[:3, 2])
    assert np.allclose(rolled[:3, 0], pose[:3, 1])  # new x = old y after +90°


def test_roll_search_tries_in_order_and_stops(pose):
    target = roll_about_optical_axis(pose, -90)
    inner = FakeMover(FakeClock(), reachable=lambda T: np.allclose(T, target))
    mover = RollSearchMover(inner, rolls_deg=(0, 90, -90, 180))
    assert mover.move_camera_to(pose)
    assert len(inner.requests) == 3  # 0°, 90°, then −90° succeeds; 180° never tried
    assert np.allclose(mover.last_reached, target)


def test_roll_search_gives_up(pose):
    mover = RollSearchMover(FakeMover(FakeClock(), reachable=lambda T: False), rolls_deg=(0, 180))
    assert not mover.move_camera_to(pose)
    assert mover.last_reached is None


class RecordingParker:
    def __init__(self, log, ok=True):
        self.log, self.ok = log, ok

    def park(self):
        self.log.append("park")
        return self.ok


def test_parks_before_and_after_with_prompt_in_between(views):
    clock, sink, log = FakeClock(), MemorySink(), []
    capturer = ScriptedCapturer(clock, [frame(T) for T in views])
    mover = FakeMover(clock)
    session = ScanSession(mover, capturer, sink, clock, lambda i, n, s: log.append("view"),
                          parker=RecordingParker(log), before_views=lambda: log.append("prompt"))
    summary = session.run(views)
    assert log == ["park", "prompt", "view", "view", "view", "view", "park"]
    assert summary.captured == 4
    assert summary.motion_time_s == pytest.approx(8.0)  # parking not counted


def test_park_failure_aborts_before_any_view(views):
    clock, log = FakeClock(), []
    mover = FakeMover(clock)
    session = ScanSession(mover, ScriptedCapturer(clock, []), MemorySink(), clock,
                          parker=RecordingParker(log, ok=False))
    with pytest.raises(RuntimeError, match="park"):
        session.run(views)
    assert mover.requests == []


def test_parks_again_when_scan_is_interrupted(views):
    clock, log = FakeClock(), []

    class Exploding:
        def capture(self):
            raise KeyboardInterrupt

    session = ScanSession(FakeMover(clock), Exploding(), MemorySink(), clock, parker=RecordingParker(log))
    with pytest.raises(KeyboardInterrupt):
        session.run(views)
    assert log == ["park", "park"]


def test_stops_in_place_when_the_camera_is_lost(views):
    clock, sink, log, progress = FakeClock(), MemorySink(), [], []
    mover = FakeMover(clock)
    outcomes = [frame(views[0]), CaptureFailure("no image"), CaptureFailure("no image")]
    session = ScanSession(mover, ScriptedCapturer(clock, outcomes), sink, clock,
                          lambda i, n, s: progress.append(s), parker=RecordingParker(log),
                          stop_after_failed_captures=2)
    summary = session.run(views)
    assert summary.stopped and "camera" in summary.stopped
    assert len(mover.requests) == 3  # the 4th view is never visited
    assert log == ["park"]  # parked before the scan, but not after it stopped
    assert summary.captured == 1 and len(summary.failures) == 2
    assert summary.to_dict()["stopped"] == summary.stopped


def test_single_missing_images_do_not_stop_the_scan(views):
    clock = FakeClock()
    outcomes = [CaptureFailure("no image"), frame(views[1]), CaptureFailure("no image"), frame(views[3])]
    summary = ScanSession(FakeMover(clock), ScriptedCapturer(clock, outcomes), MemorySink(), clock,
                          lambda *a: None, stop_after_failed_captures=2).run(views)
    assert not summary.stopped and summary.captured == 2


def _route_steps(n):
    from capture.core.route import RouteStep

    return [RouteStep(i, 0, None, {"1_Joint": 0.47 * i, "5_Joint": 2.85}) for i in range(n)]


def _scene(seed):
    """A textured 480x640 image; another seed = the camera looks elsewhere."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (12, 16, 3)).astype(np.uint8)
    return np.kron(small, np.ones((40, 40, 1), np.uint8))


def test_image_change_tells_a_moved_camera_from_noise():
    from capture.core.motion_check import image_change

    a = _scene(1)
    noisy = np.clip(a.astype(int) + np.random.default_rng(0).integers(-6, 7, a.shape), 0, 255).astype(np.uint8)
    assert image_change(a, noisy) < 1.0  # same view, sensor noise
    assert image_change(a, _scene(2)) > 20  # the camera looks elsewhere


def test_stops_in_place_when_the_real_arm_does_not_move():
    clock, sink, log = FakeClock(), MemorySink(), []
    steps = _route_steps(4)
    still = _scene(1)  # the arm stands still: every image the same
    outcomes = [CapturedFrame(_scene(0), 0.0, np.eye(4)), CapturedFrame(still, 0.0, np.eye(4)),
                CapturedFrame(still, 0.0, np.eye(4))]
    mover = FakeMover(clock)
    session = ScanSession(mover, ScriptedCapturer(clock, outcomes), sink, clock, lambda *a: None,
                          parker=RecordingParker(log), min_image_change=2.0)
    summary = session.run(steps)
    # views 1 and 2 differ (the arm moved); view 3 is identical to view 2 after a 0.47 rad move
    assert "did not move" in summary.stopped and "view 3/4" in summary.stopped
    assert summary.captured == 2 and len(sink.frames) == 2  # the unchanged image is not stored
    assert len(mover.requests) == 3 and log == ["park"]  # stopped in place, not parked


def test_a_moving_arm_or_a_tiny_move_is_not_flagged():
    clock = FakeClock()
    steps = _route_steps(3)
    moving = [CapturedFrame(_scene(i), 0.0, np.eye(4)) for i in range(3)]
    summary = ScanSession(FakeMover(clock), ScriptedCapturer(clock, moving), MemorySink(), clock,
                          lambda *a: None, min_image_change=2.0).run(steps)
    assert not summary.stopped and summary.captured == 3

    from capture.core.route import RouteStep
    tiny = [RouteStep(i, 0, None, {"1_Joint": 0.01 * i}) for i in range(3)]  # below min_move_rad
    same = [CapturedFrame(_scene(1), 0.0, np.eye(4)) for _ in range(3)]
    summary = ScanSession(FakeMover(clock), ScriptedCapturer(clock, same), MemorySink(), clock,
                          lambda *a: None, min_image_change=2.0).run(tiny)
    assert not summary.stopped and summary.captured == 3


def test_check_motion_tool_flags_a_scan_where_the_arm_stood_still(tmp_path, capsys):
    from capture.core.dataset_writer import DatasetWriter
    from capture.core.image_io import Cv2ImageWriter
    from capture.core.model import Intrinsics
    from capture.tools.check_motion import main

    w = DatasetWriter(tmp_path / "scan", Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480), Cv2ImageWriter())
    images = [_scene(0), _scene(1), _scene(1)]  # the arm moved once, then stood still
    for i, image in enumerate(images):
        w.add_frame(CapturedFrame(image, float(i), np.eye(4), {"1_Joint": 0.47 * i}))
    main([str(tmp_path / "scan")])
    lines = capsys.readouterr().out.splitlines()
    assert "did not move" not in lines[1] and "did not move" in lines[2]
