"""read_arm against a stand-in arm (no serial port, no pymycobot needed)."""

import pytest

from capture.tools import read_arm


class FakeArm:
    def __init__(self, radians=(0.043, -2.612, -3.051, 0.716, -0.026, 1.939), moves=True):
        self.r, self.moves, self.calls = list(radians), moves, []

    def get_radians(self):
        return list(self.r)

    def send_angle(self, servo, degrees, speed):
        self.calls.append(("send_angle", servo, round(degrees, 3)))
        if self.moves:
            self.r[servo - 1] = degrees * 3.141592653589793 / 180

    def set_servo_calibration(self, servo):
        self.calls.append(("calibrate", servo))
        self.r[servo - 1] = 0.0

    def is_all_servo_enable(self):
        return 1

    def get_error_information(self):
        return 0

    def is_servo_enable(self, i):
        return 1  # no get_servo_status: like the robot's pymycobot


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(read_arm.time, "sleep", lambda s: None)


def run(argv, arm):
    read_arm.main(argv, arm_factory=lambda port, baud: arm)


def test_prints_the_angles_as_a_park_pose_with_the_jetcobot_names(capsys):
    run([], FakeArm())
    out = capsys.readouterr().out
    assert "    2_Joint: -2.6120" in out and "--goto-joints \"1_Joint=0.0430," in out


def test_status_survives_queries_the_arm_does_not_offer(capsys):
    run(["--status"], FakeArm())
    out = capsys.readouterr().out
    assert "servo status (0 = ok): not available" in out and "servo 1 (1_Joint) powered: 1" in out
    assert "3_Joint: -3.0510" in out


def test_move_reports_whether_the_servo_got_there(capsys):
    run(["--move", "5=0.2"], FakeArm())
    assert "-> reached" in capsys.readouterr().out
    stuck = FakeArm(moves=False)
    run(["--move", "5=0.2"], stuck)
    assert "did NOT reach it" in capsys.readouterr().out and stuck.calls == [("send_angle", 5, 11.459)]


def test_set_zero_only_after_yes(capsys):
    arm = FakeArm()
    read_arm.set_zero(arm, read_arm.JETCOBOT_ARM_JOINTS, "2,3", confirm=lambda prompt: "no")
    assert arm.calls == [] and "nothing changed" in capsys.readouterr().out
    read_arm.set_zero(arm, read_arm.JETCOBOT_ARM_JOINTS, "2,3", confirm=lambda prompt: "yes")
    assert arm.calls == [("calibrate", 2), ("calibrate", 3)] and arm.r[1] == arm.r[2] == 0.0


def test_only_one_action_at_a_time():
    with pytest.raises(SystemExit):
        read_arm.parse_args(["--status", "--move", "5=0.2"])
