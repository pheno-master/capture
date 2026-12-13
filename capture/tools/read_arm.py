"""Talk to the real JetCobot directly over its serial port: read the joint
angles, check the servos, move or recalibrate single servos, release or lock
the arm, set the gripper.

MoveIt only simulates the arm, so this is the one tool that shows where the
REAL arm is. It needs the serial port to itself: stop the driver first
(`tmux send-keys -t robot:driver C-c`) and make sure nothing else holds it
(`sudo fuser -v /dev/ttyUSB0` prints nothing).

  ros2 run capture read_arm                     # angles, printed as a park pose
  ros2 run capture read_arm --watch             # angles every 0.5 s while you move the arm by hand
  ros2 run capture read_arm --status            # error state of each servo, plus the angles
  ros2 run capture read_arm --move 5=0.2        # turn ONE servo (5) to 0.2 rad, report where it got
  ros2 run capture read_arm --set-zero 2,3      # recalibrate: current position of servos 2,3 becomes their zero
  ros2 run capture read_arm --release           # servos go limp (HOLD THE ARM: it drops)
  ros2 run capture read_arm --lock              # servos hold the current pose again
  ros2 run capture read_arm --open-gripper      # or --gripper 0-100

Joint names are the JetCobot's (core.config.JETCOBOT_ARM_JOINTS), in servo
order 1-6. The driver sends joint positions in radians unchanged, so the
values printed here can go straight into park.joints or --goto-joints.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Callable, Sequence

from ..core.config import JETCOBOT_ARM_JOINTS

DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 1000000


def connect(port: str, baud: int):
    """The real arm, through pymycobot (imported here, so the rest runs without it)."""
    from pymycobot.mycobot import MyCobot

    mc = MyCobot(port, baud)
    time.sleep(0.5)
    return mc


def read_radians(mc, tries: int = 10) -> list[float]:
    """get_radians() sometimes returns nothing or -1 right after connecting; retry."""
    for _ in range(tries):
        values = mc.get_radians()
        if isinstance(values, list) and len(values) == 6:
            return values
        time.sleep(0.1)
    raise RuntimeError("the arm did not report its angles: is the port right, and the driver stopped?")


def set_gripper(mc, value: int, speed: int = 50) -> None:
    """Set the gripper opening, 0-100 (100 = fully open)."""
    if not 0 <= value <= 100:
        sys.exit("gripper value must be between 0 and 100")
    mc.set_gripper_value(value, speed)
    time.sleep(1.5)  # let it finish moving before the port is released
    print(f"gripper set to {value} (arm reports {mc.get_gripper_value()})")


def _ask(mc, label: str, method: str, *args) -> None:
    """Print one status query; firmware and pymycobot versions differ in what they offer,
    so a missing or failing query is reported instead of stopping the others."""
    try:
        print(f"  {label}: {getattr(mc, method)(*args)}")
    except Exception as e:  # noqa: BLE001
        print(f"  {label}: not available ({type(e).__name__})")


def print_status(mc, names: Sequence[str]) -> None:
    """Why the arm may ignore commands: a servo switched off, an error code
    (1-6: that joint is past its limit; 16-19: collision protection), or a
    servo that is not where it was sent."""
    print("arm status:")
    _ask(mc, "all servos powered (1 = yes)", "is_all_servo_enable")
    _ask(mc, "error information (0 = none, 1-6 = joint past its limit, 16-19 = collision protection)",
         "get_error_information")
    _ask(mc, "servo status (0 = ok)", "get_servo_status")
    for i, name in enumerate(names, start=1):
        _ask(mc, f"servo {i} ({name}) powered", "is_servo_enable", i)
    print("angles (rad):")
    for name, value in zip(names, read_radians(mc)):
        print(f"  {name}: {value:+.4f}")


def _servo_numbers(spec: str) -> list[int]:
    servos = list(range(1, 7)) if spec == "all" else sorted({int(v) for v in spec.split(",")})
    if any(not 1 <= s <= 6 for s in servos):
        sys.exit("servo numbers must be 1-6, e.g. 2,3 or all")
    return servos


def move_one_joint(mc, names: Sequence[str], spec: str, speed: int = 30, wait_s: float = 4.0) -> None:
    """Send ONE servo to an angle (the others hold), then report where it got.
    Tells a servo that cannot turn (e.g. held by a cable) from one that never gets commands."""
    try:
        servo_text, value_text = spec.split("=")
        servo, target = int(servo_text), float(value_text)
    except ValueError:
        sys.exit("--move needs SERVO=RAD, e.g. --move 5=0.2")
    if not 1 <= servo <= 6:
        sys.exit("--move: the servo number must be 1-6")
    name = names[servo - 1]
    before = read_radians(mc)[servo - 1]
    print(f"servo {servo} ({name}): {before:+.4f} rad, sending {target:+.4f} rad ...")
    mc.send_angle(servo, math.degrees(target), speed)
    time.sleep(wait_s)
    after = read_radians(mc)[servo - 1]
    missing = target - after
    print(f"servo {servo} ({name}): now {after:+.4f} rad (moved {after - before:+.4f}, still {missing:+.4f} to go)")
    print("  -> reached" if abs(missing) < 0.05 else
          "  -> did NOT reach it: something holds the joint (cable?) or the servo ignores the command")
    _ask(mc, "error information", "get_error_information")


def set_zero(mc, names: Sequence[str], spec: str, confirm: Callable[[str], str] = input) -> None:
    """Recalibrate: make each given servo's CURRENT position its zero. Only for
    when the readings no longer match the arm. The arm must be at its zero pose
    first (that joint straight, its two halves lined up, e.g. at the zero mark),
    or every planned pose will be off by the same error from then on."""
    servos = _servo_numbers(spec)
    before = read_radians(mc)
    print("current readings: " + ", ".join(f"{names[s - 1]}={before[s - 1]:+.4f}" for s in servos))
    answer = confirm(f"Is every one of these joints ({', '.join(names[s - 1] for s in servos)}) exactly at its "
                     "zero position now? Type 'yes' to set their zero here: ")
    if answer.strip().lower() != "yes":
        print("nothing changed")
        return
    for s in servos:
        mc.set_servo_calibration(s)
        time.sleep(0.3)
    time.sleep(0.5)
    after = read_radians(mc)
    print("new readings:     " + ", ".join(f"{names[s - 1]}={after[s - 1]:+.4f}" for s in servos))
    print("each should now be close to 0; if not, run --status and send the output")


def print_park(names: Sequence[str], radians: Sequence[float]) -> None:
    print("park:\n  enabled: true\n  wait_for_enter: true\n  joints:")
    for name, value in zip(names, radians):
        print(f"    {name}: {value:.4f}")
    print("--goto-joints \"" + ",".join(f"{n}={v:.4f}" for n, v in zip(names, radians)) + "\"")


def watch(mc, names: Sequence[str]) -> None:
    try:
        while True:
            print("  ".join(f"{n}={v:+.3f}" for n, v in zip(names, read_radians(mc))), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--watch", action="store_true", help="keep printing every 0.5 s (Ctrl+C to stop)")
    action.add_argument("--status", action="store_true", help="print the error state of each servo and the angles")
    action.add_argument("--move", metavar="SERVO=RAD", help="turn one servo (1-6) to an angle in radians and report")
    action.add_argument("--set-zero", metavar="SERVOS",
                        help="recalibrate: make the current position of these servos (e.g. 2,3 or all) their zero")
    action.add_argument("--release", action="store_true",
                        help="release all servos so the arm can be moved by hand. HOLD THE ARM: it will drop")
    action.add_argument("--lock", action="store_true", help="power the servos again so the arm holds its pose")
    action.add_argument("--open-gripper", action="store_true", help="open the gripper as far as it goes")
    action.add_argument("--gripper", type=int, metavar="0-100", help="set the gripper opening (0-100)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, arm_factory: Callable = connect) -> None:
    args = parse_args(argv)
    names = list(JETCOBOT_ARM_JOINTS)
    if args.release:
        input("The arm will go limp and fall under its own weight. Hold it, then press Enter... ")
    mc = arm_factory(args.port, args.baud)
    if args.release:
        mc.release_all_servos()
        print("servos released: move the arm by hand, then run with --lock (keep holding it)")
    elif args.lock:
        mc.power_on()
        print("servos powered: the arm holds its current pose")
    elif args.open_gripper or args.gripper is not None:
        set_gripper(mc, 100 if args.open_gripper else args.gripper)
    elif args.status:
        print_status(mc, names)
    elif args.move:
        move_one_joint(mc, names, args.move)
    elif args.set_zero:
        set_zero(mc, names, args.set_zero)
    elif args.watch:
        watch(mc, names)
    else:
        print_park(names, read_radians(mc))


if __name__ == "__main__":
    main()
