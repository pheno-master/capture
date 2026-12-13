#!/usr/bin/env bash
# Start everything the capture script needs, in one tmux session.
#
#   ./start_robot.sh          start (or re-attach to) the session
#   ./start_robot.sh stop     stop everything (--stop works too)
#
# Windows (switch with Ctrl-b then the number; detach with Ctrl-b d):
#   0 moveit   MoveIt + simulated arm (demo.launch.py, no RViz)
#   1 driver   bridge from MoveIt's joint states to the real servos
#   2 camera   usb_cam
#   3 tf       camera optical frame + scan_world (z up, for the ceiling mount)
#   4 scan     a sourced shell in the workspace, ready for the capture script

SESSION=robot

# --- settings: adjust to your setup ------------------------------------------
DRIVER=sync_plan                 # or sync_plan_nx: the one that worked in the smoke test
GRIPPER=100                      # gripper opening set before the driver starts (0-100, 100 = open); empty = leave as is
ARM_PORT=/dev/ttyUSB0            # serial port and baud rate of the arm (same as jetcobot_driver's defaults)
ARM_BAUD=1000000
VIDEO_DEVICE=/dev/video0
ROS_DOMAIN=""                    # set a number (e.g. 0) only if your terminals need it
CONFIG=~/jetcobot_ws/src/capture/config/scan.yaml
# -----------------------------------------------------------------------------

SETUP="source /opt/ros/humble/setup.bash && source ~/jetcobot_colcon_ws/install/setup.bash && source ~/jetcobot_ws/install/setup.bash"
if [ -n "$ROS_DOMAIN" ]; then
  SETUP="$SETUP && export ROS_DOMAIN_ID=$ROS_DOMAIN"
fi

# Wait until a topic exists (asks the network directly, not the ros2 daemon). Discovery gets 3 s each
# try: with the default ~0.5 s it kept missing /joint_states on a Jetson that is on two networks.
wait_for_topic() {
  echo "until ros2 topic list --no-daemon --spin-time 3 2>/dev/null | grep -qx '$1'; do echo 'waiting for $1 ...'; sleep 1; done"
}

case "$1" in
  ""|start) ;;
  stop|--stop) ;;
  *) echo "unknown option '$1'. Usage: $0 [stop]"; exit 1;;
esac

if [ "$1" = "stop" ] || [ "$1" = "--stop" ]; then
  tmux kill-session -t "$SESSION" 2>/dev/null && echo "stopped session '$SESSION'" || echo "no session '$SESSION' running"
  exit 0
fi

if ! command -v tmux >/dev/null; then
  echo "tmux is not installed: sudo apt install tmux"
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' is already running: attaching"
  exec tmux attach -t "$SESSION"
fi

run() {  # run <window> <command>: open a window and type the command into it
  tmux new-window -t "$SESSION" -n "$1"
  tmux send-keys -t "$SESSION:$1" "$SETUP && $2" C-m
}

# 0: MoveIt (simulated arm, joint states, move_group)
tmux new-session -d -s "$SESSION" -n moveit
tmux send-keys -t "$SESSION:moveit" "$SETUP && ros2 launch jetcobot_moveit demo.launch.py use_rviz:=false" C-m

# 1: driver, started once MoveIt publishes joint states.
#    The driver sends the real arm to wherever MoveIt's simulated arm is. MoveIt starts at its own
#    default pose, not where the real arm is, so starting the driver straight away made the real arm
#    jump there without a planned path (into the shelf). So first the real arm's angles are read and
#    MoveIt's simulated arm is set there directly, without planning (--set-sim-joints; MoveIt planning
#    refused some real poses). Nothing real moves: the driver is not running yet, and --set-sim-joints
#    refuses to run while any program holds the arm's port.
#    Success is judged by its "simulated arm set" line, not its exit code: ROS sometimes aborts while
#    shutting down after the work is done.
#    The driver only starts if that worked; then both arms agree and nothing jumps.
GRIPPER_CMD=""
if [ -n "$GRIPPER" ]; then
  # Sets the gripper through pymycobot, the library jetcobot_driver itself uses.
  # It needs the serial port, so it runs before the driver takes the port over;
  # the driver only moves the six arm joints, so the gripper keeps this opening.
  GRIPPER_CMD="python3 -c \"import time; from pymycobot.mycobot import MyCobot; mc = MyCobot('$ARM_PORT', $ARM_BAUD); time.sleep(1.0); mc.set_gripper_value($GRIPPER, 50); time.sleep(3.0); print('gripper set to $GRIPPER, arm reports', mc.get_gripper_value())\"; "
fi
READ_ARM_CMD="python3 -c \"import time; from pymycobot.mycobot import MyCobot; mc = MyCobot('$ARM_PORT', $ARM_BAUD); time.sleep(1.0); r = next((v for v in ((time.sleep(0.2), mc.get_radians())[1] for _ in range(25)) if isinstance(v, list) and len(v) == 6), None); print(','.join('%d_Joint=%.4f' % (i + 1, x) for i, x in enumerate(r)) if r else '')\""
ALIGN_CMD="POSE=\$($READ_ARM_CMD) && [ -n \"\$POSE\" ] && echo \"real arm: \$POSE\" && ros2 run capture scan --config $CONFIG --set-sim-joints \"\$POSE\" --arm-port $ARM_PORT 2>&1 | tee /dev/stderr | grep -q 'simulated arm set'"
run driver "$(wait_for_topic /joint_states) && sleep 5 && ${GRIPPER_CMD}if $ALIGN_CMD; then echo 'MoveIt matches the real arm: starting $DRIVER'; ros2 run jetcobot_driver $DRIVER; else echo 'could not read the real arm or move MoveIt to it: the driver was NOT started, the arm will not move. Check the arm power and cable, then ./start_robot.sh stop and start again.'; fi"

# 2: camera
run camera "ros2 run usb_cam usb_cam_node_exe --ros-args -p video_device:=$VIDEO_DEVICE"

# 3: tf frames
#    camera_link -> camera_optical_frame: ROS optical convention (+z forward, +y down).
#    base_link -> scan_world: 180 deg about x. With the arm hanging from the ceiling,
#    base_link's z points to the floor; scan_world's z points up, so the view plan
#    ("elevation above the plant") keeps its meaning. Use base_frame: scan_world.
run tf "ros2 run tf2_ros static_transform_publisher --roll -1.5708 --yaw -1.5708 --frame-id camera_link --child-frame-id camera_optical_frame & ros2 run tf2_ros static_transform_publisher --roll 3.14159265 --frame-id base_link --child-frame-id scan_world; wait"

# 4: scan shell (nothing runs automatically)
run scan "cd ~/jetcobot_ws && clear && cat <<'EOF'
Robot environment is starting in windows 0-3 (Ctrl-b 0..3 to check them).

  ros2 node list --no-daemon                   # expect move_group, mycobot_receiver, usb_cam, ...
  ros2 run tf2_ros tf2_echo scan_world camera_optical_frame

  ros2 run capture scan --config $CONFIG --reach-map
  ros2 run capture scan --config $CONFIG --check-reach
  ros2 run capture scan --config $CONFIG
EOF"

tmux select-window -t "$SESSION:scan"
exec tmux attach -t "$SESSION"
