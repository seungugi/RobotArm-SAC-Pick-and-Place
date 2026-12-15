#!/usr/bin/env python3
"""Read arm joints, accept IK targets, and drive the physical servos."""

import math
import os
import yaml
import time
from typing import List, Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from .hardware_interface import FeetechBus, load_joint_config
from .control import NAMES, board_settings
from .observation import SURFACE
from .guards import backstop_safe
from .gripper_model import SimGripper
import numpy as np


# Largest accepted arm target distance from the measured pose, rad: one policy step
# (up to 0.19 rad for wrist_roll) planned from a command up to 0.05 rad ahead.
ARM_TARGET_JUMP = .25
LIMIT_CLIP_RAD = .03   # targets this close outside a joint limit are clipped, not refused
HOME_FRAME = "home"   # JointState.header.frame_id of policy_node homing targets
GRIPPER = "gripper"
# Encoder reading tolerance beyond a joint limit, rad (same as policy_node).
LIMIT_TOLERANCE = .025
from .real_settings import (
    ARM_PROFILE, JOINTS_PATH, REAL_ARM_PATH, apply_measured_config,
    STATES as JOINT_STATES_TOPIC, TARGETS as JOINT_TARGETS_TOPIC,
)
TORQUE_TOPIC = "/safety/torque_enable"
WRITE_SPEED = 32767
# STS3215 acceleration register (0-254; 254 = fastest ramp, the value LeRobot uses for SO-101).
# Override with servo_acceleration in joints.yaml. The old fixed 50 (about 7.7 rad/s^2) let a
# 0.1 s policy step cover only part of its planned motion.
DEFAULT_ACCELERATION = 254
WARNING_PERIOD_S = 2.0
# Use the original linear interpolation for home moves and A/B comparison.
TARGET_RAMP_S = 0.050
SMOOTH_RAMP_S = 0.080
EDGE_S = 0.010


SOFT_RAMP_S = 0.095
SOFT_EDGE_S = 0.025
JERK_EDGE_S = 0.005
RAMP_LABELS = {
    "soft": "soft 95 ms (25/45/25)",
    "smooth": "smooth 80 ms (10/60/10)",
    "classic": "classic 50 ms",
}


def soft_fraction(elapsed):
    """Symmetric S curve with continuous velocity and acceleration on a full step."""
    if elapsed <= 0.0:
        return 0.0
    if elapsed >= SOFT_RAMP_S:
        return 1.0
    # Integrate a trapezoidal acceleration: 5 ms rise, 15 ms flat, 5 ms fall.
    # The deceleration is its mirror. Both 80 and 95 ms modes have 70 ms
    # of equivalent full-speed travel, so their normalized peak speeds match.
    edge = SOFT_EDGE_S
    area = SOFT_RAMP_S - edge
    t = min(elapsed, SOFT_RAMP_S - elapsed)
    if t < edge:
        a, b = JERK_EDGE_S, edge - JERK_EDGE_S
        distance = (t**3 - max(t-a, 0.0)**3 - max(t-b, 0.0)**3) / (6*a*b*area)
    else:
        distance = (t - edge / 2.0) / area
    return distance if elapsed <= SOFT_RAMP_S / 2.0 else 1.0 - distance


def arm_fraction(elapsed, mode):
    """All five arm joints use the same progress along the validated segment."""
    if mode == "soft":
        return soft_fraction(elapsed)
    if elapsed <= 0.0:
        return 0.0
    if mode == "classic":
        return min(1.0, elapsed / TARGET_RAMP_S)
    if elapsed >= SMOOTH_RAMP_S:
        return 1.0
    area = SMOOTH_RAMP_S - EDGE_S
    if elapsed < EDGE_S:
        return elapsed**2 / (2.0 * EDGE_S * area)
    if elapsed > SMOOTH_RAMP_S - EDGE_S:
        return 1.0 - (SMOOTH_RAMP_S - elapsed)**2 / (2.0 * EDGE_S * area)
    return (elapsed - EDGE_S / 2.0) / area


class ArmDriver(Node):
    """Connect ROS 2 joint topics to one Feetech servo bus."""

    def __init__(self, bus: FeetechBus, confirmed_calibration=False, *, board=None,
                 acceleration=DEFAULT_ACCELERATION, sim_gripper=True, arm_profile=ARM_PROFILE) -> None:
        super().__init__("arm_driver")
        self._arm_profile = arm_profile
        self._bus = bus
        self._config = bus.config
        self._confirmed_calibration = confirmed_calibration is True
        self._board = board or {}
        self._board_z_m = self._board.get("board_z_m", SURFACE)
        self._z_offset = self._board.get("z_offset", 0.0)
        self._acceleration = int(acceleration)
        # Real jaw commands pass through the training simulator's jaw dynamics.
        self._sim_gripper = SimGripper(0.) if sim_gripper else None
        self._last_warning = {}
        self._read_load = hasattr(bus, "read_load") and "gripper" in self._config.joint_names
        self._load_failures = 0

        self._torque_requested = False
        self._torque_enabled = False
        self._measured: Optional[List[float]] = None
        self._commanded: Optional[List[float]] = None
        self._target: Optional[List[float]] = None
        self._last_target_time: Optional[float] = None
        self._target_homing = False
        self._ramp_start: Optional[List[float]] = None
        self._ramp_time = 0.0
        self._last_write_time = 0.0
        self._holding_after_timeout = True
        self._last_disabled_warning = 0.0
        self._last_state_warning = 0.0
        self._last_good_state = None
        self._hold_latched = False
        self._torque_publisher = self.create_publisher(Bool, "/safety/torque_active", 10)
        self._hold_publisher = self.create_publisher(Bool, "/safety/hold_latched", 10)
        self.create_subscription(Bool, "/safety/hold", self._on_hold, 10)

        self._state_publisher = self.create_publisher(
            JointState, JOINT_STATES_TOPIC, 10
        )
        self.create_subscription(
            JointState, JOINT_TARGETS_TOPIC, self._on_target, 1
        )
        self.create_subscription(Bool, TORQUE_TOPIC, self._on_torque, 10)

        self.create_timer(
            1.0 / self._config.publish_hz,
            self._read_and_publish_state,
        )
        self.create_timer(
            1.0 / self._config.control_hz,
            self._control_step,
        )

    def _read_and_publish_state(self) -> None:
        """Read measured joints and publish /joint_states."""
        try:
            measured = self._bus.read_positions()
            if len(measured) != len(self._config.joint_names) or not all(math.isfinite(q) for q in measured):
                raise RuntimeError("invalid joint feedback")
            self._measured = measured
            self._last_good_state = time.monotonic()
        except Exception as exc:
            self.get_logger().error(f"관절값 읽기 실패: {exc}")
            return
        # Gripper servo load (policy observation 20). One extra 2-byte read per cycle; NaN if it fails.
        load = math.nan
        if self._read_load:
            try:
                load = self._bus.read_load("gripper")
            except Exception as exc:
                self._load_failures += 1
                if self._load_failures in (1, 10, 100):
                    self.get_logger().warning(f"gripper load read failed ({self._load_failures}x): {exc}")

        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self._config.joint_names)
        message.position = list(self._measured)
        # effort: only the gripper's present load (signed share of max torque), NaN elsewhere.
        message.effort = [load if name == "gripper" else math.nan for name in self._config.joint_names]
        self._state_publisher.publish(message)
        self._torque_publisher.publish(Bool(data=self._torque_enabled))
        self._hold_publisher.publish(Bool(data=self._hold_latched))

    def _on_target(self, message: JointState) -> None:
        """Validate and store one complete IK target."""
        if self._hold_latched:
            return
        if self.count_publishers(JOINT_TARGETS_TOPIC) != 1:
            self._latch_hold("multiple joint target publishers")
            return
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if stamp <= 0 or not -.05 <= age <= .20:
            return
        if not message.name or len(message.name) != len(message.position):
            self.get_logger().error("관절 name과 position 개수가 올바르지 않습니다.")
            return
        if len(set(message.name)) != len(message.name):
            self.get_logger().error("중복된 관절 이름이 있습니다.")
            return

        received = {
            name: float(position)
            for name, position in zip(message.name, message.position)
        }
        expected = set(self._config.joint_names)
        if set(received) != expected:
            missing = sorted(expected - set(received))
            unknown = sorted(set(received) - expected)
            self.get_logger().error(
                "5개 arm joint와 gripper 전체 목표가 필요합니다. "
                f"missing={missing}, unknown={unknown}"
            )
            return

        ordered = []
        for name in self._config.joint_names:
            value = received[name]
            lower, upper = self._config.limit_rad[name]
            # A target a hair past a limit (rounding, a pose measured just beyond it) is clipped;
            # only a clearly invalid one is refused.
            if math.isfinite(value) and lower - LIMIT_CLIP_RAD <= value <= upper + LIMIT_CLIP_RAD:
                value = min(upper, max(lower, value))
            if not math.isfinite(value) or not lower <= value <= upper:
                self.get_logger().error(
                    f"{name}={value:.4f} rad 목표 거부; "
                    f"허용 범위=[{lower:.4f}, {upper:.4f}] rad"
                )
                return
            ordered.append(value)

        if not self._torque_enabled:
            now = time.monotonic()
            if now - self._last_disabled_warning >= 2.0:
                self.get_logger().warning(
                    "토크가 꺼져 있어 IK 목표를 실행하지 않습니다."
                )
                self._last_disabled_warning = now
            return

        # Local independent measured-state guard; local policy is not the safety authority.
        if self._measured is None or self._last_good_state is None or time.monotonic()-self._last_good_state >= .20:
            self._latch_hold("joint feedback stale at target")
            return
        measured_by_name = dict(zip(self._config.joint_names,self._measured))
        q = np.array([measured_by_name[n] for n in NAMES])
        target = np.array([received[n] for n in NAMES])
        # A target that fails a check is skipped (the previous one stays active);
        # the arm keeps moving on the next good target instead of stopping.
        # Arm joints only: a squeezing gripper legitimately stays far from its command.
        jump = float(np.max(np.abs(q[:5]-target[:5])))
        if jump > ARM_TARGET_JUMP:
            self._warn("jump", f"Target skipped: arm joint {jump:.3f} rad from measured pose")
            self._last_target_time = time.monotonic()
            return
        # Homing targets (frame_id "home") move to the folded start pose in joint space; only the
        # board limits them, as in training where the start pose is simply reset.
        homing = message.header.frame_id == HOME_FRAME
        if not backstop_safe(q, target, board_z_m=self._board_z_m, z_offset=self._z_offset,
                             check_workspace=not homing):
            self._warn("path", "Target skipped: path leaves the workspace or goes deeper into the board")
            self._last_target_time = time.monotonic()
            return
        self._ramp_start = list(self._commanded) if self._commanded is not None else list(ordered)
        self._ramp_time = time.monotonic()
        self._target = ordered
        self._target_homing = homing
        self._last_target_time = time.monotonic()
        self._holding_after_timeout = False

    def _rate_limited(self, target, dt):
        """One control tick toward target.

        Arm joints share one scale so the command follows the straight joint-space
        line the policy planned (as the simulator interpolates); the gripper is
        limited on its own so a slow jaw does not slow the arm. With the simulator
        gripper model on, the jaw command is the position the trained jaw would reach.
        """
        names = self._config.joint_names
        error = {n: goal - previous for n, previous, goal in zip(names, self._commanded, target)}
        arm = [n for n in names if n != GRIPPER]
        scale = 1.0
        for name in arm:
            maximum_step = self._config.max_vel_rad_s[name] * dt
            if abs(error[name]) > maximum_step:
                scale = min(scale, maximum_step / abs(error[name]))
        next_command = []
        for name, previous in zip(names, self._commanded):
            if name in arm:
                next_command.append(previous + error[name] * scale)
                continue
            if self._sim_gripper is not None and self._measured is not None:
                goal = previous + error[name]
                measured = dict(zip(names, self._measured))[name]
                lower, upper = self._config.limit_rad[name]
                next_command.append(min(upper, max(lower, self._sim_gripper.step(goal, measured, dt))))
                continue
            maximum_step = self._config.max_vel_rad_s[name] * dt
            if abs(error[name]) <= maximum_step:
                next_command.append(previous + error[name])
            else:
                next_command.append(previous + math.copysign(maximum_step, error[name]))
        return next_command

    def _warn(self, key, text):
        now = time.monotonic()
        if now - self._last_warning.get(key, -math.inf) >= WARNING_PERIOD_S:
            self.get_logger().warning(text)
            self._last_warning[key] = now

    def _on_hold(self, message: Bool):
        # True: hold the current pose. False: release (sent by the policy node when a new trial starts).
        if message.data:
            self._latch_hold("stop requested by policy")
        else:
            self._release_hold()

    def _release_hold(self):
        if not self._hold_latched:
            return
        if self._last_good_state is None or time.monotonic() - self._last_good_state >= .20:
            self._warn("release", "Hold release refused: joint feedback is stale")
            return
        self._hold_latched = False
        self._target_homing = False
        self._ramp_start = None
        self._last_target_time = None
        self._holding_after_timeout = True
        if self._sim_gripper is not None:
            self._sim_gripper.reset(dict(zip(self._config.joint_names, self._measured))[GRIPPER])
        self.get_logger().warning("Hold released; waiting for the new trial's targets")

    def _latch_hold(self, reason):
        """Hold the current pose until the next trial releases it (no driver restart)."""
        if self._hold_latched:
            return
        self._hold_latched = True
        self._last_target_time = None
        self._ramp_start = None
        # Stop advancing the last target. Prefer measured pose if feedback is fresh.
        if (self._measured is not None and self._last_good_state is not None
                and time.monotonic() - self._last_good_state < .20):
            measured = list(self._measured)
            if all(self._config.limit_rad[n][0] <= q <= self._config.limit_rad[n][1]
                   for n, q in zip(self._config.joint_names, measured)):
                self._target = measured
            else:
                self._target = self._commanded
        else:
            self._target = self._commanded
        self.get_logger().warning(f"Holding pose: {reason}. The next policy run releases the hold.")

    def _on_torque(self, message: Bool) -> None:
        """Store a torque request; the control timer applies it."""
        if message.data and not self._confirmed_calibration:
            self.get_logger().error("Confirm physical calibration in joints.yaml before torque enable")
            return
        if message.data and not self._board:
            self.get_logger().error("Measure board_surface_z_m in joints.yaml before torque enable")
            return
        self._torque_requested = bool(message.data)
        if message.data and self._torque_enabled:
            self._release_hold()

    def _apply_torque_request(self) -> bool:
        """Hold the current pose when enabling or release all servos."""
        if self._torque_requested == self._torque_enabled:
            return self._torque_enabled

        if not self._torque_requested:
            self._bus.disable_torque()
            self._torque_enabled = False
            self._target = None
            self._commanded = None
            self._last_target_time = None
            self._last_write_time = 0.0
            self._holding_after_timeout = True
            self._hold_latched = False
            self.get_logger().warning("Servo torque disabled")
            return False

        if self._measured is None or self._last_good_state is None or time.monotonic() - self._last_good_state > .20:
            now = time.monotonic()
            if now - self._last_state_warning >= 1.0:
                self.get_logger().warning("현재 관절값을 기다리는 중입니다.")
                self._last_state_warning = now
            return False

        outside = [
            f"{n}={q:.4f}" for n, q in zip(self._config.joint_names, self._measured)
            if not self._config.limit_rad[n][0] - LIMIT_TOLERANCE <= q <= self._config.limit_rad[n][1] + LIMIT_TOLERANCE
        ]
        if outside:
            self._torque_requested = False
            self.get_logger().error(
                "Measured joint is outside configured limits; refusing torque request: " + ", ".join(outside)
            )
            return False

        # 현재 자세를 첫 명령으로 기록한 뒤 토크를 켜서 갑작스러운 이동을 막는다.
        self._bus.write_positions(
            self._measured, WRITE_SPEED, self._acceleration
        )
        self._torque_enabled = True
        self._ramp_start = None
        self._target = list(self._measured)
        self._commanded = list(self._measured)
        if self._sim_gripper is not None:
            self._sim_gripper.reset(dict(zip(self._config.joint_names, self._measured))[GRIPPER])
        self._last_target_time = None
        self._last_write_time = time.monotonic()
        self._holding_after_timeout = True
        self.get_logger().warning(
            "Servo torque enabled; current pose is the initial hold target"
        )
        return True

    def _control_step(self) -> None:
        """Apply torque requests and move one speed-limited step."""
        try:
            if not self._apply_torque_request():
                return
        except Exception as exc:
            self.get_logger().error(f"토크 요청 처리 실패: {exc}")
            return

        if self._target is None or self._commanded is None:
            return

        now = time.monotonic()
        if self._last_good_state is None or now - self._last_good_state > .20:
            self._latch_hold("joint feedback stale")
        target = list(self._target)
        ramp = self._ramp_start is not None

        age_ms = (
            (now - self._last_target_time) * 1000.0
            if self._last_target_time is not None
            else math.inf
        )
        if self._last_target_time is not None and self.count_publishers(JOINT_TARGETS_TOPIC) != 1:
            self._latch_hold("joint command publisher lost or duplicated")
            target = list(self._target)
            ramp = False
        if self._last_target_time is not None and age_ms > self._config.command_timeout_ms:
            # No new command: stay where the arm is commanded now (the servos hold that position)
            # and continue as soon as the next command arrives. Not a latched hold, so a late or
            # paused policy does not end the trial.
            self._warn("timeout", f"No joint command for {age_ms:.0f} ms: holding the current position until the next one")
            target = list(self._commanded)
            ramp = False
        if ramp and not self._hold_latched:
            # Arm joints follow the ramp point of this policy step; the gripper keeps its own model.
            fraction = arm_fraction(now - self._ramp_time,
                                    "classic" if self._target_homing else self._arm_profile)
            target = [goal if name == GRIPPER else start + (goal - start) * fraction
                      for name, start, goal in zip(self._config.joint_names, self._ramp_start, target)]

        dt = 1.0 / self._config.control_hz
        next_command = self._rate_limited(target, dt)

        if not self._hold_latched and self._measured is not None:
            measured = dict(zip(self._config.joint_names, self._measured))
            next_by_name = dict(zip(self._config.joint_names, next_command))
            if not backstop_safe(np.array([measured[n] for n in NAMES]), np.array([next_by_name[n] for n in NAMES]),
                                 board_z_m=self._board_z_m, z_offset=self._z_offset,
                                 check_workspace=not self._target_homing):
                # Do not advance this tick; keep the current command and continue.
                self._warn("step", "Command step paused: path leaves the workspace or goes deeper into the board")
                next_command = list(self._commanded)

        command_changed = any(
            abs(new - old) > 1.0e-9
            for new, old in zip(next_command, self._commanded)
        )
        heartbeat_due = (
            now - self._last_write_time
            >= 1.0 / self._config.heartbeat_hz
        )
        if not command_changed and not heartbeat_due:
            return

        try:
            self._bus.write_positions(
                next_command, WRITE_SPEED, self._acceleration
            )
        except Exception as exc:
            self.get_logger().error(f"관절 목표 쓰기 실패: {exc}")
            self._latch_hold("servo write failure")
            return

        self._commanded = next_command
        self._last_write_time = now


def main(args=None) -> None:
    """Run the arm driver with explicit startup and shutdown safety."""
    mode = os.environ.get("V5_ARM_RAMP", ARM_PROFILE).strip().lower()
    if mode not in RAMP_LABELS:
        raise ValueError("V5_ARM_RAMP must be soft, smooth or classic")
    rclpy.init(args=args)
    config_path = str(JOINTS_PATH)
    print(f"Driver settings: {REAL_ARM_PATH}", flush=True)
    config = load_joint_config(config_path)
    apply_measured_config(config, config_path)
    bus = FeetechBus(config)
    node = None

    try:
        bus.disable_torque()
        with open(config_path, encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)
        acceleration = settings.get("servo_acceleration", DEFAULT_ACCELERATION)
        if isinstance(acceleration, bool) or not isinstance(acceleration, int) or not 0 <= acceleration <= 254:
            raise ValueError("servo_acceleration in joints.yaml must be an integer 0..254")
        sim_gripper = settings.get("simulate_gripper_dynamics", True) is not False
        node = ArmDriver(bus, settings.get("confirmed_calibration", False),
                         board=board_settings(settings), acceleration=acceleration,
                         sim_gripper=sim_gripper, arm_profile=mode)
        profile = RAMP_LABELS[mode]
        node.get_logger().info(f"V5 arm ramp = {profile} | home 50 ms | gripper unchanged")
        node.get_logger().warning(
            f"Servo acceleration register: {acceleration}; simulator gripper dynamics: {'on' if sim_gripper else 'off'}"
        )
        node.get_logger().warning("Servo torque disabled on startup")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            bus.disable_torque()
            if node is not None:
                node.get_logger().warning("Servo torque disabled on shutdown")
        except Exception as exc:
            if node is not None:
                node.get_logger().error(f"종료 중 토크 해제 실패: {exc}")
        if node is not None:
            node.destroy_node()
        bus.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
