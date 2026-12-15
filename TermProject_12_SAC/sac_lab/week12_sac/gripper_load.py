"""Gripper servo load, modelled as on the robot; used by the reward's grasp check only.

The policy does not observe the load (its 20 inputs are the same on the robot without any load
calibration). The reward uses it to confirm a firm grasp: both fingers on the cube and the servo
squeezing (reward.GRASP_MIN_LOAD), so the policy must keep commanding the jaw closed.

On the robot, arm_driver does not send the policy's jaw target to the STS3215 directly: it sends
the position SimGripper (gripper_model.py, a copy of the driver's file) would reach, so the real
jaw moves like the simulated one. While the jaw moves freely the servo follows that position
closely and carries little load. When the jaw stops on the cube, SimGripper notices the jaw
lagging it by more than BLOCK_GAP and sends the full closing command: the servo's position error
and its present_load jump to the squeeze value.

Here the same SimGripper runs at the driver rate beside the MuJoCo jaw. While no finger touches
anything the real servo simply follows its command, so the model is re-synchronised to the jaw and
the position error is zero; SimGripper only models the MuJoCo jaw approximately, and letting the
two drift apart in free motion would invent a load the robot does not have. Once a finger touches
something the model runs free, as in the driver, and the jaw stopped by the cube falls behind it.
The servo's torque follows its position error jaw - command (sign: + closing), clipped at
LOAD_SATURATION_RAD and smoothed with the servo's torque lag SERVO_TAU_S: while blocked, SimGripper
alternates between the full closing command and a fresh ramp from the measured jaw, so the raw
error ripples and the torque averages it. That torque is divided by SIM_FULL_SCALE, its median
while squeezing the cube, so a squeeze reads about 1.0.
"""
import numpy as np

from .gripper_model import SimGripper

LOAD_SATURATION_RAD = .10   # servo position error at which the torque saturates
SERVO_TAU_S = .05           # servo torque lag behind its position error
SIM_FULL_SCALE = .35        # median smoothed torque while squeezing the cube
DRIVER_DT = .01             # arm_driver control period


class GripperLoad:
    def __init__(self):
        self.reset(0.)

    def reset(self, jaw):
        self.model = SimGripper(jaw)
        self.torque = 0.
        self.true = 0.

    def update(self, goal, jaw, jaw_velocity, contact, dt=DRIVER_DT):
        """One driver period: SimGripper step toward the jaw target, then the servo load.

        contact: a finger touches something (cube, board, basket, the other finger) at this instant.
        """
        if not contact:
            self.model.position = float(jaw)
            self.model.velocity = float(jaw_velocity)
        command = self.model.step(goal, jaw, dt)
        error = float(np.clip((jaw - command) / LOAD_SATURATION_RAD, -1., 1.)) if contact else 0.
        self.torque += (error - self.torque) * min(1., dt / SERVO_TAU_S)
        self.true = float(np.clip(self.torque / SIM_FULL_SCALE, -1.5, 1.5))
