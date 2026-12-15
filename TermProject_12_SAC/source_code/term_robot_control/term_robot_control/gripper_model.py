"""Training-simulator gripper dynamics, used by arm_driver to shape the real jaw command.

The simulated jaw is a position actuator (kp 998.22, kv 2.731) whose force is capped at
0.8 N m opening and 0.6 N m closing, on a joint with damping 0.6 and friction loss 0.052.
It therefore slews at about 1.25 rad/s opening and 0.91 rad/s closing and moves only
0.065 / 0.048 rad in one 0.1 s policy step from rest, whatever the command. The policy
learned on that jaw; its jaw commands swing widely and the slow simulated jaw smooths
them. The real STS3215 follows every command, so the same policy visibly flaps the jaw.
Feeding the real servo the position this model would reach reproduces the trained jaw
motion while the policy still decides every jaw command.
"""
import numpy as np

KP = 998.22
KV = 2.731
FORCE_LOW = -.6
FORCE_HIGH = .8
DAMPING = .6
FRICTION = .052
# Effective inertia fitted to the simulator step response (time constant about 58 ms).
INERTIA = .035
SUBSTEPS = 10
# The model jaw this far past the measured jaw while closing means the real jaw is
# stopped by the cube: the model is re-synchronised and the full command is sent, so
# the servo squeezes like the simulator's closing preload.
BLOCK_GAP = .08


class SimGripper:
    def __init__(self, position):
        self.position = float(position)
        self.velocity = 0.

    def reset(self, position):
        self.position = float(position)
        self.velocity = 0.

    def step(self, goal, measured, dt):
        """Advance by dt toward goal and return the servo command."""
        h = dt / SUBSTEPS
        x = self.position
        v = self.velocity
        for _ in range(SUBSTEPS):
            force = float(np.clip(KP * (goal - x) - KV * v, FORCE_LOW, FORCE_HIGH))
            if abs(v) > 1e-4:
                friction = FRICTION * np.sign(v)
            else:
                friction = float(np.clip(force, -FRICTION, FRICTION))
            # Damping is integrated implicitly for stability at this step size.
            v = (v + h * (force - friction) / INERTIA) / (1. + h * DAMPING / INERTIA)
            x += h * v
        if goal < x and x < measured - BLOCK_GAP:
            self.position = float(measured)
            self.velocity = 0.
            return float(goal)
        self.position = x
        self.velocity = v
        return x
