"""Hardware-side motion backstop shared by arm_driver and policy_node (no ROS imports)."""
import numpy as np
from .control import tip, clearance, workspace
from .observation import SURFACE

# The policy already plans inside the workspace box with a floor margin; this independent
# check only has to catch real faults (runaway commands, driving into the board), not servo
# lag around that plan. Homing to the folded start pose is a joint-space move outside the
# policy's task and is not limited by the box at all (check_workspace=False); the board
# limit always applies.
WORKSPACE_TOLERANCE = .002
FLOOR_TOLERANCE = .001


def backstop_safe(q, target, *, board_z_m=SURFACE, z_offset=0., check_workspace=True):
    """Check the joint-space segment from the measured pose to a command.

    Tool point within the workspace box (2 mm tolerance, skipped with check_workspace=False); from a pose already
    outside it, only motion that does not leave it further. No link may go more
    than 1 mm below the board (board_z_m, the measured plane), or deeper than it
    already is.
    """
    q = np.asarray(q, dtype=float)
    target = np.asarray(target, dtype=float)
    start = tip(q)
    work_low, work_high = workspace(False, z_offset)
    lower = np.minimum(work_low, start) - WORKSPACE_TOLERANCE
    upper = np.maximum(work_high, start) + WORKSPACE_TOLERANCE
    floor = np.minimum(clearance(q, board_z_m=board_z_m), 0.) - FLOOR_TOLERANCE
    count = max(5, int(np.ceil(np.max(np.abs(target - q)) / .025)) + 1)
    for u in np.linspace(0, 1, count)[1:]:
        x = q + (target - q) * u
        p = tip(x)
        if check_workspace and (np.any(p < lower) or np.any(p > upper)):
            return False
        if np.any(clearance(x, board_z_m=board_z_m) < floor):
            return False
    return True
