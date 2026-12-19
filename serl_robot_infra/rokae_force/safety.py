"""Task-level stops in addition to the independent arm driver and controller."""
import numpy as np
from scipy.spatial.transform import Rotation

from .data import LIVE_SCALE


def goal_region(pose, seat, task, *, starting=False):
    """Check target socket AND depth. Never label the adjacent holes positive."""
    local = np.linalg.inv(seat) @ pose
    x, y, z = local[:3, 3]
    angle = Rotation.from_matrix(local[:3, :3]).magnitude()
    if task == "insert":
        return bool(np.hypot(x, y) <= 0.00045 and -0.0007 <= z <= 0.0006 and angle < 0.025)
    # Starting in free space need not prove the plug has been fully withdrawn.
    clearance = 0.013 if starting else 0.015
    return bool(np.hypot(x, y) <= 0.004 and -0.030 <= z <= -clearance and angle < 0.1)


def motion_block(frame, seat, action, limits):
    """Return a reason to latch HOLD. A stationary request is always allowed."""
    if not np.any(action):
        return None
    delta = np.asarray(action) * LIVE_SCALE
    local = np.linalg.inv(seat) @ frame["pose"]
    rotation = local[:3, :3]
    xyz = local[:3, 3]
    displacement = rotation @ delta[:3]
    target = xyz + displacement
    angle = Rotation.from_matrix(rotation @ Rotation.from_rotvec(delta[3:]).as_matrix()).magnitude()
    force = frame["wrench"][:3]
    torque = frame["wrench"][3:]
    if (np.linalg.norm(force) > 0.6 * limits["max_force_n"] and force @ delta[:3] < 0
            or np.linalg.norm(torque) > 0.6 * limits["max_torque_nm"] and torque @ delta[3:] < 0):
        return "opposing contact load"
    if np.linalg.norm(target[:2]) > 0.005 or not -0.030 <= target[2] <= 0.0006 or angle > 0.10:
        return "outside connector workspace"
    if target[2] > -0.012:
        # Permit withdrawal and re-centering. Block deepening a misalignment
        # and lateral sweeps inside the socket, including manual commands.
        off_axis = np.linalg.norm(target[:2])
        if displacement[2] > 0 and (off_axis > 0.00045 or angle > 0.025):
            return "align before advancing"
        if off_axis > max(0.0006, np.linalg.norm(xyz[:2]) + 0.00001):
            return "lateral motion inside socket"
    return None
