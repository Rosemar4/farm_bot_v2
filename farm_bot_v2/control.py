"""Mapless decision and motion gate independent of the ROS runtime."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Clearance:
    valid: bool
    front: float = 0.0
    left: float = 0.0
    right: float = 0.0
    pivot: float = 0.0


@dataclass(frozen=True)
class Decision:
    linear: float
    angular: float
    reason: str
    vision_choice: str


def scan_clearance(ranges, angle_min, angle_increment, range_min, range_max,
                   lidar_x=0.30, lidar_y=0.0, half_width=0.50):
    """Project scan endpoints into base_link and measure the swept corridor.

    Accept +inf as a no-return ray, using the sensor's configured maximum.
    Reject blind/invalid scans instead of treating unknown space as clear.
    """
    r = np.asarray(ranges, dtype=np.float64)
    if (r.ndim != 1 or len(r) < 12 or not np.isfinite(
            [angle_min, angle_increment, range_min, range_max]).all()
            or not (0 < angle_increment <= math.radians(2))
            or not (0 < range_min < range_max)
            or range_min > .35 or range_max < 1.5
            or len(r) * angle_increment < math.radians(350)):
        return Clearance(False)
    good = ((np.isfinite(r) & (r >= range_min))
            | np.isposinf(r))
    # One blind ray could hide a nearby return. Fail closed for this
    # controlled simulated sensor instead of treating holes as clearance.
    if not np.all(good):
        return Clearance(False)
    theta = angle_min + np.arange(len(r)) * angle_increment
    # The range endpoint of a no-return ray is not an obstacle.
    hits = np.isfinite(r) & (r < range_max)
    x = r[hits] * np.cos(theta[hits]) + lidar_x
    y = r[hits] * np.sin(theta[hits]) + lidar_y
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    forward = (x > 0.0) & (np.abs(y) <= half_width)
    left = (angle > math.radians(20)) & (angle < math.radians(155))
    right = (angle < -math.radians(20)) & (angle > -math.radians(155))

    def nearest(values):
        return float(values.min()) if values.size else range_max

    return Clearance(True, nearest(x[forward]), nearest(radius[left]),
                     nearest(radius[right]), nearest(radius))


def decide(scores, clearance, linear_speed=.22, angular_speed=.38,
           min_drive_score=.46, centre_bias=.10, front_stop_x=1.0,
           pivot_radius=.70, held_turn=0):
    """Camera ranks motion candidates; LiDAR can veto every motion.

    Only pivot in place for a new heading. Forward travel is straight and
    requires a visually plausible soil corridor and a free LiDAR rectangle.
    """
    if len(scores) != 3 or not all(math.isfinite(v) and 0 <= v <= 1 for v in scores):
        return Decision(0., 0., 'invalid_vision', 'none')
    if not clearance.valid:
        return Decision(0., 0., 'invalid_scan', 'none')
    l, c, r = scores
    wants_forward = c >= min_drive_score and c + centre_bias >= max(l, r)
    preference = 'centre' if wants_forward else ('left' if l >= r else 'right')
    if wants_forward and clearance.front > front_stop_x:
        # Move slowly near the stop envelope.
        factor = min(1., max(.0, (clearance.front - front_stop_x) / .6))
        return Decision(linear_speed * factor, 0., 'vision_forward', preference)

    # Front blocked or camera prefers a side. A pivot sweeps the whole chassis,
    # including its rear corners, so a front/side-only test is insufficient.
    if clearance.pivot <= pivot_radius:
        return Decision(0., 0., 'lidar_veto_pivot', preference)
    side_left_ok = clearance.left > pivot_radius
    side_right_ok = clearance.right > pivot_radius
    if not side_left_ok and not side_right_ok:
        return Decision(0., 0., 'lidar_veto_sides', preference)
    if held_turn > 0 and side_left_ok:
        side = 1
    elif held_turn < 0 and side_right_ok:
        side = -1
    elif side_left_ok and side_right_ok:
        # Vision leads. Use LiDAR distance only to break near-equal scores.
        side = (1 if l >= r else -1) if abs(l - r) > .025 else (
            1 if clearance.left >= clearance.right else -1)
    else:
        side = 1 if side_left_ok else -1
    reason = 'lidar_blocks_forward' if wants_forward else 'vision_turn'
    return Decision(0., side * angular_speed, reason, preference)
