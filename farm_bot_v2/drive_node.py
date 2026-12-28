"""Camera-first mapless velocity controller with independent LiDAR veto."""
import json
import time

import rclpy
from geometry_msgs.msg import Twist, Vector3Stamped
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from .control import Clearance, Decision, decide, scan_clearance


class Drive(Node):
    def __init__(self):
        super().__init__('reactive_drive')
        defaults = dict(enable_motion=False, linear_speed=.22, angular_speed=.38,
                        scan_timeout=.65, vision_timeout=2.0,
                        max_image_sim_age=2.0, scan_max_sim_age=.65,
                        min_drive_score=.46, centre_bias=.10, front_stop_x=1.0,
                        corridor_half_width=.50, pivot_radius=.70,
                        lidar_x=.30, lidar_y=0.0, turn_hold=.7)
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        self.scan = None
        self.vision = None
        self.hold_until = 0.
        self.held_turn = 0
        self.last_reason = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos)
        self.create_subscription(Vector3Stamped, '/vision/sector_scores', self.on_vision, qos)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.status_pub = self.create_publisher(String, '/navigation/status', 1)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.10, self.tick, clock=self.steady_clock)
        self.get_logger().info('Mapless controller ready. Motion is gated by enable_motion.')

    def on_scan(self, msg):
        try:
            clearance = scan_clearance(msg.ranges, msg.angle_min, msg.angle_increment,
                                       msg.range_min, msg.range_max, self.p['lidar_x'],
                                       self.p['lidar_y'], self.p['corridor_half_width'])
        except (TypeError, ValueError):
            clearance = Clearance(False)
        self.scan = (clearance, msg.header.stamp, time.monotonic())

    def on_vision(self, msg):
        scores = (float(msg.vector.x), float(msg.vector.y), float(msg.vector.z))
        self.vision = (scores, msg.header.stamp, time.monotonic())

    def fresh(self, value, wall_limit, sim_limit):
        if value is None:
            return False
        _, stamp, received = value
        secs = stamp.sec + stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds
        return (now > 0 and secs > 0 and -.15 <= now * 1e-9 - secs <= sim_limit
                and time.monotonic() - received <= wall_limit)

    def tick(self):
        p = self.p
        now = time.monotonic()
        scores = self.vision[0] if self.vision else ()
        clearance = self.scan[0] if self.scan else Clearance(False)
        if not self.get_parameter('enable_motion').value:
            result = Decision(0., 0., 'motion_disabled', 'none')
        elif not self.fresh(self.scan, p['scan_timeout'], p['scan_max_sim_age']):
            result = Decision(0., 0., 'scan_stale_or_missing', 'none')
        elif not self.fresh(self.vision, p['vision_timeout'], p['max_image_sim_age']):
            result = Decision(0., 0., 'vision_stale_or_missing', 'none')
        else:
            held = self.held_turn if now < self.hold_until else 0
            result = decide(scores, clearance, p['linear_speed'], p['angular_speed'],
                            p['min_drive_score'], p['centre_bias'], p['front_stop_x'],
                            p['pivot_radius'], held)
        if result.angular:
            side = 1 if result.angular > 0 else -1
            if now >= self.hold_until or side != self.held_turn:
                self.held_turn = side
                self.hold_until = now + p['turn_hold']
        else:
            self.held_turn = 0
            self.hold_until = 0.
        cmd = Twist()
        cmd.linear.x = result.linear
        cmd.angular.z = result.angular
        self.cmd_pub.publish(cmd)
        status = String()
        status.data = json.dumps(dict(reason=result.reason, vision_choice=result.vision_choice,
                                      scores=list(scores), scan_valid=clearance.valid,
                                      front_m=clearance.front, pivot_m=clearance.pivot,
                                      linear_mps=result.linear, angular_radps=result.angular),
                                 allow_nan=False) if all(v == v and abs(v) != float('inf')
                                                        for v in scores) else '{"reason":"invalid_vision"}'
        self.status_pub.publish(status)
        if result.reason != self.last_reason:
            self.last_reason = result.reason
            self.get_logger().info(result.reason)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Drive()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.cmd_pub.publish(Twist())
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
