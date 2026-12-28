"""Latest-frame RGB inference; never accumulate an image backlog."""
from concurrent.futures import ThreadPoolExecutor
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

from .depth_backend import DepthAnything
from .perception import crop_bounds, score_scene


class Vision(Node):
    def __init__(self):
        super().__init__('vision')
        defaults = dict(model_path='~/.cache/farm_bot_v2/model_quantized.onnx',
                        inference_edge=280, inference_threads=2,
                        max_frame_wall_age=2.0, max_image_sim_age=2.0,
                        soil_weight=.72, min_soil_fraction=.20, publish_debug=True)
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = lambda key: self.get_parameter(key).value
        self.wall_limit = p('max_frame_wall_age')
        self.sim_limit = p('max_image_sim_age')
        self.soil_weight = p('soil_weight')
        self.min_soil = p('min_soil_fraction')
        self.debug = p('publish_debug')
        cv2.setNumThreads(1)
        self.model = DepthAnything(p('model_path'), p('inference_edge'),
                                   p('inference_threads'))
        self.cv = CvBridge()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.scores_pub = self.create_publisher(Vector3Stamped, '/vision/sector_scores', qos)
        self.depth_pub = self.create_publisher(Image, '/depth_map', qos)
        self.preview_pub = self.create_publisher(Image, '/vision/depth_preview', qos)
        self.debug_pub = self.create_publisher(Image, '/vision/debug_image', qos)
        self.ms_pub = self.create_publisher(Float32, '/vision/inference_ms', qos)
        self.latest = None
        self.job = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.create_subscription(Image, '/camera/image_raw', self.receive, qos)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.05, self.tick, clock=self.steady_clock)
        self.get_logger().info('Depth Anything ready. Waiting for camera frames.')

    def receive(self, image):
        self.latest = (image, time.monotonic())

    def fresh(self, message, received):
        now = self.get_clock().now().nanoseconds
        stamp = message.header.stamp
        secs = stamp.sec + stamp.nanosec * 1e-9
        age = now * 1e-9 - secs
        return (now > 0 and secs > 0 and -.15 <= age <= self.sim_limit
                and time.monotonic() - received <= self.wall_limit)

    def process(self, image):
        rgb = self.cv.imgmsg_to_cv2(image, desired_encoding='rgb8')
        t0 = time.perf_counter()
        depth = self.model.infer(rgb)
        ms = (time.perf_counter() - t0) * 1000.
        scores, soil, norm = score_scene(rgb, depth, self.soil_weight, self.min_soil)
        return rgb, depth, scores, soil, norm, ms

    def publish_result(self, msg, result):
        rgb, depth, scores, soil, norm, ms = result
        out = Vector3Stamped()
        out.header = msg.header
        out.header.frame_id = 'camera_optical_frame'
        out.vector.x, out.vector.y, out.vector.z = scores
        self.scores_pub.publish(out)
        latency = Float32()
        latency.data = float(ms)
        self.ms_pub.publish(latency)
        d = self.cv.cv2_to_imgmsg(np.ascontiguousarray(depth), encoding='32FC1')
        d.header = out.header
        self.depth_pub.publish(d)
        if self.debug:
            heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            preview = self.cv.cv2_to_imgmsg(heat, encoding='bgr8')
            preview.header = out.header
            self.preview_pub.publish(preview)
            overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            y0, y1, xs = crop_bounds(depth.shape)
            for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
                color = (90, 220, 60) if i == int(np.argmax(scores)) else (210, 210, 210)
                cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1), color, 1)
                cv2.putText(overlay, f'{("L", "C", "R")[i]} {scores[i]:.2f}',
                            (x0 + 3, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            cv2.putText(overlay, f'Depth inference {ms:.0f} ms',
                        (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
            debug = self.cv.cv2_to_imgmsg(overlay, encoding='bgr8')
            debug.header = out.header
            self.debug_pub.publish(debug)

    def tick(self):
        if self.job is not None:
            future, msg, received = self.job
            if not future.done():
                return
            self.job = None
            try:
                result = future.result()
                if self.fresh(msg, received):
                    self.publish_result(msg, result)
            except Exception as exc:
                self.get_logger().warning(f'Vision invalid: {exc}', throttle_duration_sec=5.)
                if self.fresh(msg, received):
                    invalid = Vector3Stamped()
                    invalid.header = msg.header
                    invalid.vector.x = invalid.vector.y = invalid.vector.z = -1.0
                    self.scores_pub.publish(invalid)
        if self.latest is not None:
            msg, received = self.latest
            self.latest = None
            if self.fresh(msg, received):
                self.job = (self.pool.submit(self.process, msg), msg, received)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Vision()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
