#!/usr/bin/env python3
"""
Webcam YOLO detector.
- Subscribes to /ext_cam/image_raw
- Detects 'car' class; publishes /car_detected (Bool)
- On first detection: plays ambulance sound, publishes fixed FOV nav goal
  to /nav_goal_request_webcam (replaces fov_nav_node)
"""

import math

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from builtin_interfaces.msg import Duration as RosDuration
from geometry_msgs.msg import PoseStamped
from irobot_create_msgs.msg import AudioNote, AudioNoteVector
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from ultralytics import YOLO


def _make_note(freq: int, duration_sec: float) -> AudioNote:
    note = AudioNote()
    note.frequency = freq
    note.max_runtime = RosDuration(
        sec=int(duration_sec),
        nanosec=int((duration_sec % 1) * 1e9),
    )
    return note


class WebcamDetector(Node):
    def __init__(self):
        super().__init__('webcam_detector')

        self.declare_parameter('model_path', '/home/gidong/minicar_ws/src/webcam_detect/resource/best_webcam.pt')
        self.declare_parameter('conf', 0.5)
        self.declare_parameter('audio_topic', '/robot4/cmd_audio')
        # Camera position in map frame — used to compute the FOV midpoint nav goal
        self.declare_parameter('cam_x', -3.0)
        self.declare_parameter('cam_y',  2.5)
        self.declare_parameter('cam_yaw',  0.0)
        self.declare_parameter('fov_distance', 1.5)

        model_path   = self.get_parameter('model_path').value
        self._conf   = self.get_parameter('conf').value
        audio_topic  = self.get_parameter('audio_topic').value
        cam_x        = self.get_parameter('cam_x').value
        cam_y        = self.get_parameter('cam_y').value
        cam_yaw      = self.get_parameter('cam_yaw').value
        fov_dist     = self.get_parameter('fov_distance').value

        self._model  = YOLO(model_path)
        self._prev   = False

        # Pre-compute the fixed nav goal (FOV midpoint)
        self._goal_x  = cam_x + (fov_dist * 0.5) * math.cos(cam_yaw)
        self._goal_y  = cam_y + (fov_dist * 0.5) * math.sin(cam_yaw)
        self._goal_qz = math.sin(cam_yaw / 2.0)
        self._goal_qw = math.cos(cam_yaw / 2.0)

        # Ambulance sound: 4 high-low cycles published as a note sequence
        self._ambulance_msg = AudioNoteVector()
        self._ambulance_msg.append = False
        self._ambulance_msg.notes = [
            _make_note(freq, 0.35)
            for _ in range(4) for freq in (800, 400)
        ]

        cam_qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(Image, '/ext_cam/image_raw', self._on_image, cam_qos)
        self._det_pub   = self.create_publisher(Bool,            '/car_detected',            10)
        self._goal_pub  = self.create_publisher(PoseStamped,     '/nav_goal_request_webcam', 10)
        self._audio_pub = self.create_publisher(AudioNoteVector, audio_topic,               10)

        self.get_logger().info(f'WebcamDetector ready — goal=({self._goal_x:.2f}, {self._goal_y:.2f})')

    def _on_image(self, msg: Image):
        channels = 1 if msg.encoding == 'mono8' else 3
        frame = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, channels).copy()
        if msg.encoding.lower() == 'rgb8':
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        results  = self._model(frame, conf=self._conf, verbose=False)
        detected = any(
            result.names[int(box.cls)].lower() == 'car'
            for result in results for box in result.boxes
        )

        self._det_pub.publish(Bool(data=detected))

        if detected and not self._prev:
            # Rising edge: car just appeared
            self._audio_pub.publish(self._ambulance_msg)
            self._publish_goal()
            self.get_logger().warn('[WEBCAM] Car detected — ambulance sound + nav goal sent')

        self._prev = detected

    def _publish_goal(self):
        pose = PoseStamped()
        pose.header.frame_id    = 'map'
        pose.header.stamp       = self.get_clock().now().to_msg()
        pose.pose.position.x    = self._goal_x
        pose.pose.position.y    = self._goal_y
        pose.pose.orientation.z = self._goal_qz
        pose.pose.orientation.w = self._goal_qw
        self._goal_pub.publish(pose)


def main():
    rclpy.init()
    node = WebcamDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
