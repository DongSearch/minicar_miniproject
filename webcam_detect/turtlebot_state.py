#!/usr/bin/env python3
"""
TurtleBot state machine.

States
------
IDLE           : waiting for a goal
UNDOCKING      : undocking before the first drive
DRIVING_WEBCAM : navigating to the fixed camera FOV point
DRIVING_TURTLE : tracking the car with the on-board camera
SEARCHING      : rotating up to 360° after losing the car
"""

import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import Bool, String

try:
    from irobot_create_msgs.action import Undock
    from irobot_create_msgs.msg import DockStatus
    _HAS_DOCK = True
except ImportError:
    _HAS_DOCK = False


class TurtlebotStateManager(Node):
    def __init__(self):
        super().__init__('turtlebot_state_manager')

        self.declare_parameter('nav_namespace',       '/robot4')
        self.declare_parameter('search_angular_speed', 0.25)   # rad/s
        self.declare_parameter('goal_cooldown_sec',    5.0)

        nav_ns              = self.get_parameter('nav_namespace').value.rstrip('/')
        self._search_speed  = self.get_parameter('search_angular_speed').value
        self._cooldown      = self.get_parameter('goal_cooldown_sec').value
        # Time to complete one 360° sweep
        self._search_dur    = (2 * math.pi) / max(self._search_speed, 0.01)

        self._state         = 'IDLE'
        self._is_docked     = False
        self._turtle_det    = False
        self._goal_handle   = None
        self._last_goal_t   = 0.0
        self._search_start  = 0.0
        self._pending_goal  = None   # webcam goal waiting for undock to finish

        self._nav  = ActionClient(self, NavigateToPose, f'{nav_ns}/navigate_to_pose')
        self._undock = ActionClient(self, Undock, f'{nav_ns}/undock') if _HAS_DOCK else None

        self._cmd_pub   = self.create_publisher(Twist,  f'{nav_ns}/cmd_vel',  10)
        self._state_pub = self.create_publisher(String, '/robot_state',        10)

        self.create_subscription(PoseStamped, '/nav_goal_request_webcam', self._on_webcam_goal, 10)
        self.create_subscription(PoseStamped, '/nav_goal_request_turtle', self._on_turtle_goal, 10)
        self.create_subscription(Bool,        '/turtle_car_detected',     self._on_turtle_det,  10)

        if _HAS_DOCK:
            self.create_subscription(DockStatus, f'{nav_ns}/dock_status', self._on_dock, 10)
        else:
            self.get_logger().warn('irobot_create_msgs not found — dock support disabled')

        self.create_timer(0.1,  self._search_loop)
        self.create_timer(0.5,  self._publish_state)

        self.get_logger().info(f'StateManager ready  ns={nav_ns}')

    # ── Dock status ──────────────────────────────────────────────────────────
    def _on_dock(self, msg):
        prev = self._is_docked
        self._is_docked = msg.is_docked
        if prev and not self._is_docked and self._state == 'UNDOCKING':
            self.get_logger().info('[DOCK] Undocked → IDLE')
            self._state = 'IDLE'
            if self._pending_goal:
                self._send_goal(self._pending_goal, 'DRIVING_WEBCAM')
                self._pending_goal = None

    # ── Detection ────────────────────────────────────────────────────────────
    def _on_turtle_det(self, msg: Bool):
        self._turtle_det = msg.data
        if msg.data and self._state == 'SEARCHING':
            self._stop_rotation()
            self._state = 'IDLE'
            self.get_logger().info('[SEARCH] Car found → IDLE')

    # ── Webcam goal (go to fixed FOV point) ──────────────────────────────────
    def _on_webcam_goal(self, msg: PoseStamped):
        if self._state not in ('IDLE', 'DRIVING_WEBCAM'):
            return
        if self._is_docked:
            self._pending_goal = msg
            self._start_undock()
        else:
            self._send_goal(msg, 'DRIVING_WEBCAM')

    # ── Turtle goal (track car) ──────────────────────────────────────────────
    def _on_turtle_goal(self, msg: PoseStamped):
        if self._state == 'DRIVING_WEBCAM':
            # Preempt: switch to tracking immediately
            if self._goal_handle:
                self._goal_handle.cancel_goal_async()
                self._goal_handle = None
            self._send_goal(msg, 'DRIVING_TURTLE')
        elif self._state == 'SEARCHING':
            self._stop_rotation()
            self._send_goal(msg, 'DRIVING_TURTLE')
        elif self._state == 'IDLE':
            self._send_goal(msg, 'DRIVING_TURTLE')
        # DRIVING_TURTLE: handled by cooldown in turtlebot_track

    # ── Undocking ────────────────────────────────────────────────────────────
    def _start_undock(self):
        if not _HAS_DOCK or not self._undock.server_is_ready():
            self._is_docked = False
            self._state     = 'IDLE'
            if self._pending_goal:
                self._send_goal(self._pending_goal, 'DRIVING_WEBCAM')
                self._pending_goal = None
            return
        self._state = 'UNDOCKING'
        future = self._undock.send_goal_async(Undock.Goal())
        future.add_done_callback(lambda _: self.get_logger().info('[UNDOCK] started'))

    # ── Navigation ───────────────────────────────────────────────────────────
    def _send_goal(self, pose: PoseStamped, target_state: str):
        now = time.monotonic()
        if now - self._last_goal_t < self._cooldown and target_state == self._state:
            return
        if not self._nav.server_is_ready():
            self.get_logger().error('[NAV] server not ready')
            return
        self._state      = target_state
        self._last_goal_t = now
        goal             = NavigateToPose.Goal()
        goal.pose        = pose
        future = self._nav.send_goal_async(goal)
        future.add_done_callback(self._goal_response_cb)
        self.get_logger().info(f'[NAV] → {target_state} ({pose.pose.position.x:.2f}, {pose.pose.position.y:.2f})')

    def _goal_response_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self._state = 'IDLE'
            return
        self._goal_handle = handle
        handle.get_result_async().add_done_callback(self._result_cb)

    def _result_cb(self, future):
        prev           = self._state
        self._goal_handle = None
        if prev == 'DRIVING_TURTLE' and not self._turtle_det:
            self._state        = 'SEARCHING'
            self._search_start = time.monotonic()
            self.get_logger().warn('[SEARCH] Car lost — starting 360° rotation')
        else:
            self._state = 'IDLE'
            self.get_logger().info('[NAV] Goal reached → IDLE')

    # ── Search rotation (10 Hz) ──────────────────────────────────────────────
    def _search_loop(self):
        if self._state != 'SEARCHING':
            return
        if time.monotonic() - self._search_start >= self._search_dur:
            self._stop_rotation()
            self._state = 'IDLE'
            self.get_logger().info('[SEARCH] 360° complete → IDLE')
        else:
            twist = Twist()
            twist.angular.z = self._search_speed
            self._cmd_pub.publish(twist)

    def _stop_rotation(self):
        self._cmd_pub.publish(Twist())

    # ── State broadcast (2 Hz) ───────────────────────────────────────────────
    def _publish_state(self):
        self._state_pub.publish(String(data=self._state))


def main(args=None):
    rclpy.init(args=args)
    node = TurtlebotStateManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
