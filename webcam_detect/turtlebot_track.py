#!/usr/bin/env python3
"""
TurtleBot OAK-D YOLO car tracker.

Pipeline (5 Hz):
  1. Sync RGB (compressed) + depth images by timestamp.
  2. Run YOLO — detect 'car'.
  3. Sample depth at the bounding-box centre → 3-D position in camera frame.
  4. Transform to map frame via TF2.
  5. Build a standoff nav goal (STOP_DIST metres in front of car).
  6. Publish /nav_goal_request_turtle  (state machine drives to it)
     Publish /turtle_car_detected      (state machine reacts to loss)
  7. Play a proximity tone whose frequency rises as the car gets closer.

Search rotation and Nav2 dispatch are handled by turtlebot_state.py.
"""

import math
import time
import threading

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from builtin_interfaces.msg import Duration as RosDuration
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped, Quaternion
from irobot_create_msgs.msg import AudioNote, AudioNoteVector
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CameraInfo, CompressedImage, Image as ROSImage
from std_msgs.msg import Bool
import tf2_geometry_msgs          # noqa: F401 — registers PointStamped with tf2
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO


# ── Constants ────────────────────────────────────────────────────────────────
STOP_DIST      = 0.60   # metres — standoff distance; robot stops here
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45
IMG_SIZE       = 640
GOAL_COOLDOWN  = 2.0    # seconds between nav goal publications

# Distance → tone frequency (Hz).  0 means silence.
DIST_TONES = [
    (1.30, 100),
    (1.00, 300),
    (0.80, 500),
    (0.60, 800),
]


def _freq_for_dist(dist: float) -> int:
    """Return tone frequency for the given distance, or 0 for silence."""
    if dist <= STOP_DIST or dist > DIST_TONES[0][0]:
        return 0
    for threshold, freq in DIST_TONES:
        if dist >= threshold:
            return freq
    return DIST_TONES[-1][1]


def _make_note(freq: int, duration_sec: float) -> AudioNote:
    note = AudioNote()
    note.frequency = freq
    note.max_runtime = RosDuration(
        sec=int(duration_sec),
        nanosec=int((duration_sec % 1) * 1e9),
    )
    return note


# ── Main node ────────────────────────────────────────────────────────────────
class TurtlebotTracker(Node):
    def __init__(self, model: YOLO):
        super().__init__('turtlebot_tracker')

        self.model  = model
        self.bridge = CvBridge()
        self.lock   = threading.Lock()
        self._cur_freq = 0   # updated by _tick, consumed by _sound_timer

        ns = self.get_namespace().rstrip('/')

        self.declare_parameter('rgb_topic',         f'{ns}/oakd/rgb/image_raw/compressed')
        self.declare_parameter('depth_topic',       f'{ns}/oakd/stereo/image_raw')
        self.declare_parameter('camera_info_topic', f'{ns}/oakd/rgb/camera_info')
        self.declare_parameter('target_frame',      'map')
        self.declare_parameter('base_frame',        'base_link')
        self.declare_parameter('min_depth',         0.2)
        self.declare_parameter('max_depth',         5.0)
        self.declare_parameter('show_window',       True)
        self.declare_parameter('sync_slop',         1.0)   # max timestamp diff (s) for RGB+depth sync
        self.declare_parameter('send_nav_goal',     True)  # accepted for compatibility; Nav2 is now handled by turtlebot_state

        self.rgb_topic   = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.info_topic  = self.get_parameter('camera_info_topic').value
        self.tgt_frame   = self.get_parameter('target_frame').value
        self.base_frame  = self.get_parameter('base_frame').value
        self.min_depth   = float(self.get_parameter('min_depth').value)
        self.max_depth   = float(self.get_parameter('max_depth').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        sync_slop        = float(self.get_parameter('sync_slop').value)

        # Shared image state
        self.rgb_image    = None
        self.depth_image  = None
        self.depth_frame  = None
        self.display_img  = None
        self.K            = None
        self.info_w = self.info_h = 0

        self.last_goal_t  = 0.0

        # TF2
        self.tf_buf = Buffer()
        self.tf_lst = TransformListener(self.tf_buf, self)

        # Publishers
        self.goal_pub  = self.create_publisher(PoseStamped,   '/nav_goal_request_turtle', 1)
        self.det_pub   = self.create_publisher(Bool,          '/turtle_car_detected',     1)
        self.rgb_pub   = self.create_publisher(ROSImage, f'{ns}/yolo_car_rgb',            1)
        self.audio_pub = self.create_publisher(AudioNoteVector, f'{ns}/cmd_audio',        10)

        # Subscriptions
        self.create_subscription(CameraInfo, self.info_topic, self._on_info, qos_profile_sensor_data)

        self.rgb_sub   = Subscriber(self, CompressedImage, self.rgb_topic,   qos_profile=qos_profile_sensor_data)
        self.depth_sub = Subscriber(self, ROSImage,        self.depth_topic, qos_profile=qos_profile_sensor_data)
        self.ts = ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], queue_size=20, slop=sync_slop)
        self.ts.registerCallback(self._on_sync)

        # GUI thread
        self._gui_stop = threading.Event()
        threading.Thread(target=self._gui_loop, daemon=True).start()

        # Sound timer: publishes a note every 0.5 s; duration 0.6 s avoids gaps
        self.create_timer(0.5, self._sound_timer)

        # 5 s startup delay so TF tree stabilises before we start inferring
        self._start_timer = self.create_timer(5.0, self._start)
        self.get_logger().info('TurtlebotTracker init — waiting 5 s for TF')

    def _start(self):
        self.create_timer(0.2, self._tick)   # 5 Hz processing
        self._start_timer.cancel()
        self.get_logger().info('TurtlebotTracker started (5 Hz)')

    # ── Camera intrinsics ────────────────────────────────────────────────────
    def _on_info(self, msg: CameraInfo):
        with self.lock:
            if self.K is None:
                self.K      = np.array(msg.k, dtype=np.float32).reshape(3, 3)
                self.info_w = msg.width
                self.info_h = msg.height
                self.get_logger().info(f'Camera intrinsics received: fx={self.K[0,0]:.1f}')

    # ── Synced RGB + depth ───────────────────────────────────────────────────
    def _on_sync(self, rgb_msg: CompressedImage, depth_msg: ROSImage):
        try:
            rgb   = cv2.imdecode(np.frombuffer(rgb_msg.data, np.uint8), cv2.IMREAD_COLOR)
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'Image conversion error: {e}')
            return
        if rgb is None or rgb.size == 0 or depth is None:
            return
        with self.lock:
            first = self.rgb_image is None
            self.rgb_image   = rgb
            self.depth_image = depth
            self.depth_frame = depth_msg.header.frame_id
        if first:
            self.get_logger().info(
                f'[SYNC] First RGB+depth pair received  '
                f'rgb={rgb.shape}  depth={depth.shape}  '
                f'depth_frame={depth_msg.header.frame_id}')

    # ── Main 5 Hz tick ───────────────────────────────────────────────────────
    def _tick(self):
        with self.lock:
            rgb   = self.rgb_image.copy()  if self.rgb_image   is not None else None
            depth = self.depth_image.copy() if self.depth_image is not None else None
            fid   = self.depth_frame
            K     = self.K.copy()          if self.K           is not None else None

        if rgb is None or depth is None:
            self.get_logger().warn(
                'Waiting for synced RGB+depth — check topic names and sync_slop',
                throttle_duration_sec=5.0)
            return
        if K is None:
            self.get_logger().warn(
                'Waiting for camera intrinsics (CameraInfo)',
                throttle_duration_sec=5.0)
            return

        detections  = self._detect(rgb)
        best        = self._best_with_depth(detections, depth, rgb.shape)
        detected    = best is not None

        self.det_pub.publish(Bool(data=detected))

        rgb_disp = rgb.copy()

        if detected:
            self._cur_freq = _freq_for_dist(best['depth_m'])
            self._annotate(rgb_disp, best)
            self._maybe_publish_goal(best, K, rgb.shape, fid)
        else:
            self._cur_freq = 0

        with self.lock:
            self.display_img = rgb_disp.copy()

        self.rgb_pub.publish(self.bridge.cv2_to_imgmsg(rgb_disp, encoding='bgr8'))

    # ── YOLO detection ───────────────────────────────────────────────────────
    def _detect(self, image):
        try:
            results = self.model.track(
                source=image, stream=False, persist=True,
                conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, imgsz=IMG_SIZE, verbose=False,
            )
        except Exception as e:
            self.get_logger().error(f'YOLO error: {e}')
            return []
        boxes = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls = int(box.cls[0])
                if r.names[cls].lower() != 'car':
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                boxes.append((x1, y1, x2, y2, conf))
        return boxes

    def _best_with_depth(self, boxes, depth, rgb_shape):
        best = None
        rh, rw = rgb_shape[:2]
        for (x1, y1, x2, y2, conf) in boxes:
            u, v    = (x1 + x2) // 2, (y1 + y2) // 2
            depth_m = self._sample_depth(depth, u, v, rw, rh)
            if depth_m is None:
                continue
            if best is None or conf > best['conf']:
                best = {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                        'u': u, 'v': v, 'depth_m': depth_m, 'conf': conf}
        return best

    # ── Depth sampling ───────────────────────────────────────────────────────
    def _sample_depth(self, depth, u, v, rgb_w, rgb_h):
        """
        Given a pixel (u, v) in the RGB image, return the real-world distance
        (in metres) to the object at that pixel using the depth image.

        Why this is non-trivial
        ----------------------
        The OAK-D has two separate sensors:
          • An RGB camera  (e.g. 1280×720)
          • A depth camera (e.g.  640×400)  ← different resolution!

        So pixel (u, v) in RGB does NOT directly correspond to pixel (u, v)
        in the depth image. We must scale the coordinates proportionally.

        Also, a single depth pixel is often noisy or invalid (0, NaN, inf).
        To get a stable reading we sample a small patch around the target
        pixel and take the median of the valid values.
        """

        dh, dw = depth.shape[:2]   # depth image dimensions (may differ from RGB)

        # ── Step 1: Map RGB pixel → depth pixel ──────────────────────────────
        # If RGB is 1280×720 and depth is 640×400:
        #   du = u * (640 / 1280) = u / 2
        #   dv = v * (400 / 720) ≈ v * 0.56
        # np.clip keeps the result inside valid image bounds [0, width-1].
        du = int(np.clip(round(u * dw / max(rgb_w, 1)), 0, dw - 1))
        dv = int(np.clip(round(v * dh / max(rgb_h, 1)), 0, dh - 1))

        # ── Step 2: Extract a small patch around the mapped pixel ─────────────
        # A single pixel can be 0 (no reading) or noisy.
        # We sample a 9×9 neighbourhood (radius r=4 → 2r+1 = 9 pixels wide).
        # min/max clamps the slice so it never goes outside the image border.
        r = 4
        patch = depth[
            max(0, dv - r) : min(dh, dv + r + 1),   # rows
            max(0, du - r) : min(dw, du + r + 1),   # cols
        ].astype(np.float32)

        if patch.size == 0:
            return None   # mapped pixel was outside the depth image entirely

        # ── Step 3: Convert raw sensor values → metres ────────────────────────
        # OAK-D stereo depth is stored as uint16 in **millimetres**.
        # e.g. a raw value of 1500 means 1500 mm = 1.5 m.
        # Dividing by 1000 converts to metres.
        # (float32 depth images are already in metres → no conversion needed)
        if depth.dtype == np.uint16:
            patch *= 0.001   # mm → m

        # ── Step 4: Remove invalid values ────────────────────────────────────
        # Depth sensors produce NaN, inf, 0, or out-of-range values for:
        #   • reflective/transparent surfaces (mirrors, glass)
        #   • pixels too close  (< min_depth, e.g. 0.2 m)
        #   • pixels too far    (> max_depth, e.g. 5.0 m)
        #   • stereo matching failures (value = 0)
        valid = patch[np.isfinite(patch)]                                  # remove NaN / inf
        valid = valid[(valid >= self.min_depth) & (valid <= self.max_depth)]  # range filter

        if valid.size == 0:
            return None   # no usable depth reading in the entire patch

        # ── Step 5: Return the median ─────────────────────────────────────────
        # Median is much more robust than mean against outlier pixels.
        # Even if 40% of the patch is noise, the median gives a stable result.
        return float(np.median(valid))

    # ── Nav goal ─────────────────────────────────────────────────────────────
    def _maybe_publish_goal(self, best, K, rgb_shape, camera_frame):
        if time.monotonic() - self.last_goal_t < GOAL_COOLDOWN:
            return

        pt_cam = self._pixel_to_camera(best['u'], best['v'], best['depth_m'],
                                       K, rgb_shape, camera_frame)
        if pt_cam is None:
            return
        try:
            pt_map = self.tf_buf.transform(pt_cam, self.tgt_frame, timeout=Duration(seconds=1.0))
        except TransformException as e:
            self.get_logger().warn(f'TF: {e}', throttle_duration_sec=2.0)
            return

        goal = self._standoff_goal(pt_map)
        self.goal_pub.publish(goal)
        self.last_goal_t = time.monotonic()

    def _pixel_to_camera(self, u, v, depth_m, K, rgb_shape, frame_id):
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        if fx == 0 or fy == 0:
            return None
        rh, rw = rgb_shape[:2]
        iw = self.info_w or rw
        ih = self.info_h or rh
        u_s = u * iw / max(rw, 1)
        v_s = v * ih / max(rh, 1)
        pt  = PointStamped()
        pt.header.stamp    = Time().to_msg()
        pt.header.frame_id = frame_id
        pt.point.x = (u_s - cx) * depth_m / fx
        pt.point.y = (v_s - cy) * depth_m / fy
        pt.point.z = depth_m
        return pt

    def _standoff_goal(self, pt_map: PointStamped) -> PoseStamped:
        tx, ty = pt_map.point.x, pt_map.point.y
        # Try to get robot position for standoff direction; fall back to target
        rx, ry = self._robot_xy()
        if rx is not None:
            dx, dy = tx - rx, ty - ry
            d = math.hypot(dx, dy)
            if d > STOP_DIST:
                tx -= dx / d * STOP_DIST
                ty -= dy / d * STOP_DIST
            else:
                tx, ty = rx, ry
        yaw = math.atan2(pt_map.point.y - ty, pt_map.point.x - tx)
        pose = PoseStamped()
        pose.header.frame_id = self.tgt_frame
        pose.header.stamp    = self.get_clock().now().to_msg()
        pose.pose.position.x = tx
        pose.pose.position.y = ty
        pose.pose.orientation = Quaternion(x=0.0, y=0.0,
                                           z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        return pose

    def _robot_xy(self):
        try:
            tf = self.tf_buf.lookup_transform(
                self.tgt_frame, self.base_frame, Time(), timeout=Duration(seconds=0.5))
            return tf.transform.translation.x, tf.transform.translation.y
        except TransformException:
            return None, None

    # ── Proximity sound (2 Hz) ───────────────────────────────────────────────
    def _sound_timer(self):
        msg = AudioNoteVector()
        msg.append = False
        if self._cur_freq > 0:
            msg.notes = [_make_note(self._cur_freq, 0.6)]
        else:
            msg.notes = []
        self.audio_pub.publish(msg)

    # ── Annotation ───────────────────────────────────────────────────────────
    def _annotate(self, img, best):
        x1, y1, x2, y2 = best['x1'], best['y1'], best['x2'], best['y2']
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"car {best['conf']:.2f} {best['depth_m']:.2f}m",
                    (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ── GUI ──────────────────────────────────────────────────────────────────
    def _gui_loop(self):
        if self.show_window:
            cv2.namedWindow('TurtlebotTracker', cv2.WINDOW_NORMAL)
        while not self._gui_stop.is_set():
            with self.lock:
                img = self.display_img.copy() if self.display_img is not None else None
            if self.show_window and img is not None:
                cv2.imshow('TurtlebotTracker', img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    rclpy.shutdown()
                    break
            else:
                time.sleep(0.05)

    def destroy_node(self):
        self._gui_stop.set()
        # Silence the robot speaker on shutdown
        silence = AudioNoteVector()
        silence.append = False
        silence.notes  = []
        self.audio_pub.publish(silence)
        cv2.destroyAllWindows()
        super().destroy_node()


# ── Entry point ──────────────────────────────────────────────────────────────
def _find_model():
    from pathlib import Path
    try:
        from ament_index_python.packages import get_package_share_directory
        p = Path(get_package_share_directory('webcam_detect')) / 'resource' / 'best_turtlebot.pt'
        if p.exists():
            return p
    except Exception:
        pass
    fallback = Path(__file__).resolve().parent.parent / 'resource' / 'best_turtlebot.pt'
    return fallback


def main():
    import sys
    model_path = _find_model()
    if not model_path.exists():
        print(f'Model not found: {model_path}')
        sys.exit(1)
    model = YOLO(str(model_path))

    rclpy.init()
    node     = TurtlebotTracker(model)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
