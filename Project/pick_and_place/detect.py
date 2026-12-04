
#!/usr/bin/env python3
"""
Unified ZED2 detection pipeline.

Supports:
- Blue Duplo: ZED depth-based position estimation.
- ArUco Duplo: Marker pose-based position estimation.

Both detectors return the same DetectionResult data class.
"""

import threading

import cv2
import numpy as np
import rospy
import tf

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image, CameraInfo


class DetectionResult():
    """Object detection result class."""

    def __init__(self, coordinates, pixel, depth, label, bbox):
        self.coordinates = (float(coordinates[0]), float(coordinates[1]), float(coordinates[2]))
        self.pixel = (int(pixel[0]), int(pixel[1]))
        self.depth = float(depth)
        self.label = label
        self.bbox = bbox

    def as_dict(self):
        """Return data as dict"""
        return {
            "x": self.coordinates[0],
            "y": self.coordinates[1],
            "z": self.coordinates[2],
            "pixel_x": self.pixel[0],
            "pixel_y": self.pixel[1],
            "depth": self.depth,
            "label": self.label,
            "bbox": self.bbox,
        }

    def __repr__(self):
        return (
            f"DetectionResult(x={self.coordinates[0]:.3f}, y={self.coordinates[1]:.3f}, z={self.coordinates[2]:.3f}, "
            f"pixel=({self.pixel[0]}, {self.pixel[1]}), depth={self.depth:.3f}, label={self.label})"
        )


class ZedDetector():
    """
    General ZED2 detection pipeline.

    The injected object detector determines how 3D position
    is estimated:

    - camera_position available: use ArUco pose estimation.
    - camera_position unavailable: use ZED depth data.
    """

    def __init__(self, detector):
        self.detector = detector

        # Get ROS parameters
        self.rgb_topic = rospy.get_param("~rgb_topic", "/zed2/zed_node/rgb/image_rect_color")
        self.depth_topic = rospy.get_param("~depth_topic", "/zed2/zed_node/depth/depth_registered")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/zed2/zed_node/rgb/camera_info")

        self.target_frame = rospy.get_param("~target_frame", "arm_base_link")
        self.required_depth_frames = rospy.get_param("~depth_frames", 5)
        self.depth_timeout = rospy.get_param("~depth_timeout", 5.0)
        self.min_depth = rospy.get_param("~min_depth", 0.05)
        self.preferred_depth = rospy.get_param("~preferred_depth", 0.29)
        self.max_depth = rospy.get_param("~max_depth", 0.35)
        self.min_valid_pixels = rospy.get_param("~min_valid_pixels", 5)

        # Logging
        rospy.loginfo("ZED2 DETECTION PIPELINE")
        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("Camera info: %s", self.camera_info_topic)
        rospy.loginfo("Target frame: %s", self.target_frame)
        rospy.loginfo("Detector: %s", self.detector.__class__.__name__)

        # CV / TF
        self.bridge = CvBridge()
        self.tf_listener = tf.TransformListener()

        # Thread safety
        self.data_lock = threading.Lock()

        # Camera data parameters
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_camera_info = None
        self.rgb_stamp = None
        self.depth_stamp = None
        self.depth_sequence = 0

        # Debug publishers
        self.debug_image_pub = rospy.Publisher("/pick_and_place/debug_image", Image, queue_size = 1)
        self.base_image_pub = rospy.Publisher("/pick_and_place/base_image", Image, queue_size = 1)

        # Subscribers
        self.rgb_sub = rospy.Subscriber(self.rgb_topic, Image, self.rgb_callback, queue_size = 1, buff_size = 2 ** 24)
        self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self.depth_callback, queue_size = 1, buff_size = 2 ** 24)
        self.camera_info_sub = rospy.Subscriber(self.camera_info_topic, CameraInfo, self.camera_info_callback, queue_size = 1)

    # Callbacks
    def rgb_callback(self, msg):
        """Called when image changes"""
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding = "bgr8")
            with self.data_lock:
                self.latest_rgb = image
                self.rgb_stamp = msg.header.stamp
        except CvBridgeError as error:
            rospy.logerr_throttle(2.0, "RGB CvBridge error: %s", str(error))

    def depth_callback(self, msg):
        """Called when depth image changes"""
        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding = "passthrough")
            depth = np.array(depth, dtype = np.float32)

            with self.data_lock:
                self.latest_depth = depth
                self.depth_stamp = msg.header.stamp
                self.depth_sequence += 1

        except CvBridgeError as error:
            rospy.logerr_throttle(2.0, "Depth CvBridge error: %s", str(error))

    def camera_info_callback(self, msg):
        """Called when camera info changes"""
        with self.data_lock:
            self.latest_camera_info = msg

    # Camera data
    def latest_camera_frame(self):
        """Get camera info"""
        with self.data_lock:
            if self.latest_camera_info is not None:
                return self.latest_camera_info.header.frame_id

        return "zed2_left_camera_optical_frame"

    def get_camera_snapshot(self):
        """Get snapshots from camera"""
        with self.data_lock:
            if self.latest_rgb is None or self.latest_camera_info is None:
                return None

            return {
                "rgb": self.latest_rgb.copy(),
                "depth": (self.latest_depth.copy() if self.latest_depth is not None else None),
                "camera_info": self.latest_camera_info,
                "rgb_stamp": self.rgb_stamp,
                "depth_stamp": self.depth_stamp,
                "depth_sequence": self.depth_sequence,
            }

    def wait_for_camera_data(self, timeout=10.0):
        """Wait for camera data required by the selected detector."""

        requires_depth = getattr(self.detector, "requires_depth", True)
        rospy.loginfo("Waiting for camera data. Requires depth: %s", requires_depth)

        start_time = rospy.Time.now()
        rate = rospy.Rate(20)

        while not rospy.is_shutdown():
            snapshot = self.get_camera_snapshot()
            if snapshot is not None:
                if not requires_depth or snapshot["depth"] is not None:
                    rospy.loginfo("Required camera data received.")
                    return True
            elapsed = (rospy.Time.now() - start_time).to_sec()
            if elapsed > timeout:
                rospy.logerr("Timed out waiting for camera data.")
                return False
            rate.sleep()
        return False

    # Depth estimation
    def get_depth_from_center(self, depth_image, center, radius = 10):
        """Estimate depth around the detected object center."""
        cx, cy = center
        h, w = depth_image.shape[:2]
        x1 = max(0, cx - radius)
        x2 = min(w, cx + radius + 1)
        y1 = max(0, cy - radius)
        y2 = min(h, cy + radius + 1)
        roi = depth_image[y1:y2, x1:x2]

        if roi.size == 0:
            return None

        valid = roi[(np.isfinite(roi) & (roi > self.min_depth) & (roi <= self.max_depth))]

        if valid.size < self.min_valid_pixels:
            return None

        return float(np.median(valid))

    def get_depth_from_bbox(self, depth_image, bbox):
        """Estimate depth from the inner region of the bounding box."""

        x, y, w, h = bbox
        margin_x = int(0.10 * w)
        margin_y = int(0.10 * h)
        bb = [
            (max(0, x + margin_x), min(depth_image.shape[1], x + w - margin_x)),
            (max(0, y + margin_y), min(depth_image.shape[0], y + h - margin_y))
        ]
        if bb[0][1] <= bb[0][0] or bb[1][1] <= bb[1][0]:
            return None

        roi = depth_image[bb[1][0]:bb[1][1], bb[0][0]:bb[0][1]]
        if roi.size == 0:
            return None

        valid = roi[(np.isfinite(roi) & (roi > self.min_depth) & (roi <= self.max_depth))]
        if valid.size == 0:
            return None
        preferred = valid[valid <= self.preferred_depth]
        fallback = valid[valid > self.preferred_depth]
        rospy.loginfo("BBOX depth: valid=%d, preferred=%d, fallback=%d", valid.size, preferred.size, fallback.size)
        if preferred.size >= self.min_valid_pixels:
            return float(np.median(preferred))
        if fallback.size >= self.min_valid_pixels:
            return float(np.median(fallback))

        return None

    def get_single_depth_estimate(self, depth_image, bbox, center):
        """Estimate depth. Try center depth first, then bounding box depth."""

        center_depth = self.get_depth_from_center(depth_image, center)
        if center_depth is not None:
            rospy.loginfo("Center depth: %.3f m", center_depth)
            return center_depth
        rospy.logwarn("Center: insufficient valid depth pixels.")

        bb_depth = self.get_depth_from_bbox(depth_image, bbox)
        if bb_depth is not None:
            rospy.loginfo("BB depth: %.3f m", bb_depth)
            return bb_depth
        rospy.logwarn("BB: insufficient valid depth pixels.")

        return None

    # Multi-frame depth collection
    def collect_depth_estimates(self, bb, center, last_sequence):
        """Collect multiple valid estimates from new depth frames."""

        rospy.loginfo("Collecting %d valid depth estimates...", self.required_depth_frames)
        estimates = []

        start_time = rospy.Time.now()
        attempts = 0
        rate = rospy.Rate(20)

        while not rospy.is_shutdown():
            elapsed = (rospy.Time.now() - start_time).to_sec()
            if elapsed >= self.depth_timeout:
                rospy.logwarn("Depth collection timeout after %.2f sec.", elapsed)
                break

            with self.data_lock:
                if self.latest_depth is None or self.depth_sequence <= last_sequence:
                    depth_image = None
                    current_sequence = last_sequence
                else:
                    depth_image = self.latest_depth.copy()
                    current_sequence = self.depth_sequence

            if depth_image is None:
                rate.sleep()
                continue

            last_sequence = current_sequence
            attempts += 1

            depth = self.get_single_depth_estimate(depth_image, bb, center)
            if depth is not None:
                estimates.append(depth)
                rospy.loginfo("Depth estimate %d/%d: %.3f m", len(estimates), self.required_depth_frames, depth)
            else:
                rospy.logwarn("Depth attempt %d failed (%d/%d valid).", attempts, len(estimates), self.required_depth_frames)

            if len(estimates) >= self.required_depth_frames:
                break

            rate.sleep()

        rospy.loginfo("Depth collection complete: %d/%d valid estimates.", len(estimates), self.required_depth_frames)
        rospy.loginfo("Depth estimates: %s", [round(value, 3) for value in estimates])

        return estimates

    def calculate_best_depth(self, estimates):
        """Calculate a robust final depth estimate."""

        if not estimates:
            return None

        values = np.asarray(estimates, dtype = np.float32)
        values = values[np.isfinite(values) & (values > self.min_depth) & (values <= self.max_depth)]
        if values.size == 0:
            return None

        preferred = values[values <= self.preferred_depth]
        fallback = values[values > self.preferred_depth]
        rospy.loginfo("Depth statistics: min=%.3f median=%.3f max=%.3f", float(np.min(values)), float(np.median(values)), float(np.max(values)))
        if preferred.size > 0:
            final_depth = float(np.median(preferred))
            rospy.loginfo("Using preferred depth: %.3f m", final_depth)
            return final_depth
        if fallback.size > 0:
            final_depth = float(np.median(fallback))
            rospy.logwarn("Using fallback depth: %.3f m", final_depth)
            return final_depth

        return None

    # Pixel to 3d
    def pixel_to_3d(self, pixel_x, pixel_y, depth, camera_info = None):
        """Convert image coordinates and depth into camera coordinates."""

        if camera_info is None:
            with self.data_lock:
                camera_info = self.latest_camera_info

        if camera_info is None:
            rospy.logerr("No camera info available.")
            return None

        k = camera_info.K

        f = (float(k[0]), float(k[4]))
        c = (float(k[2]), float(k[5]))

        if f[0] == 0.0 or f[1] == 0.0:
            rospy.logerr("Invalid camera calibration.")
            return None

        x = (float(pixel_x) - c[0]) * depth / f[0]
        y = (float(pixel_y) - c[1]) * depth / f[1]
        z = depth

        return x, y, z

    # TF transformation
    def transform_to_target_frame(self, x, y, z, source_frame):
        """Transform camera coordinates into the robot arm frame."""

        point_stamped = PointStamped()
        point_stamped.header.stamp = rospy.Time(0)
        point_stamped.header.frame_id = source_frame
        point_stamped.point.x = x
        point_stamped.point.y = y
        point_stamped.point.z = z

        try:
            self.tf_listener.waitForTransform(self.target_frame, source_frame, rospy.Time(0), rospy.Duration(2.0))
            transformed = self.tf_listener.transformPoint(self.target_frame, point_stamped)

            # Camera corrections.
            transformed.point.x -= 0.05
            transformed.point.y = 0.0
            transformed.point.z += 0.18

            return transformed

        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as error:
            rospy.logerr("TF transform failed: %s -> %s: %s", source_frame, self.target_frame, str(error))
            return None

    def publish_debug_image(self, img_data, arm_position = None, stamp = None, frame_id = None):
        """
        Draw and publish detection debug image.  
        image_data = (image, bb, center, depth, label)
        """

        debug = img_data[0].copy()

        x, y, w, h = img_data[1]

        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.drawMarker(debug, (img_data[2][0], img_data[2][1]), (0, 0, 255), markerType = cv2.MARKER_CROSS, markerSize = 24, thickness = 3)
        label_y = max(25, y - 10)
        cv2.putText(debug, img_data[4], (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            debug,
            f"distance: {img_data[3]:.3f} m",
            (x, min(debug.shape[0] - 10, y + h + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )
        cv2.putText(debug, f"pixel: ({img_data[2][0]}, {img_data[2][1]})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        if arm_position is not None:
            arm_text = f"arm: x={arm_position.point.x:.3f} y={arm_position.point.y:.3f} z={arm_position.point.z:.3f}"
            cv2.putText(debug, arm_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding = "bgr8")
            debug_msg.header.stamp = stamp if stamp is not None else rospy.Time.now()
            debug_msg.header.frame_id = frame_id if frame_id else self.latest_camera_frame()

            self.debug_image_pub.publish(debug_msg)
        except CvBridgeError as error:
            rospy.logerr("Could not publish debug image: %s", str(error))

    # Detection
    def detect(self):
        """
        Run the complete detection pipeline.

        ArUco:
            Uses camera_position from marker pose estimation.

        Blue Duplo:
            Uses ZED depth measurements and median fusion.

        Returns:
            (True, DetectionResult) on success.
            (False, None) on failure.
        """

        if not self.wait_for_camera_data():
            return False, None

        snapshot = self.get_camera_snapshot()

        if snapshot is None:
            rospy.logwarn("Camera snapshot unavailable.")
            return False, None

        image = snapshot["rgb"]
        depth_image = snapshot["depth"]
        camera_info = snapshot["camera_info"]

        camera_stamp = snapshot["rgb_stamp"]
        camera_frame = camera_info.header.frame_id

        initial_depth_sequence = snapshot["depth_sequence"]

        rospy.loginfo("Starting object detection.")
        rospy.loginfo("Camera frame: %s", camera_frame)
        rospy.loginfo("Detector: %s", self.detector.__class__.__name__)

        # Camera calibration
        if hasattr(self.detector, "set_camera_info"):
            self.detector.set_camera_info(camera_info)
            rospy.loginfo("Camera calibration passed to detector")

        # Object detection
        try:
            detection = self.detector.detect(image)
        except Exception as error:
            rospy.logerr("Object detector failed: %s", str(error))
            return False, None

        if detection is None:
            rospy.logwarn("No valid target detected.")
            return False, None

        bbox = detection["bbox"]
        center = detection["center"]
        label = detection.get("label", "OBJECT")
        pixel_x, pixel_y = center
        rospy.loginfo("Object detected: %s, bbox=%s, center=%s", label, bbox, center)

        # Select position estimation method
        camera_position = detection.get("camera_position")
        if camera_position is not None:
            # Aruco
            rospy.loginfo("Using ARUCO pose estimation.")

            camera_x = float(camera_position[0])
            camera_y = float(camera_position[1])
            camera_z = float(camera_position[2])

            if not np.all(np.isfinite([camera_x, camera_y, camera_z])):
                rospy.logerr("ArUco returned invalid camera position.")
                return False, None

            if camera_z <= 0.0:
                rospy.logerr("ArUco returned invalid distance: %.3f m", camera_z)
                return False, None

            rospy.loginfo("ArUco camera position: x=%.3f y=%.3f z=%.3f m", camera_x, camera_y, camera_z)

            depth = camera_z
        else:
            # ZED depth
            rospy.loginfo("Using ZED depth estimation.")

            if depth_image is None:
                rospy.logerr("No ZED depth image available.")
                return False, None

            if image.shape[:2] != depth_image.shape[:2]:
                rospy.logerr("RGB and depth dimensions do not match: rgb=%s, Depth=%s", image.shape[:2], depth_image.shape[:2])
                return False, None

            depth_estimates = self.collect_depth_estimates(bbox, center, last_sequence = initial_depth_sequence)
            if not depth_estimates:
                rospy.logerr("Could not obtain valid depth measurements.")
                self.publish_debug_image((image, bbox, center, 0.0, label + " - NO DEPTH"), stamp = camera_stamp, frame_id = camera_frame)
                return False, None

            # Finale depth
            depth = self.calculate_best_depth(depth_estimates)
            if depth is None:
                rospy.logerr("Depth measurements were invalid.")
                return False, None

            point_3d = self.pixel_to_3d(pixel_x, pixel_y, depth, camera_info)
            if point_3d is None:
                return False, None

            camera_x, camera_y, camera_z = point_3d

            rospy.loginfo("ZED camera position: x=%.3f y=%.3f z=%.3f m", camera_x, camera_y, camera_z)

        transformed = self.transform_to_target_frame(camera_x, camera_y, camera_z, camera_frame)
        if transformed is None:
            rospy.logerr("Could not transform detection into robot frame.")
            self.publish_debug_image((image, bbox, center, depth, label + " - TF ERROR"), stamp = camera_stamp, frame_id = camera_frame)
            return False, None

        rospy.loginfo("Position in %s: x=%.3f y=%.3f z=%.3f", self.target_frame, transformed.point.x, transformed.point.y, transformed.point.z)

        result = DetectionResult(
            coordinates = (transformed.point.x, transformed.point.y, transformed.point.z),
            pixel = (pixel_x, pixel_y),
            depth = depth,
            label = label,
            bbox = bbox
        )
        self.publish_debug_image((image, bbox, center, depth, label.upper()), transformed, camera_stamp, camera_frame)

        rospy.loginfo("Detection successfull")
        rospy.loginfo(result)
        return True, result
