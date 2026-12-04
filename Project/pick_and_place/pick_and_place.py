#!/usr/bin/env python3

import argparse
import math
import sys

import cv2
import numpy as np
import rospy
import tf
import moveit_commander

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose


class PickAndPlace(object):

    def __init__(self):
        rospy.init_node("pick_and_place")

        rospy.loginfo("========================================")
        rospy.loginfo("       PICK AND PLACE")
        rospy.loginfo("========================================")

        # ROS parameters
        self.rgb_topic = rospy.get_param( "~rgb_topic", "/zed2/zed_node/rgb/image_rect_color")

        self.depth_topic = rospy.get_param("~depth_topic", "/zed2/zed_node/depth/depth_registered")

        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/zed2/zed_node/rgb/camera_info")
        self.target_frame = rospy.get_param("~target_frame", "arm_base_link")

        rospy.loginfo("RGB topic: %s", self.rgb_topic)
        rospy.loginfo("Depth topic: %s", self.depth_topic)
        rospy.loginfo("Camera info: %s", self.camera_info_topic)
        rospy.loginfo("Target frame: %s", self.target_frame)

        # CV / TF
        self.bridge = CvBridge()
        self.tf_listener = tf.TransformListener()

        # Latest camera data
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_camera_info = None

        self.rgb_stamp = None
        self.depth_stamp = None
        self.pick_target = None # Last successful pick target

        # Debug image publisher
        self.debug_image_pub = rospy.Publisher("/pick_and_place/debug_image", Image, queue_size=1)

        # Subscribers

        self.rgb_sub = rospy.Subscriber(self.rgb_topic, Image, self.rgb_callback, queue_size=1, buff_size=2 ** 24)
        self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self.depth_callback, queue_size=1, buff_size=2 ** 24)
        self.camera_info_sub = rospy.Subscriber(self.camera_info_topic, CameraInfo, self.camera_info_callback, queue_size=1)

        # ------------------------------------------------------------
        # Detection settings
        # ------------------------------------------------------------

        # Blue HSV range.
        #
        # These values are deliberately reasonably broad to start with.
        self.blue_lower = np.array([95, 90, 35])
        self.blue_upper = np.array([130, 255, 255])

        # Minimum contour area in pixels.
        self.min_blue_area = rospy.get_param("~min_blue_area", 500.0)

        # Maximum number of pixels allowed to be away from the
        # bounding box center when sampling depth.
        self.depth_sample_radius = rospy.get_param("~depth_sample_radius", 8)

        rospy.loginfo("Debug image topic: /pick_and_place/debug_image")

        # MoveIt
        moveit_commander.roscpp_initialize(sys.argv)

        self.move_group_name = rospy.get_param("~move_group", "arm")

        rospy.loginfo(f"Initializing MoveIt move group: {self.move_group_name}")

        self.move_group = moveit_commander.MoveGroupCommander(self.move_group_name)
        #self.move_group.set_pose_reference_frame("arm_base_link")
        rospy.loginfo(f"Pose reference frame: {self.move_group.get_pose_reference_frame()}")


        # Precision
        self.move_group.set_goal_position_tolerance(0.005)
        self.move_group.set_goal_orientation_tolerance(0.05)

        self.move_group.set_planning_time(5.0)
        self.move_group.set_num_planning_attempts(10)

        # Scale maximum joint velocity and acceleration.
        #
        # 1.0 = 100 %
        # 0.5 = 50 %
        # 0.1 = 10 %
        #
        # Start slow for testing.
        self.move_group.set_max_velocity_scaling_factor(0.10)
        self.move_group.set_max_acceleration_scaling_factor(0.10)

        rospy.loginfo("MoveIt velocity scaling: 10%%")
        rospy.loginfo("MoveIt acceleration scaling: 10%%")

        rospy.loginfo(f"MoveIt initialized. Planning frame: {self.move_group.get_planning_frame()}")
        rospy.loginfo(f"End effector: {self.move_group.get_end_effector_link()}")


    # ROS callbacks
    def rgb_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            self.latest_rgb = image
            self.rgb_stamp = msg.header.stamp

        except CvBridgeError as e:
            rospy.logerr_throttle(2.0, "RGB CvBridge error: %s", str(e))

    def depth_callback(self, msg):
        try:
            # ZED depth is normally published as 32FC1.
            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="passthrough"
            )

            self.latest_depth = np.array(depth, dtype=np.float32)
            self.depth_stamp = msg.header.stamp

        except CvBridgeError as e:
            rospy.logerr_throttle(2.0, "Depth CvBridge error: %s", str(e))

    def camera_info_callback(self, msg):
        self.latest_camera_info = msg

    # Utility
    def wait_for_camera_data(self, timeout=10.0):
        rospy.loginfo("Waiting for ZED2 data...")
        start_time = rospy.Time.now()
        rate = rospy.Rate(20)

        while not rospy.is_shutdown():

            if (
                self.latest_rgb is not None
                and self.latest_depth is not None
                and self.latest_camera_info is not None
            ):
                rospy.loginfo("ZED2 data received.")
                return True

            if (rospy.Time.now() - start_time).to_sec() > timeout:
                rospy.logerr("Timed out waiting for ZED2 data.")
                return False

            rate.sleep()

        return False

    # Blue Duplo detection
    def detect_blue_duplo(self, image):
        """
        Detect a blue Duplo brick in the robot's workspace.
        """

        # Workspace ROI
        image_height, image_width = image.shape[:2]

        roi_x1 = 300
        roi_y1 = 140
        roi_x2 = min(600, image_width)
        roi_y2 = min(350, image_height)

        # Make sure ROI is valid
        if roi_x1 >= roi_x2 or roi_y1 >= roi_y2:
            rospy.logerr("Invalid detection ROI.")
            return None

        roi = image[roi_y1:roi_y2, roi_x1:roi_x2]

        # HSV Conversion
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        lower_blue = np.array([95, 90, 35], dtype=np.uint8)
        upper_blue = np.array([130, 255, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        # Morphological Filtering

        # Remove small isolated noise.
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Find Contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            rospy.logwarn("No blue contours found inside workspace ROI.")
            return None

        # Candidate Filter
        candidates = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Area
            if area < 800:
                rospy.loginfo("Rejected: area too small: %.1f", area)
                continue

            if area > 15000:
                rospy.loginfo(f"Rejecting very large blue candidate: area={area}")
                continue

            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)
            rospy.loginfo(
                "RAW BLUE CONTOUR: area=%.1f bbox=(%d,%d,%d,%d)",
                area, x, y, w, h
            )

            if w <= 0 or h <= 0:
                continue

            # Convert ROI coordinates back to full image coordinates.
            full_x = x + roi_x1
            full_y = y + roi_y1

            # Size filtering
            if w < 30 or w > 130:
                rospy.loginfo(f"Rejected: width={w}")
                continue

            if h < 30 or h > 110:
                rospy.loginfo(f"Rejected: height={h}")
                continue

            # Aspect ratio

            aspect_ratio = float(w) / float(h)

            if aspect_ratio < 0.55 or aspect_ratio > 2.0:
                rospy.loginfo("Rejected: aspect ratio=%.2f",aspect_ratio)
                continue

            # Solidity
            contour_area = float(area)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)

            if hull_area <= 0:
                continue

            solidity = contour_area / hull_area

            # Reject very fragmented/irregular blue regions.
            if solidity < 0.55:
                continue

            # Extent
            bbox_area = float(w * h)

            if bbox_area <= 0:
                continue

            extent = contour_area / bbox_area

            # A real object should occupy a reasonable part of its bounding box.
            if extent < 0.35:
                continue

            # Center
            cx = int(full_x + w / 2)
            cy = int(full_y + h / 2)

            # Scoring
            ideal_area = 4500.0
            area_difference = abs(area - ideal_area)
            area_score = max(0.0, 1.0 - area_difference / ideal_area)

            # Size score
            ideal_width = 85.0
            ideal_height = 75.0

            width_score = max(0.0, 1.0 - abs(float(w) - ideal_width) / ideal_width)
            height_score = max(0.0, 1.0 - abs(float(h) - ideal_height) / ideal_height)
            size_score = (width_score + height_score) / 2.0

            # Aspect ratio score
            ideal_aspect = ideal_width / ideal_height
            aspect_score = max(0.0, 1.0 - abs(aspect_ratio - ideal_aspect) / ideal_aspect)

            # Solidity score
            solidity_score = min(1.0, max(0.0, solidity))

            # Extent score
            extent_score = min(1.0, max(0.0, extent))

            # Position score
            expected_cx = 455.0
            expected_cy = 215.0

            dx = float(cx) - expected_cx
            dy = float(cy) - expected_cy

            distance = math.sqrt(dx * dx + dy * dy)

            position_score = max(0.0, 1.0 - distance / 180.0)

            # Final score

            score = (
                0.25 * area_score + 0.20 * size_score + 0.15 * aspect_score +
                0.15 * solidity_score + 0.10 * extent_score + 0.15 * position_score
            )

            candidate = {
                "contour": contour,
                "area": area,
                "bbox": (full_x, full_y, w, h),
                "center": (cx, cy),
                "aspect_ratio": aspect_ratio,
                "solidity": solidity,
                "extent": extent,
                "score": score
            }

            candidates.append(candidate)

            rospy.loginfo(
                f"Blue candidate: bbox=({full_x},{full_y},{w},{h}), area={area:.1f}, "
                f"aspect={aspect_ratio:.2f}, solidity={solidity:.2f}, extent={extent:.2f}, score={score:.3f}")

        # No valid candidate
        if not candidates:
            rospy.logwarn("Blue pixels found, but no candidate passed the Duplo shape/size filters.")
            return None

        # Select best candidate
        candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
        best = candidates[0]

        rospy.loginfo(
            f"Selected blue Duplo candidate: bbox=({best['bbox'][0]},{best['bbox'][1]},{best['bbox'][2]},{best['bbox'][3]}), "
            f"center=({best['center'][0]},{best['center'][1]}), area={best['area']:.1f}, score={best['score']:.3f}")

        return best

    # =================================================================
    # Depth handling
    # =================================================================

    def get_depth_samples(self, depth_image, cx, cy):
        """
        Get several depth samples around the detected center.

        Invalid values are discarded:
            NaN
            inf
            <= 0
            extremely large values
        """

        height, width = depth_image.shape[:2]

        radius = self.depth_sample_radius

        samples = []

        # Sample a small cross/grid around the center.
        offsets = [
            (0, 0),

            (-radius, 0),
            (radius, 0),

            (0, -radius),
            (0, radius),

            (-radius, -radius),
            (radius, -radius),

            (-radius, radius),
            (radius, radius),

            (-radius // 2, 0),
            (radius // 2, 0),

            (0, -radius // 2),
            (0, radius // 2),
        ]

        for dx, dy in offsets:
            px = cx + dx
            py = cy + dy

            if px < 0 or px >= width:
                continue
            if py < 0 or py >= height:
                continue

            value = float(depth_image[py, px])

            if not math.isfinite(value):
                continue
            if value <= 0.0:
                continue
            # Reject clearly invalid huge values.
            if value > 20.0:
                continue

            samples.append(value)

        return samples

    def get_robust_depth(self, depth_image, cx, cy):
        samples = self.get_depth_samples(depth_image, cx, cy)
        if not samples:
            return None, []
        samples_np = np.array(samples, dtype=np.float32)
        median_depth = float(np.median(samples_np))
        return median_depth, samples

    def get_median_depth(self, depth_image, cx, cy, radius=8):
        """
        Get a robust depth estimate around (cx, cy).
        """

        h, w = depth_image.shape[:2]

        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)

        samples = []

        for y in range(y0, y1):
            for x in range(x0, x1):
                value = depth_image[y, x]

                # Handle both float depth and integer depth.
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue

                # Reject invalid depth.
                if not np.isfinite(value):
                    continue

                if value <= 0.05:
                    continue

                # Reject obviously impossible values.
                if value > 10.0:
                    continue

                samples.append(value)

        if not samples:
            rospy.logwarn("No valid depth samples around pixel (%d, %d), radius=%d", cx, cy, radius)
            return None

        samples.sort()

        median_depth = float(np.median(samples))

        if median_depth > 0.8:
            rospy.logwarn(f"Unrealistic depth registered: {median_depth}. Retrying")
            return None

        rospy.loginfo(
            "Depth samples: %d valid values, min=%.3f m, median=%.3f m, max=%.3f m",
            len(samples),
            samples[0],
            median_depth,
            samples[-1]
        )

        return median_depth


    # Pixel -> 3D
    def pixel_to_3d(self, pixel_x, pixel_y, depth):

        if self.latest_camera_info is None:
            rospy.logerr(
                "No camera info available."
            )
            return None

        K = self.latest_camera_info.K

        fx = float(K[0])
        fy = float(K[4])
        cx = float(K[2])
        cy = float(K[5])

        if fx == 0.0 or fy == 0.0:
            rospy.logerr(
                "Invalid camera calibration: fx/fy are zero."
            )
            return None

        x = (float(pixel_x) - cx) * depth / fx
        y = (float(pixel_y) - cy) * depth / fy
        z = depth

        return x, y, z


    # TF transformation
    def transform_to_arm(self, x, y, z, source_frame):
        """
        Transform a 3D point from the ZED camera frame to arm_base_link.
        """

        point_stamped = PointStamped()

        point_stamped.header.stamp = rospy.Time(0)
        point_stamped.header.frame_id = source_frame

        point_stamped.point.x = x
        point_stamped.point.y = y
        point_stamped.point.z = z

        try:
            # Wait for the latest transform to become available.
            self.tf_listener.waitForTransform(
                self.target_frame,
                source_frame,
                rospy.Time(0),
                rospy.Duration(2.0)
            )

            transformed = self.tf_listener.transformPoint(
                self.target_frame,
                point_stamped
            )

            # Correct points based on pos of cam
            transformed.point.x = transformed.point.x - 0.04
            transformed.point.y = 0.0
            transformed.point.z = transformed.point.z + 0.18

            return transformed

        except (tf.Exception,
            tf.LookupException,
            tf.ConnectivityException,
            tf.ExtrapolationException) as e:

            rospy.logerr(
                "TF transform failed: %s -> %s: %s",
                source_frame,
                self.target_frame,
                str(e)
            )

            return None


    # Debug image
    def publish_debug_image(self, image, bbox, center, depth, label, arm_position=None):

        debug = image.copy()

        x, y, w, h = bbox
        cx, cy = center

        # Bounding box
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # Center marker
        cv2.drawMarker(debug, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=3)

        # Label
        label_y = max( 25, y - 10)

        cv2.putText(debug, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        # Depth
        depth_text = f"depth: {depth:.3f} m"

        cv2.putText(
            debug,
            depth_text,
            (x, min(debug.shape[0] - 10, y + h + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        # Camera pixel
        pixel_text = f"pixel: ({cx}, {cy})"

        cv2.putText(debug, pixel_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # Arm position
        if arm_position is not None:

            arm_x = arm_position.point.x
            arm_y = arm_position.point.y
            arm_z = arm_position.point.z

            arm_text = f"arm: x={arm_x:.3f} y={arm_y:.3f} z={arm_z:.3f}"

            cv2.putText(debug, arm_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

        # Publish
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding="bgr8")

            # Preserve original RGB timestamp if possible.
            if self.rgb_stamp is not None:
                debug_msg.header.stamp = self.rgb_stamp
            else:
                debug_msg.header.stamp = rospy.Time.now()

            debug_msg.header.frame_id = self.latest_camera_frame()
            self.debug_image_pub.publish(debug_msg)

        except CvBridgeError as e:
            rospy.logerr(f"Could not publish debug image: {str(e)}")


    # Camera frame
    def latest_camera_frame(self):

        if self.latest_camera_info is not None:
            return self.latest_camera_info.header.frame_id

        return "zed2_left_camera_optical_frame"


    # Detection
    def detect(self):
        """
        TODOC
        """

        rospy.loginfo("")
        rospy.loginfo("========================================")
        rospy.loginfo("       BLUE DUPLO DETECTION")
        rospy.loginfo("========================================")

        if not self.wait_for_camera_data():
            return False

        # Get current image
        image = self.latest_rgb.copy()
        depth_image = self.latest_depth.copy()

        camera_frame = self.latest_camera_frame()

        rospy.loginfo(f"RGB image size: {image.shape[1]}x{image.shape[0]}")
        rospy.loginfo(f"Depth image size: {depth_image.shape[1]}x{depth_image.shape[0]}")
        rospy.loginfo(f"Camera frame: {camera_frame}")

        # Detect blue object
        detection = self.detect_blue_duplo(image)

        if detection is None:
            rospy.logwarn("No valid blue Duplo candidate detected.")

            # Publish original image to inspect it.
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")

                if self.rgb_stamp is not None:
                    debug_msg.header.stamp = self.rgb_stamp

                debug_msg.header.frame_id = camera_frame

                self.debug_image_pub.publish(debug_msg)

            except CvBridgeError:
                pass

            return False

        # Detection result
        bbox = detection["bbox"]
        center = detection["center"]
        area = detection["area"]

        x, y, w, h = bbox
        pixel_x, pixel_y = center

        rospy.loginfo("Blue object detected:")
        rospy.loginfo(f"  area       = {area:.1f} px")
        rospy.loginfo(f"  bbox       = ({x}, {y}, {w}, {h})")
        rospy.loginfo(f"  center     = ({pixel_x}, {pixel_y})")

        # Depth
        #depth, samples = self.get_robust_depth(depth_image, pixel_x, pixel_y)
        depth = self.get_median_depth(depth_image, pixel_x, pixel_y, radius=12)


        if depth is None:
            rospy.logwarn(f"No valid depth at Duplo center ({pixel_x}, {pixel_y}). Trying again...")
            self.publish_debug_image(image, bbox, center, 0.0, "BLUE DUPLO - WAITING FOR DEPTH", None)

            return False

        rospy.loginfo(f"Median depth: {depth:.3f} m")

        # Pixel -> 3D camera coordinates
        point_3d = self.pixel_to_3d(pixel_x, pixel_y, depth)

        if point_3d is None:
            return False

        camera_x, camera_y, camera_z = point_3d

        rospy.loginfo("3D position in camera frame:")
        rospy.loginfo(f"  x = {camera_x:.3f} m")
        rospy.loginfo(f"  y = {camera_y:.3f} m")
        rospy.loginfo(f"  z = {camera_z:.3f} m")

        # TF to arm base
        transformed = self.transform_to_arm(camera_x, camera_y, camera_z, camera_frame)

        if transformed is None:
            self.publish_debug_image(image, bbox, center, depth, "BLUE DUPLO - TF ERROR", None)

            return False


        rospy.loginfo(f"3D position in {self.target_frame}:")
        rospy.loginfo(f"  x = {transformed.point.x:.3f} m")
        rospy.loginfo(f"  y = {transformed.point.y:.3f} m")
        rospy.loginfo(f"  z = {transformed.point.z:.3f} m")

        # Save target for picking
        self.pick_target = {
            "x": float(transformed.point.x),
            "y": float(transformed.point.y),
            "z": float(transformed.point.z),
            "pixel_x": int(pixel_x),
            "pixel_y": int(pixel_y),
            "depth": float(depth)
        }

        rospy.loginfo("Pick target saved:")
        rospy.loginfo(f"  x = {self.pick_target['x']:.3f} m")
        rospy.loginfo(f"  y = {self.pick_target['y']:.3f} m")
        rospy.loginfo(f"  z = {self.pick_target['z']:.3f} m")

        # Publish debug image
        self.publish_debug_image(image, bbox, center, depth, "BLUE DUPLO", transformed)

        rospy.loginfo("")
        rospy.loginfo("Detection successful.")

        return True

    def move_above_pick_target(self, height=0.5):
        """
        Move the robot end-effector to a position directly above
        the detected Duplo brick.

        The target position is:
            x = detected x
            y = detected y
            z = detected z + height

        The target coordinates are expressed in self.target_frame.
        """

        if self.pick_target is None:
            rospy.logerr("Cannot move above target: pick_target is empty.")
            return False

        x = self.pick_target["x"]
        y = self.pick_target["y"]
        z = self.pick_target["z"]

        target_z = z + height

        rospy.loginfo("========================================")
        rospy.loginfo("       MOVE ABOVE PICK TARGET")
        rospy.loginfo("========================================")

        rospy.loginfo("Detected Duplo position:")
        rospy.loginfo(f"  x = {x:.3f} m")
        rospy.loginfo(f"  y = {y:.3f} m")
        rospy.loginfo(f"  z = {z:.3f} m")

        rospy.loginfo("Approach height:")
        rospy.loginfo(f"  height = {height:.3f} m")

        rospy.loginfo("MoveIt target:")
        rospy.loginfo(f"  x = {x:.3f} m")
        rospy.loginfo(f"  y = {y:.3f} m")
        rospy.loginfo(f"  z = {target_z:.3f} m")

        # Create target pose
        target_pose = Pose()

        target_pose.position.x = x
        target_pose.position.y = y
        target_pose.position.z = target_z

        # 70 deg pointing down
        target_pose.orientation.x = 0.0
        target_pose.orientation.y = 0.573576
        target_pose.orientation.z = 0.0
        target_pose.orientation.w = 0.819152

        rospy.loginfo(
            "Target orientation: x=%.3f y=%.3f z=%.3f w=%.3f",
            target_pose.orientation.x,
            target_pose.orientation.y,
            target_pose.orientation.z,
            target_pose.orientation.w
        )


        rospy.loginfo("MoveIt planning frame: %s", self.move_group.get_planning_frame())
        rospy.loginfo("MoveIt end effector: %s", self.move_group.get_end_effector_link())
        rospy.loginfo("MoveIt pose reference frame: %s", self.move_group.get_pose_reference_frame())
        rospy.loginfo("Current pose:")
        rospy.loginfo("%s", self.move_group.get_current_pose().pose)
        rospy.loginfo("Target pose:")
        rospy.loginfo("%s", target_pose)


        # Send pose to MoveIt
        self.move_group.set_pose_target(target_pose)

        rospy.loginfo("Planning trajectory...")

        plan = self.move_group.plan()

        # MoveIt/ROS versions can return different structures.
        if isinstance(plan, tuple):
            success = plan[0]
            trajectory = plan[1]
        else:
            trajectory = plan
            success = (trajectory is not None and len(trajectory.joint_trajectory.points) > 0)

        if not success:
            rospy.logerr("MoveIt failed to find a plan.")
            self.move_group.clear_pose_targets()
            return False

        rospy.loginfo("MoveIt plan found.")

        # Execute
        rospy.loginfo("Executing trajectory...")

        execution_success = self.move_group.execute(trajectory, wait=True)

        # Always clear target afterwards.
        self.move_group.clear_pose_targets()

        if not execution_success:
            rospy.logerr("MoveIt failed to execute trajectory.")
            return False

        rospy.loginfo("Successfully moved above Duplo.")

        return True

    def pick(self):
        rospy.loginfo("Starting pick sequence.")

        if self.pick_target is None:
            rospy.logerr("Pick target is empty.")
            return False

        x = self.pick_target["x"]
        y = self.pick_target["y"]
        z = self.pick_target["z"]

        rospy.loginfo("Using pick target:")
        rospy.loginfo(f"  x = {x:.3f} m")
        rospy.loginfo(f"  y = {y:.3f} m")
        rospy.loginfo(f"  z = {z:.3f} m")


        # Move 10 cm above the detected Duplo
        success = self.move_above_pick_target(height=0.05)

        if not success:
            rospy.logerr("Failed to move above Duplo.")
            return False

        rospy.loginfo("Arm is now 5 cm above the Duplo.")

        # Actual pick operation will go here
        rospy.loginfo("Pick approach complete.")

        return True

    def place(self):
        rospy.logwarn("--place is not implemented yet.")

        return False


# =====================================================================
# Main
# =====================================================================

def main():

    parser = argparse.ArgumentParser(description="Pick and place system for Leo Rover + PhantomX Pincher + ZED2")

    # Actions
    parser.add_argument("--detect", action="store_true", help="Detect the selected object")
    parser.add_argument("--pick", action="store_true", help="Pick the selected object")
    parser.add_argument("--place", action="store_true", help="Place the selected object")

    # Object types
    parser.add_argument("--blue_duplo", action="store_true", help="Select blue Duplo as target object")

    args = parser.parse_args()

    # Validate action
    actions = [args.detect, args.pick, args.place]

    if sum(actions) != 1:
        parser.error("Choose exactly one action. Currently supported: --detect, --pick or --place")

    # Validate object
    objects = [args.blue_duplo]

    if sum(objects) != 1:
        parser.error("Choose exactly one object type. Currently supported: --blue_duplo")

    # Start ROS node
    robot = PickAndPlace()

    rospy.loginfo("Selected object: blue_duplo")

    # Execute action
    success = False

    action = None
    if args.detect:
        action = "DETECT"
        rospy.loginfo("Starting detection.")

        rate = rospy.Rate(1)
        while not rospy.is_shutdown():
            success = robot.detect()

            if success:
                rospy.loginfo_throttle(2.0, "DETECT: SUCCESS")
                rospy.loginfo(f"Pick target saved: x={robot.pick_target['x']:.3f} y={robot.pick_target['y']:.3f} z={robot.pick_target['z']:.3f}")
            else:
                rospy.logwarn_throttle(2.0, "DETECT: FAILED")
            rate.sleep()
    elif args.pick:
        action = "PICK"
        rospy.loginfo("Starting detection.")

        rate = rospy.Rate(1)
        while not rospy.is_shutdown():
            success = robot.detect()
            if success:
                rospy.loginfo("PICK: Valid detection with depth obtained.")
                break

            rospy.logwarn("PICK: No valid depth yet - trying again in 1 second...")
            rate.sleep()

        success = robot.pick()
    elif args.place:
        action = "PLACE"
        success = robot.place()

    # ------------------------------------------------------------
    # Result
    # ------------------------------------------------------------

    if success:
        rospy.loginfo(f"{action}: SUCCESS")
        return 0

    rospy.logwarn(f"{action}: FAILED")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())

    except rospy.ROSInterruptException:
        pass
