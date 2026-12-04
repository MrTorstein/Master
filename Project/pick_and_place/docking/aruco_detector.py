#!/usr/bin/env python3

"""
Module containing classes used to detect an aruco tag for docking
"""

import math

import cv2
import numpy as np
import rospy
import tf

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, CameraInfo

class ArucoPoseResult:
    """
    Result from ArUco pose estimation.

    All position/orientation values are expressed in target_frame.

    Expected target_frame convention:

        +X = forward
        +Y = left
        +Z = up

    bearing:

        atan2(y, x)

        positive = marker is LEFT
        negative = marker is RIGHT

    normal_yaw:

        yaw of marker Z-axis expressed in target_frame.
    """

    def __init__(self, pose, aruco_pars, distance, normal_yaw = None, stamp = None):
        self.pose = (float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3]))
        self.aruco_pars = (aruco_pars[0], int(aruco_pars[1]))
        self.distance = float(distance)
        self.normal_yaw = None if normal_yaw is None else float(normal_yaw)
        self.stamp = stamp

    def as_dict(self):
        """Return dict"""

        return {
            "x": self.pose[0],
            "y": self.pose[1],
            "z": self.pose[2],
            "yaw": self.pose[3],
            "normal_yaw": self.normal_yaw,
            "distance": self.distance
        }

    def __repr__(self):

        normal = "None" if self.normal_yaw is None else f"{self.normal_yaw:.2f}"

        return (
            "ArucoPoseResult("
            f"x={self.pose[0]:.3f}, "
            f"y={self.pose[1]:.3f}, "
            f"z={self.pose[2]:.3f}, "
            f"yaw={self.pose[3]:.2f}, "
            f"normal_yaw={normal}, "
            f"distance={self.distance:.3f})"
        )

class _ArucoDetectorBase:

    def __init__(
        self,
        dictionary,
        marker_id,
        marker_size,
        param_prefix,
        default_image_topic,
        default_camera_info_topic,
        default_camera_frame,
        default_debug_topic,
        detector_name
    ):

        prefix = "~" + param_prefix + "/"

        self.dictionary_name = rospy.get_param(prefix + "dictionary", dictionary)
        self.marker_id = rospy.get_param(prefix + "marker_id", marker_id)
        self.marker_size = rospy.get_param(prefix + "marker_size", marker_size)
        self.image_topic = rospy.get_param(prefix + "image_topic", default_image_topic)
        self.camera_info_topic = rospy.get_param(prefix + "camera_info_topic", default_camera_info_topic)
        self.debug_topic = rospy.get_param(prefix + "debug_topic", default_debug_topic)
        self.target_frame = rospy.get_param(prefix + "target_frame", "base_link")
        self.camera_frame = rospy.get_param(prefix + "camera_frame", default_camera_frame)

        if self.marker_size <= 0.0:
            raise ValueError("marker_size must be greater than zero")

        self.dictionary = self._create_dictionary(self.dictionary_name)
        self.parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)

        self.bridge = CvBridge()

        self.tf_listener = tf.TransformListener()

        self.latest_image = None
        self.latest_image_stamp = None
        self.latest_camera_info = None

        rospy.Subscriber(self.image_topic, Image, self._image_callback, queue_size = 1, buff_size = 2 ** 24)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self._camera_info_callback, queue_size = 1)

        self.debug_pub = rospy.Publisher(self.debug_topic, Image, queue_size = 1)

        rospy.loginfo("       ARUCO DETECTOR: %s", detector_name)
        rospy.loginfo("Dictionary:        %s", self.dictionary_name)
        rospy.loginfo("Marker ID:         %d", self.marker_id)
        rospy.loginfo("Marker size:       %.3f m", self.marker_size)
        rospy.loginfo("Image topic:       %s", self.image_topic)
        rospy.loginfo("Camera info:       %s", self.camera_info_topic)
        rospy.loginfo("Camera frame:      %s", self.camera_frame)
        rospy.loginfo("Target frame:      %s", self.target_frame)
        rospy.loginfo("Debug topic:       %s", self.debug_topic)

    @staticmethod
    def _create_dictionary(name):

        dictionaries = {
            "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
            "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
            "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
            "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
        }

        if name not in dictionaries:
            raise ValueError(f"Unknown ArUco dictionary '{name}'. Available dictionaries: {', '.join(sorted(dictionaries.keys()))}")

        return cv2.aruco.getPredefinedDictionary(dictionaries[name])

    def _image_callback(self, msg):

        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding = "bgr8")
            self.latest_image_stamp = msg.header.stamp
            if msg.header.frame_id:
                self.camera_frame = msg.header.frame_id
        except CvBridgeError as e:
            rospy.logerr_throttle(2.0, "Could not convert camera image: %s", str(e))

    def _camera_info_callback(self, msg):
        self.latest_camera_info = msg
        if msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

    def _get_camera_matrix(self):
        if self.latest_camera_info is None:
            return None

        k = self.latest_camera_info.K
        if len(k) != 9:
            return None

        return np.array(k, dtype = np.float64).reshape((3, 3))

    def _get_distortion_coefficients(self):
        if self.latest_camera_info is None:
            return None

        d = self.latest_camera_info.D

        if d is None:
            return None

        return np.array(d, dtype = np.float64)

    def _estimate_marker_pose(self, corners, camera_matrix, distortion_coefficients):

        half_size = self.marker_size / 2.0

        object_points = np.array([
                [-half_size,  half_size, 0.0],
                [ half_size,  half_size, 0.0],
                [ half_size, -half_size, 0.0],
                [-half_size, -half_size, 0.0],
            ], dtype = np.float64)

        image_points = np.asarray(corners, dtype = np.float64).reshape((4, 2))

        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not success:
            return None, None

        return rvec, tvec

    def _transform_pose_to_target(self, rvec, tvec, source_frame):
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        transform_matrix = np.eye(4, dtype = np.float64)
        transform_matrix[:3, :3] = rotation_matrix

        quaternion = tf.transformations.quaternion_from_matrix(transform_matrix)

        pose = PoseStamped()

        pose.header.stamp = rospy.Time(0)
        pose.header.frame_id = source_frame

        pose.pose.position.x = float(tvec[0][0])
        pose.pose.position.y = float(tvec[1][0])
        pose.pose.position.z = float(tvec[2][0])
        pose.pose.orientation.x = float(quaternion[0])
        pose.pose.orientation.y = float(quaternion[1])
        pose.pose.orientation.z = float(quaternion[2])
        pose.pose.orientation.w = float(quaternion[3])

        try:
            self.tf_listener.waitForTransform(self.target_frame, source_frame, rospy.Time(0), rospy.Duration(1.0))
            return self.tf_listener.transformPose(self.target_frame, pose)
        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
            rospy.logwarn_throttle(2.0, "Could not transform ArUco pose %s -> %s: %s", source_frame, self.target_frame, str(e))
            return None

    def detect(self):
        """Run detection"""
        if self.latest_image is None:
            rospy.logwarn_throttle(2.0, "Waiting for camera image...")
            return None
        if self.latest_camera_info is None:
            rospy.logwarn_throttle(2.0, "Waiting for camera info...")
            return None

        image = self.latest_image.copy()
        stamp = self.latest_image_stamp

        if stamp is None:
            stamp = rospy.Time.now()

        camera_matrix = self._get_camera_matrix()

        if camera_matrix is None:
            rospy.logwarn_throttle(2.0, "Invalid camera matrix.")
            return None

        distortion_coefficients = self._get_distortion_coefficients()
        if distortion_coefficients is None:
            distortion_coefficients = np.zeros((5, 1), dtype = np.float64)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        debug = image.copy()

        if ids is None:
            cv2.putText(debug, "No ArUco marker", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            self._publish_debug(debug, stamp)
            return None

        cv2.aruco.drawDetectedMarkers(debug, corners, ids)

        marker_index = None

        for i, detected_id in enumerate(ids.flatten()):
            if int(detected_id) == self.marker_id:
                marker_index = i
                break

        if marker_index is None:
            detected_ids = [int(value) for value in ids.flatten()]

            cv2.putText(
                debug,
                f"Target ID {self.marker_id} not found",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2,
                cv2.LINE_AA
            )

            rospy.loginfo_throttle(2.0, "Detected ArUco IDs: %s. Looking for ID %d.", detected_ids, self.marker_id)
            self._publish_debug(debug, stamp)

            return None

        rvec, tvec = self._estimate_marker_pose(corners[marker_index], camera_matrix, distortion_coefficients)

        if rvec is None or tvec is None:
            cv2.putText(debug, "Pose estimation failed", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            self._publish_debug(debug, stamp)

            return None

        try:
            cv2.drawFrameAxes(debug, camera_matrix, distortion_coefficients, rvec, tvec, self.marker_size * 0.5)
        except Exception as e:
            rospy.logwarn_throttle(5.0, "Could not draw pose axes: %s", str(e))

        transformed_pose = self._transform_pose_to_target(rvec, tvec, self.camera_frame)
        if transformed_pose is None:
            cv2.putText(debug, "TF transform failed", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            self._publish_debug(debug, stamp)

            return None

        position_x = transformed_pose.pose.position.x
        position_y = transformed_pose.pose.position.y
        position_z = transformed_pose.pose.position.z

        qx = transformed_pose.pose.orientation.x
        qy = transformed_pose.pose.orientation.y
        qz = transformed_pose.pose.orientation.z
        qw = transformed_pose.pose.orientation.w

        rotation = tf.transformations.quaternion_matrix([qx, qy, qz, qw])

        _, _, marker_yaw = tf.transformations.euler_from_quaternion([qx, qy, qz, qw])

        normal_x = rotation[0, 2]
        normal_y = rotation[1, 2]
        normal_yaw = math.atan2(normal_y, normal_x)
        distance = math.sqrt(position_x ** 2 + position_y ** 2 + position_z ** 2)
        bearing = math.atan2(position_y, position_x)

        debug_lines = [
            f"ARUCO ID: {self.marker_id}",
            f"x={position_x:.3f} m",
            f"y={position_y:.3f} m",
            f"z={position_z:.3f} m",
            f"distance={distance:.3f} m",
            f"bearing={math.degrees(bearing):+.1f} deg",
            f"yaw={math.degrees(marker_yaw):+.1f} deg",
            f"normal={math.degrees(normal_yaw):+.1f} deg",
        ]

        for i, text in enumerate(debug_lines):
            cv2.putText(debug, text, (20, 35 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        self._publish_debug(debug, stamp)

        return ArucoPoseResult(
            pose = [position_x, position_y, position_z, marker_yaw],
            aruco_pars = (self.dictionary_name, self.marker_id),
            distance = distance,
            normal_yaw = normal_yaw,
            stamp = stamp
        )

    def _publish_debug(self, image, stamp):
        try:
            msg = self.bridge.cv2_to_imgmsg(image, encoding = "bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = self.camera_frame

            self.debug_pub.publish(msg)
        except CvBridgeError as e:
            rospy.logerr_throttle(2.0, "Could not publish debug image: %s", str(e))



class ArucoDetectorZed(_ArucoDetectorBase):
    """
    Aruco detector for docking using zed camera
    """
    def __init__(self, dictionary = "DICT_4X4_50", marker_id = 0, marker_size = 0.10, param_prefix = "zed"):
        super().__init__(
            dictionary = dictionary,
            marker_id = marker_id,
            marker_size = marker_size,
            param_prefix = param_prefix,
            default_image_topic = "/zed2/zed_node/rgb/image_rect_color",
            default_camera_info_topic = "/zed2/zed_node/rgb/camera_info",
            default_camera_frame = "zed2_left_camera_optical_frame",
            default_debug_topic = "/aruco_detector/zed_debug",
            detector_name = "ZED"
        )



class ArucoDetectorPi(_ArucoDetectorBase):
    """
    Aruco detector for docking using pi camera
    """
    def __init__(self, dictionary = "DICT_4X4_50", marker_id = 0, marker_size = 0.10, param_prefix = "pi"):
        super().__init__(
            dictionary = dictionary,
            marker_id = marker_id,
            marker_size = marker_size,
            param_prefix = param_prefix,
            default_image_topic = "/camera/image_raw",
            default_camera_info_topic = "/camera/camera_info",
            default_camera_frame = "camera_optical_frame",
            default_debug_topic = "/aruco_detector/pi_debug",
            detector_name = "PI"
        )

if __name__ == "__main__":
    rospy.init_node("aruco_detector_test")

    zed = ArucoDetectorZed()
    pi = ArucoDetectorPi()
    rate = rospy.Rate(10)

    try:
        while not rospy.is_shutdown():
            zed_result = zed.detect()
            pi_result = pi.detect()

            if zed_result is not None:
                rospy.loginfo_throttle(1.0, "ZED: %s", zed_result)
            else:
                rospy.loginfo_throttle(1.0, "ZED: no marker")

            if pi_result is not None:
                rospy.loginfo_throttle(1.0, "PI:  %s", pi_result)
            else:
                rospy.loginfo_throttle(1.0, "PI:  no marker")

            rate.sleep()
    except rospy.ROSInterruptException:
        pass
