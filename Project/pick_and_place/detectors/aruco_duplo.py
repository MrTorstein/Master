#!/usr/bin/env python3
"""
ArUco detector for a Duplo brick.

Uses:
- OpenCV ArUco for marker detection.
- cv2.solvePnP() for 3D pose estimation.

Compatible with OpenCV 4.9.0 where
estimatePoseSingleMarkers() may be unavailable.

Does NOT require ZED depth data.
"""

import cv2
import numpy as np
import rospy

from .base import ObjectDetector


class ArucoDuploDetector(ObjectDetector):
    """Detect an ArUco marker and estimate its 3D position."""

    DICTIONARIES = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
        "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
    }

    def __init__(self):

        # Parameters
        self.marker_data = {"id":rospy.get_param("~aruco_marker_id", 0), "size": rospy.get_param("~aruco_marker_size", 0.030)}
        dictionary_name = rospy.get_param("~aruco_dictionary", "DICT_4X4_50")

        if self.marker_data["size"] <= 0:
            raise ValueError("ArUco marker size must be positive.")

        if dictionary_name not in self.DICTIONARIES:
            raise ValueError(f"Unsupported ArUco dictionary: {dictionary_name}")

        # Aruco initialization
        self.dictionary = cv2.aruco.getPredefinedDictionary(self.DICTIONARIES[dictionary_name])

        if hasattr(cv2.aruco, "DetectorParameters"):
            self.parameters = cv2.aruco.DetectorParameters()
        else:
            self.parameters = cv2.aruco.DetectorParameters_create()

        if hasattr(cv2.aruco, "ArucoDetector"):
            self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
            self.use_new_api = True
        else:
            self.detector = None
            self.use_new_api = False

        # Camera calibration params
        self.calibration_params = (None, None)
        self.requires_depth = False

        rospy.loginfo("       Aruco Duplo detector")
        rospy.loginfo("Marker ID: %d", self.marker_data["id"])
        rospy.loginfo("Marker size: %.4f m", self.marker_data["size"])
        rospy.loginfo("Dictionary: %s", dictionary_name)

    # Camera calibration
    def set_camera_info(self, camera_info):
        """Receive camera calibration from ZED camera."""

        self.calibration_params = (np.array(camera_info.K, dtype = np.float64).reshape(3, 3), np.array(camera_info.D, dtype = np.float64))

        rospy.loginfo("Camera calibration: fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
            self.calibration_params[0][0, 0],
            self.calibration_params[0][1, 1],
            self.calibration_params[0][0, 2],
            self.calibration_params[0][1, 2]
        )

    def define_roi(self, image):
        """Unnecessary function, this detector uses the full image."""

    def detect_markers(self, gray):
        """Detect markers using the available OpenCV API."""

        if self.use_new_api:
            return self.detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.dictionary, parameters = self.parameters)

    def get_marker_object_points(self):
        """
        Define the four marker corners in marker coordinates.

        Marker coordinate system:
            X: horizontal
            Y: vertical
            Z: perpendicular to marker

        Marker lies in the XY plane.
        """

        half_size = self.marker_data["size"] / 2.0

        return np.array([
                [-half_size, half_size, 0.0],
                [half_size, half_size, 0.0],
                [half_size, -half_size, 0.0],
                [-half_size, -half_size, 0.0],
        ], dtype=np.float64)

    def estimate_marker_pose(self, corners):
        """
        Estimate marker pose in the camera optical frame.

        Returns:
            camera_position, rvec, tvec
        """

        object_points = self.get_marker_object_points()
        image_points = np.asarray(corners, dtype = np.float64).reshape(4, 2)

        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            self.calibration_params[0],
            self.calibration_params[1],
            flags = cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not success:
            rospy.logwarn("Could not estimate marker pose.")
            return None

        camera_position = tvec.reshape(3)

        if not np.all(np.isfinite(camera_position)) or camera_position[2] <= 0:
            rospy.logwarn("Invalid pose estimation.")
            return None

        return camera_position, rvec, tvec

    def detect(self, image):
        """
        Detect the selected ArUco marker.

        Returns:
            Dictionary compatible with ZedDetector.
        """

        # Check calibration
        if self.calibration_params[0] is None:
            rospy.logwarn_throttle(2.0, "Waiting for camera calibration.")
            return None

        # Detect markers
        corners, ids, _ = self.detect_markers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            rospy.logwarn_throttle(2.0, "No markers detected.")
            return None

        ids = ids.flatten()
        matching_indices = np.where(ids == self.marker_data["id"])[0]
        if len(matching_indices) == 0:
            rospy.logwarn_throttle(2.0, "Marker ID %d not found.", self.marker_data["id"])
            return None

        # Select marker
        index = matching_indices[0]
        marker_corners = corners[index][0]

        # Estimate pos
        pose = self.estimate_marker_pose(marker_corners)
        if pose is None:
            return None
        cam_pos, rvec, tvec = pose
        cam_pos = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

        # Points
        points = marker_corners.astype(np.int32)

        rospy.loginfo("Aruco marker detected")
        rospy.loginfo("ID: %d", self.marker_data["id"])
        rospy.loginfo("Camera position: x=%.4f y=%.4f z=%.4f m", cam_pos[0], cam_pos[1], cam_pos[2])
        rospy.loginfo("Distance: %.4f m", np.linalg.norm(cam_pos))
        rospy.loginfo("Pixel center: %s", str((int(np.mean(points[:, 0])), int(np.mean(points[:, 1])))))

        return {
            "label": "aruco_duplo",
            "bbox": cv2.boundingRect(points),
            "center": (int(np.mean(points[:, 0])), int(np.mean(points[:, 1]))),
            "score": None,
            "camera_position": np.array([cam_pos[0], cam_pos[1], cam_pos[2]], dtype = np.float64),
            "rvec": rvec.reshape(3),
            "tvec": tvec.reshape(3)
        }
