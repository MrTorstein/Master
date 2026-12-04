#!/usr/bin/env python3
"""
Module for detecting a blue duplo brick
"""

import math

import cv2
import numpy as np
import rospy

from .base import ObjectDetector


class BlueDuploDetector(ObjectDetector):
    """
    Detector for a blue Duplo based on HSV-segmentation and contours.
    """

    def __init__(self):
        # HSV-range for blue
        self.blue_range = (np.array([95, 90, 35], dtype=np.uint8), np.array([130, 255, 255], dtype=np.uint8))

        # Workspace ROI
        self.roi = {
            "x1": rospy.get_param("~blue_roi_x1", 300),
            "y1": rospy.get_param("~blue_roi_y1", 140),
            "x2": rospy.get_param("~blue_roi_x2", 600),
            "y2": rospy.get_param("~blue_roi_y2", 350),
        }

        # Filtering
        self.filter = {
            "min_area": rospy.get_param("~blue_min_area", 800.0),
            "max_area": rospy.get_param("~blue_max_area", 15000.0),
            "min_width": rospy.get_param("~blue_min_width", 30),
            "max_width": rospy.get_param("~blue_max_width", 130),
            "min_height": rospy.get_param("~blue_min_height", 30),
            "max_height": rospy.get_param("~blue_max_height", 110),
            "min_aspect_ratio": rospy.get_param("~blue_min_aspect_ratio", 0.55),
            "max_aspect_ratio": rospy.get_param("~blue_max_aspect_ratio", 2.0),
            "min_solidity": rospy.get_param("~blue_min_solidity", 0.55),
            "min_extent": rospy.get_param("~blue_min_extent", 0.35)
        }

        # Ideal object dimentions
        self.scoring = {"ideal_area": 4500.0, "ideal_width": 85.0, "ideal_height": 75.0, "expected_cx": 455.0, "expected_cy": 215.0}

    def define_roi(self, image):
        """Define a region to start looking for objects"""
        image_height, image_width = image.shape[:2]
        self.roi["x2"] = min(self.roi["x2"], image_width)
        self.roi["y2"] = min(self.roi["y2"], image_height)

        if self.roi["x1"] >= self.roi["x2"] or self.roi["y1"] >= self.roi["y2"]:
            rospy.logerr("Invalid blue Duplo detection ROI.")

    def detect(self, image):
        """
        Find best blue duplo candidate in image

        Returns:
            dict or None
        """
        self.define_roi(image)

        # Contours
        contours, _ = cv2.findContours(
            cv2.morphologyEx(
                cv2.morphologyEx(
                    cv2.inRange(
                        cv2.cvtColor(image[self.roi["y1"]:self.roi["y2"], self.roi["x1"]:self.roi["x2"]], cv2.COLOR_BGR2HSV),
                        self.blue_range[0],
                        self.blue_range[1]
                    ),
                    cv2.MORPH_OPEN,
                    np.ones((3, 3), np.uint8)
                ),
                cv2.MORPH_CLOSE,
                np.ones((3, 3), np.uint8)
            ),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            rospy.logwarn_throttle(2.0, "No blue contours found inside workspace ROI.")
            return None

        candidates = []
        for contour in contours:
            # Areal
            area = cv2.contourArea(contour)
            if area < self.filter["min_area"] or area > self.filter["max_area"]:
                continue

            # Bounding box
            xywh = cv2.boundingRect(contour)
            w = xywh[2]
            h = xywh[3]
            if w <= 0 or h <= 0:
                continue
            full_xy = (xywh[0] + self.roi["x1"], xywh[1] + self.roi["y1"])

            # Size
            if w < self.filter["min_width"] or w > self.filter["max_width"]:
                continue
            if h < self.filter["min_height"] or h > self.filter["max_height"]:
                continue

            # Aspect ratio
            aspect_ratio = float(w) / float(h)
            if (aspect_ratio < self.filter["min_aspect_ratio"] or aspect_ratio > self.filter["max_aspect_ratio"]):
                continue

            # Solidity
            if cv2.contourArea(cv2.convexHull(contour)) <= 0:
                continue
            solidity = float(area) / cv2.contourArea(cv2.convexHull(contour))
            if solidity < self.filter["min_solidity"]:
                continue

            # Extent
            if float(w * h) <= 0:
                continue
            extent = float(area) / float(w * h)
            if extent < self.filter["min_extent"]:
                continue

            # Center
            center = (int(full_xy[0] + w / 2), int(full_xy[1] + h / 2))

            # Scoring
            score = (
                0.25 * max(0.0, 1.0 - abs(area - self.scoring["ideal_area"]) / self.scoring["ideal_area"])
                + 0.20 * (
                    max(0.0, 1.0 - abs(float(w) - self.scoring["ideal_width"]) / self.scoring["ideal_width"])
                    + max(0.0, 1.0 - abs(float(h) - self.scoring["ideal_height"]) / self.scoring["ideal_height"])
                ) / 2.0
                + 0.15 * max(0.0, 1.0 - abs(
                    aspect_ratio - (self.scoring["ideal_width"] / self.scoring["ideal_height"])
                ) / (self.scoring["ideal_width"] / self.scoring["ideal_height"]))
                + 0.15 * min(1.0, max(0.0, solidity))
                + 0.10 * min(1.0, max(0.0, extent))
                + 0.15 * max(0.0, 1.0 - math.sqrt((
                    float(center[0])
                    - self.scoring["expected_cx"]) ** 2
                    + (float(center[1]) - self.scoring["expected_cy"]
                ) ** 2) / 180.0)
            )

            candidates.append({
                "label": "blue_duplo",
                "bbox": (full_xy[0], full_xy[1], w, h),
                "center": center,
                "area": float(area),
                "aspect_ratio": aspect_ratio,
                "solidity": solidity,
                "extent": extent,
                "score": score,
                "contour": contour,
            })

            rospy.loginfo(
                "Blue candidate: bbox=(%d,%d,%d,%d), "
                "area=%.1f, aspect=%.2f, solidity=%.2f, "
                "extent=%.2f, score=%.3f",
                full_xy[0],
                full_xy[1],
                w,
                h,
                area,
                aspect_ratio,
                solidity,
                extent,
                score
            )

        if not candidates:
            rospy.logwarn("Blue pixels found, but no candidate passed the Duplo shape/size filters.")
            return None

        candidates.sort(key = lambda candidate: candidate["score"], reverse = True)

        rospy.loginfo("Selected blue Duplo: bbox=%s, center=%s, score=%.3f", candidates[0]["bbox"], candidates[0]["center"], candidates[0]["score"])
        return candidates[0]
