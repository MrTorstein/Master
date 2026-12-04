#!/usr/bin/env python3

"""
Module containing human detector class
"""

import threading
from collections import deque

import rospy
import torch
import cv2
import numpy as np

from ultralytics import YOLO
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String, Bool
from cv_bridge import CvBridge


class HumanDetector:
    """
    Class used to run a safety human detector node using YOLO to recognice humans
    """

    def __init__(self):

        rospy.init_node("human_detector")

        self.image_topic = rospy.get_param("~image_topic", "/zed2/zed_node/rgb/image_rect_color")
        self.debug_topic = rospy.get_param("~debug_topic", "/debug/human_detection_image")
        self.model_path = rospy.get_param("~model", "/home/leo/ros_ws/src/safety/models/yolov8n.pt")
        self.confidence = rospy.get_param("~confidence", 0.45)
        self.image_size = rospy.get_param("~image_size", 640)
        self.device = rospy.get_param("~device", 0)
        
        self.enable_topic = rospy.get_param("~enable_topic", "/safety/human_detection_enabled")
        self.detection_enabled = True

        self.fx = rospy.get_param("~fx", 262.1864)
        self.fy = rospy.get_param("~fy", 262.1864)
        self.cx = rospy.get_param("~cx", 309.9846)
        self.cy = rospy.get_param("~cy", 174.8895)
        self.camera_height = rospy.get_param("~camera_height", 0.23)
        self.camera_pitch_deg = rospy.get_param("~camera_pitch_deg", 0.0)
        self.camera_pitch = np.radians(self.camera_pitch_deg)

        # Distance estimation
        self.assumed_person_height = rospy.get_param("~assumed_person_height", 1.70)
        self.min_distance = rospy.get_param("~min_distance", 0.20)
        self.max_distance = rospy.get_param("~max_distance", 10.0)
        self.distance_margin = rospy.get_param("~distance_margin", 0.15)
        self.filter_window = rospy.get_param("~filter_window", 5)
        self.distance_history = deque(maxlen = self.filter_window)

        # ROS communication

        self.bridge = CvBridge()

        self.debug_pub = rospy.Publisher(self.debug_topic, Image, queue_size = 1)
        self.distance_pub = rospy.Publisher("/human_detection/nearest_distance", Float32, queue_size = 1)
        self.raw_distance_pub = rospy.Publisher("/debug/human_detection/nearest_distance_raw", Float32, queue_size = 1)
        self.method_pub = rospy.Publisher("/debug/human_detection/distance_method", String, queue_size = 1)
        self.detected_pub = rospy.Publisher("/human_detection/person_detected", Bool, queue_size = 1)

        # Load YOLO
        if self.device == 0 and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        rospy.loginfo("Loading YOLO model...")
        self.model = YOLO(self.model_path)
        rospy.loginfo("YOLO loaded. CUDA available: %s", torch.cuda.is_available())

        dummy_image = np.zeros((self.image_size, self.image_size, 3), dtype = np.uint8)
        self.model.predict(source = dummy_image, imgsz = self.image_size, device = self.device, verbose = False)

        rospy.loginfo("YOLO warm-up completed.")

        # Image handling
        self.lock = threading.Lock()
        self.latest_image = None

        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.image_callback, queue_size = 1, buff_size = 2**24)

        # Enable subscriber
        self.enable_sub = rospy.Subscriber(self.enable_topic, Bool, self.enable_callback, queue_size = 1)
        rospy.loginfo("Human detection enable topic: %s", self.enable_topic)
        rospy.loginfo("Human detection enabled by default: True")

        # Inference thread
        self.worker = threading.Thread(target = self.inference_loop, daemon = True)
        self.worker.start()

        rospy.loginfo("Human detector running.")
        rospy.loginfo("Image topic: %s", self.image_topic)
        rospy.loginfo("Debug topic: %s", self.debug_topic)

        rospy.loginfo("Camera height: %.2f m", self.camera_height)

    def enable_callback(self, msg):
        """Enable / Disable callback"""
        enabled = bool(msg.data)

        with self.lock:
            if enabled == self.detection_enabled:
                return

            self.detection_enabled = enabled
            self.latest_image = None
            self.distance_history.clear()

        if enabled:
            rospy.loginfo("Human detection enabled")
        else:
            rospy.logwarn("Human detection disabled")

    def image_callback(self, msg):
        """Image callback"""
        with self.lock:
            if not self.detection_enabled:
                return

            self.latest_image = msg

    def estimate_distance_from_feet(self, foot_y):
        """Estimate distance from bottom of detection box, aka foot position"""
        pixel_offset = foot_y - self.cy

        if pixel_offset <= 1.0:
            return None

        ray_angle = np.arctan2(pixel_offset, self.fy)
        ground_angle = ray_angle + self.camera_pitch
        if ground_angle <= 0.001:
            return None

        distance = self.camera_height / np.tan(ground_angle)

        if not np.isfinite(distance):
            return None

        if not self.min_distance <= distance <= self.max_distance:
            return None

        return float(distance)

    # BACKUP: distance from size
    def estimate_distance_from_size(self, box_height):
        """Estimate distance from size of detection box"""
        if box_height <= 1:
            return None

        distance = self.fy * self.assumed_person_height / box_height

        if not np.isfinite(distance):
            return None

        if not self.min_distance <= distance <= self.max_distance:
            return None

        return float(distance)

    def filter_distance(self, distance):
        """Filter distance"""
        self.distance_history.append(distance)
        median_distance = float(np.median(list(self.distance_history)))
        return min(distance, median_distance)

    def publish_distance(self, distance, method):
        """Publish valid distance"""
        filtered_distance = self.filter_distance(distance)
        safe_distance = max(0.0, filtered_distance - self.distance_margin)
        self.raw_distance_pub.publish(Float32(distance))
        self.distance_pub.publish(Float32(safe_distance))
        self.method_pub.publish(String(method))
        self.detected_pub.publish(Bool(True))

        return safe_distance

    # No valid distance
    def publish_invalid_distance(self):
        """Publish invalid distance of person when no valid is found"""
        self.distance_history.clear()

        self.raw_distance_pub.publish(Float32(-1.0))
        self.distance_pub.publish(Float32(-1.0))
        self.method_pub.publish(String("INVALID"))
        self.detected_pub.publish(Bool(True))

    # No person detected
    def publish_no_detection(self):
        """Publish distance when no human is found""" 
        self.distance_history.clear()

        self.raw_distance_pub.publish(Float32(self.max_distance))
        self.distance_pub.publish(Float32(self.max_distance))
        self.method_pub.publish(String("none"))
        self.detected_pub.publish(Bool(False))

    # Main inference loop
    def inference_loop(self):
        """Main inference loop"""
        while not rospy.is_shutdown():
            with self.lock:
                msg = self.latest_image
                self.latest_image = None
                if not self.detection_enabled:
                    msg = None

            if msg is None:
                rospy.sleep(0.01)
                continue
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding = "bgr8")

                results = self.model.predict(
                    source = frame,
                    imgsz = self.image_size,
                    conf = self.confidence,
                    classes = [0],
                    device = self.device,
                    verbose = False
                )

                debug_image = frame.copy()

                detections = []

                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])

                    distance = self.estimate_distance_from_feet(y2)

                    method = "FOOT"

                    if distance is None:
                        distance = self.estimate_distance_from_size(y2 - y1)
                        method = "SIZE"
                    if distance is not None:
                        detections.append({"box": (x1, y1, x2, y2), "distance": distance, "method": method, "confidence": confidence})
                    else:
                        detections.append({"box": (x1, y1, x2, y2), "distance": None, "method": "INVALID", "confidence": confidence})

                valid_detections = [d for d in detections if d["distance"] is not None]
                invalid_detections = [d for d in detections if d["distance"] is None]

                nearest = None
                safe_distance = None

                if invalid_detections:
                    nearest = invalid_detections[0]
                    self.publish_invalid_distance()
                elif valid_detections:
                    nearest = min(valid_detections, key = lambda d: d["distance"])
                    safe_distance = self.publish_distance(nearest["distance"], nearest["method"])
                else:
                    self.publish_no_detection()

                for detection in detections:
                    x1, y1, x2, y2 = detection["box"]

                    distance = detection["distance"]
                    method = detection["method"]

                    if method == "INVALID":
                        color = (0, 0, 255)
                    elif detection is nearest:
                        color = (0, 165, 255)
                    else:
                        color = (0, 255, 0)

                    cv2.rectangle(debug_image, (x1, y1), (x2, y2), color, 2)

                    if distance is None:
                        label = "Person - INVALID"
                    else:
                        label = f"{distance:.2f}m ({method})"
                    cv2.putText(debug_image, label, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if invalid_detections:
                    status = "PERSON DETECTED - STOP"
                    cv2.putText(debug_image, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                elif nearest is not None:
                    status = f"Nearest: {safe_distance:.2f}m"
                    cv2.putText(debug_image, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
                    cv2.putText(debug_image, f"Method: {nearest['method']}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                else:
                    cv2.putText(debug_image, "No person detected", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding = "bgr8")
                debug_msg.header = msg.header
                self.debug_pub.publish(debug_msg)
            except Exception as e:
                rospy.logerr_throttle(5.0, "Human detection error: %s", str(e))


if __name__ == "__main__":
    try:
        HumanDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
