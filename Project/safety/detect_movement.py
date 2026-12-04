#!/usr/bin/env python3

"""
Module containing object detection node software.
"""

import math
import threading

import cv2
import numpy as np
import rospy

from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge


class MovingObjectDetector:
    """
    LiDAR-based moving object detector 

    Publishes:
        /lidar_tracking_image (sensor_msgs/Image)
    """

    def __init__(
        self,
        min_points=3,
        max_jump_speed=3.0,
        jump_margin=0.20,
        max_visual_range=8.0,
        max_tracking_distance=6.0,
    ):
        self.min_points = min_points
        self.min_confirmations = 3
        self.retain_moving_distance = 3.0
        self.max_track_age = 0.7
        self.max_jump_speed = max_jump_speed
        self.jump_margin = jump_margin
        self.filter_alpha = 0.25
        self.max_visual_range = max_visual_range
        self.max_tracking_distance = max_tracking_distance

        self.tracks = []
        self.next_id = 1
        self.previous_time = None
        self.last_scan_walltime = None
        self.latest_scan = None

        self.lock = threading.RLock()
        self.bridge = CvBridge()

        self.image_pub = rospy.Publisher("/lidar_tracking_image", Image, queue_size = 1)
        self.subscriber = rospy.Subscriber("/scan", LaserScan, self.scan_callback, queue_size = 1)

        rospy.loginfo("MovingObjectDetector startet")

    def get_nearest_distance(self):
        """
        Get nearest distance in meters

        -1.0 means non
        """
        with self.lock:
            if self.last_scan_walltime is None:
                return -1.0

            age = rospy.get_time() - self.last_scan_walltime
            if age > self.max_track_age:
                return -1.0

            candidates = [
                t["distance"]
                for t in self.tracks
                if t["moving_latched"]
                and t["hits"] >= self.min_confirmations
                and t["misses"] == 0
                and t["distance"] <= self.retain_moving_distance
            ]

            return min(candidates) if candidates else -1.0

    def _extract_clusters(self, scan):
        cluster_gap = 0.25

        ranges = np.asarray(scan.ranges, dtype=float)

        valid = (np.isfinite(ranges) & (ranges >= max(scan.range_min, 0.05)) & (ranges <= scan.range_max))
        indices = np.flatnonzero(valid)

        if len(indices) == 0:
            return []

        angles = (scan.angle_min + indices * scan.angle_increment)
        distances = ranges[indices]
        points = np.column_stack((distances * np.cos(angles), distances * np.sin(angles)))

        clusters = []
        current = [points[0]]

        for i in range(1, len(points)):
            consecutive = indices[i] == indices[i - 1] + 1

            gap = np.linalg.norm(points[i] - points[i - 1])

            if consecutive and gap <= cluster_gap:
                current.append(points[i])
            else:
                if len(current) >= self.min_points:
                    clusters.append(np.mean(current, axis = 0))
                current = [points[i]]

        if len(current) >= self.min_points:
            clusters.append(np.mean(current, axis=0))

        return clusters

    def _new_track(self, center, now):
        distance = float(np.linalg.norm(center))

        self.tracks.append({
            "id": self.next_id,
            "position": center.copy(),
            "reference_position": center.copy(),
            "velocity": np.zeros(2),
            "distance": distance,
            "time": now,
            "hits": 1,
            "misses": 0,
            "moving_latched": False,
            "movement_candidate_hits": 0,
        })

        self.next_id += 1

    def _update_tracks(self, clusters, now):
        match_distance = 0.65
        movement_confirmations = 2
        min_movement_distance = 0.20
        clusters = [center for center in clusters if np.linalg.norm(center) <= self.max_tracking_distance]

        if self.previous_time is None:
            self.previous_time = now

            for center in clusters:
                self._new_track(center, now)

            return

        if (now - self.previous_time) <= 0.001:
            self.previous_time = now
            return

        self.previous_time = now

        self.tracks = [t for t in self.tracks if now - t["time"] <= self.max_track_age]

        for track in self.tracks:
            track["matched"] = False

        candidates = []

        for ti, track in enumerate(self.tracks):
            dt_track = max(now - track["time"], 0.001)

            for ci, center in enumerate(clusters):
                displacement = np.linalg.norm(center - track["position"])

                if displacement <= min(match_distance, self.max_jump_speed * dt_track + self.jump_margin):
                    candidates.append((displacement, ti, ci))

        candidates.sort(key=lambda item: item[0])

        used_tracks = set()
        used_clusters = set()

        for _, ti, ci in candidates:
            if ti in used_tracks or ci in used_clusters:
                continue

            track = self.tracks[ti]
            center = clusters[ci]

            dt_track = max(now - track["time"], 0.001)
            raw_velocity = (center - track["position"]) / dt_track

            if np.linalg.norm(raw_velocity) > self.max_jump_speed:
                continue

            filtered_position = self.filter_alpha * center + (1.0 - self.filter_alpha) * track["position"]

            track["position"] = filtered_position
            track["velocity"] = 0.6 * track["velocity"] + 0.4 * raw_velocity
            track["distance"] = float(np.linalg.norm(filtered_position))
            track["time"] = now
            track["hits"] += 1
            track["misses"] = 0
            track["matched"] = True

            displacement = np.linalg.norm(track["position"] - track["reference_position"])

            if not track["moving_latched"]:
                if displacement >= min_movement_distance:
                    track["movement_candidate_hits"] += 1
                else:
                    track["movement_candidate_hits"] = 0

                if track["hits"] >= self.min_confirmations and track["movement_candidate_hits"] >= movement_confirmations:
                    track["moving_latched"] = True
                    rospy.loginfo("Objekt ID %d classified as moving (offset %.2f m)", track["id"], displacement)

            used_tracks.add(ti)
            used_clusters.add(ci)

        for ci, center in enumerate(clusters):
            if ci not in used_clusters:
                self._new_track(center, now)

        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks and not track.get("matched", False):
                track["misses"] += 1

            track.pop("matched", None)

        for track in self.tracks:
            track["distance"] = float(np.linalg.norm(track["position"]))

        self.tracks = [track for track in self.tracks if track["distance"] <= self.max_tracking_distance]

    def _make_visualization(self, scan, clusters):
        size = 700
        center_px = size // 2
        scale = (size * 0.44) / self.max_visual_range

        image = np.zeros((size, size, 3), dtype=np.uint8)
        image[:] = (22, 25, 30)

        def pixel(point):
            return int(center_px - point[1] * scale), int(center_px - point[0] * scale)

        for radius in np.arange(1.0, self.max_visual_range + 0.1, 1.0):
            cv2.circle(image, (center_px, center_px), int(radius * scale), (55, 60, 67), 1)

            cv2.putText(
                image,
                f"{radius:.0f}m",
                (center_px + 5, center_px - int(radius * scale) + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (140, 145, 150),
                1,
            )

        cv2.circle(image, (center_px, center_px), 7, (255, 255, 255), -1)
        cv2.putText(image, "ROVER", (center_px + 12, center_px + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Draw all valid points from last Lidar scan.
        ranges = np.asarray(scan.ranges, dtype=float)
        valid_indices = np.flatnonzero(
            np.isfinite(ranges)
            & (ranges >= max(scan.range_min, 0.05))
            & (ranges <= min(scan.range_max, self.max_visual_range))
        )

        for i in valid_indices:
            angle = scan.angle_min + i * scan.angle_increment
            r = ranges[i]
            point = (r * math.cos(angle), r * math.sin(angle))
            p = pixel(point)

            if 0 <= p[0] < size and 0 <= p[1] < size:
                image[p[1], p[0]] = (130, 130, 130)

        # Find closest trace
        eligible = [
            t for t in self.tracks
            if t["moving_latched"]
            and t["hits"] >= self.min_confirmations
            and t["distance"] <= self.retain_moving_distance
        ]

        nearest_id = (min(eligible, key=lambda t: t["distance"])["id"] if eligible else None)

        for track in self.tracks:
            p = pixel(track["position"])
            if not (0 <= p[0] < size and 0 <= p[1] < size):
                continue

            is_moving = track["moving_latched"]
            is_nearest = track["id"] == nearest_id

            if is_nearest:
                color = (0, 0, 255)
            elif is_moving:
                color = (0, 190, 255)
            else:
                color = (100, 220, 100)

            cv2.circle(image, p, 9, color, 2)

            label = f'ID {track["id"]} {track["distance"]:.2f}m'
            if is_nearest:
                label += " NEAREST"
            elif is_moving:
                label += " MOVING"

            cv2.putText(image, label, (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        cv2.putText(image, "Red=nearest | Orange=tracked moving | Green=other", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 230), 1)

        return image

    def scan_callback(self, scan):
        """Called when scan changes"""
        try:
            clusters = self._extract_clusters(scan)

            now = scan.header.stamp.to_sec()
            if now <= 0:
                now = rospy.get_time()

            with self.lock:
                self._update_tracks(clusters, now)
                self.last_scan_walltime = rospy.get_time()
                self.latest_scan = scan

                image = self._make_visualization(scan, clusters)

            msg = self.bridge.cv2_to_imgmsg(image, encoding = "bgr8")
            msg.header = scan.header
            self.image_pub.publish(msg)

        except Exception as exc:
            rospy.logerr_throttle(1.0, "Error in MovingObjectDetector: %s", str(exc))


if __name__ == "__main__":
    rospy.init_node("moving_object_detector")

    detector = MovingObjectDetector()
    rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        DISTANCE = detector.get_nearest_distance()
        if DISTANCE >= 0:
            rospy.loginfo_throttle(1.0, "Nearest moving object: %.2f m", DISTANCE)

        rate.sleep()
