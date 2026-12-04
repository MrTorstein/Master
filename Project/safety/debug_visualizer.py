#!/usr/bin/env python3

"""
Module containing class used to publish an object detection debug image
"""

import math

import cv2
import numpy as np
import rospy


class LidarDebugVisualizer:
    """
    Create a debug image with LiDAR-points and object clusters.
    """

    def __init__(self, size = 700, max_visual_range = 8.0, min_confirmations = 3, retain_moving_distance = 3.0):
        self.size = int(size)
        self.center = self.size // 2
        self.max_visual_range = float(max_visual_range)
        self.min_confirmations = int(min_confirmations)
        self.scale = self.center / self.max_visual_range
        self.retain_moving_distance = float(retain_moving_distance)

        self.colors = {
            "background": (22, 25, 30),
            "grid": (60, 65, 73),
            "text": (215, 215, 215),
            "lidar": (135, 135, 135),
            "rover": (255, 255, 255),
            "track": (100, 220, 100),
            "moving": (0, 190, 255),
            "nearest": (0, 0, 255)
        }

    def _to_pixel(self, x, y):
        return int(self.center - y * self.scale), int(self.center - x * self.scale)

    def _inside_image(self, point, margin=0):
        x, y = point
        return margin <= x < self.size - margin and margin <= y < self.size - margin

    def _draw_grid(self, image):
        for distance in np.arange(1.0, self.max_visual_range + 0.01, 1.0):
            radius = int(distance * self.scale)
            cv2.circle(image, (self.center, self.center), radius, self.colors["grid"], 1)
            cv2.putText(
                image,
                f"{distance:.0f} m",
                (self.center + 5, self.center - radius + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                self.colors["text"],
                1,
                cv2.LINE_AA,
            )

        cv2.line(image, (self.center, 0), (self.center, self.size), self.colors["grid"], 1)
        cv2.line(image, (0, self.center), (self.size, self.center), self.colors["grid"], 1)

    @staticmethod
    def _transform_scan_point(x, y, transform):
        """Transform a 2D-point from scan to robot frame."""
        t = transform.transform.translation
        q = transform.transform.rotation

        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c = math.cos(yaw)
        s = math.sin(yaw)

        return c * x - s * y + t.x, s * x + c * y + t.y

    def _draw_lidar_points(self, image, scan, tf_buffer, robot_frame):
        scan_to_robot = None

        if tf_buffer is not None and scan.header.frame_id != robot_frame:
            scan_to_robot = tf_buffer.lookup_transform(robot_frame, scan.header.frame_id, scan.header.stamp, rospy.Duration(0.05))

        angle = scan.angle_min
        for distance in scan.ranges:
            if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max and distance <= self.max_visual_range:
                x = distance * math.cos(angle)
                y = distance * math.sin(angle)

                if scan_to_robot is not None:
                    x, y = self._transform_scan_point(x, y, scan_to_robot)

                point = self._to_pixel(x, y)
                if self._inside_image(point):
                    cv2.circle(image, point, 2, self.colors["lidar"], -1)

            angle += scan.angle_increment

    @staticmethod
    def _track_position(track):
        position = track["position"]
        return float(position[0]), float(position[1])

    def _draw_tracks(self, image, tracks, robot_pose_odom):
        robot_pos = robot_pose_odom
        wave = {"cos": math.cos(robot_pos[2]), "sin": math.sin(robot_pos[2])}

        local_tracks = []
        for track in tracks:
            odom = self._track_position(track)
            dpos = (odom[0] - robot_pos[0], odom[1] - robot_pos[1])

            pos_local = (wave[0] * dpos[0] + wave[1] * dpos[1], -wave[1] * dpos[0] + wave[0] * dpos[1])
            local_tracks.append((track, pos_local[0], pos_local[1], math.hypot(pos_local[0], pos_local[1])))

        eligible = [
            item for item in local_tracks
            if bool(item[0].get("moving_latched", False))
            and int(item[0].get("hits", 0)) >= self.min_confirmations
            and int(item[0].get("misses", 0)) == 0
            and item[3] <= self.retain_moving_distance
        ]
        nearest = min(eligible, key = lambda item: item[3]) if eligible else None

        for local_track in local_tracks:
            if local_track[3] > self.max_visual_range:
                continue

            point = self._to_pixel(local_track[1], local_track[2])
            if not self._inside_image(point, margin=8):
                continue

            if nearest is not None and local_track[0]["id"] == nearest[0]["id"]:
                color = self.colors["nearest"]
            elif bool(local_track[0].get("moving_latched", False)):
                color = self.colors["moving"]
            else:
                color = self.colors["track"]

            cv2.circle(image, point, 7, color, 2)
            cv2.putText(
                image,
                f'ID {local_track[0]["id"]} {local_track[3]:.1f}m',
                (point[0] + 9, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

            if int(local_track[0].get("hits", 0)) < self.min_confirmations:
                cv2.putText(image, "?", (point[0] + 8, point[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors["text"], 1, cv2.LINE_AA)

    def _draw_rover(self, image):
        cx = cy = self.center
        cv2.circle(image, (cx, cy), 8, self.colors["rover"], -1)
        cv2.arrowedLine(image, (cx, cy), (cx, cy - 25), self.colors["rover"], 2, tipLength = 0.35)
        cv2.putText(image, "ROBOT", (cx + 12, cy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors["rover"], 1, cv2.LINE_AA)

    def draw_legend(self, image):
        """Draw legend in image"""
        entries = [(self.colors["lidar"], "LiDAR"), (self.colors["track"], "Tracked"), (self.colors["moving"], "Moving"), (self.colors["nearest"], "Nearest")]
        y = 25
        for color, label in entries:
            cv2.circle(image, (15, y - 5), 5, color, -1)
            cv2.putText(image, label, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors["text"], 1, cv2.LINE_AA)
            y += 22

    def create_image(self, scan, tracks, robot_pose_odom, tf_buffer = None, robot_frame = "base_link"):
        """Create debug image"""
        image = np.zeros((self.size, self.size, 3), dtype = np.uint8)
        image[:] = self.colors["background"]

        self._draw_grid(image)
        self._draw_lidar_points(image, scan, tf_buffer, robot_frame)
        self._draw_tracks(image, tracks, robot_pose_odom)
        self._draw_rover(image)
        self.draw_legend(image)
        return image
