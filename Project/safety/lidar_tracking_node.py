#!/usr/bin/env python3

import math
import threading
from collections import deque

import cv2
import numpy as np
import rospy

from cv_bridge import CvBridge
from sensor_msgs.msg import LaserScan, Image
from std_msgs.msg import Float32
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


# ============================================================
# 2D TRANSFORM HELPERS
# ============================================================

def transform_points(points, T):
    """Transform Nx2 points using a 3x3 homogeneous transform."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=float)
    return points @ T[:2, :2].T + T[:2, 2]


def rigid_fit(source, target):
    """Find rigid transform mapping source points onto target points."""
    cs = source.mean(axis=0)
    ct = target.mean(axis=0)

    X = source - cs
    Y = target - ct

    U, _, Vt = np.linalg.svd(X.T @ Y)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = ct - R @ cs
    return T


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


# ============================================================
# TRACK CLASS
# ============================================================

class Track:

    def __init__(self, ident, det, stamp):
        self.id = ident

        self.x = np.array([
            det[0][0], det[0][1], 0., 0.
        ], dtype=float)

        self.P = np.diag([.15, .15, 1., 1.])
        self.size = np.asarray(det[1], dtype=float)
        self.scan_points = np.asarray(det[2], dtype=float).copy()

        self.last = stamp
        self.hits = 1
        self.misses = 0
        self.confirmed = False

        self.ever_moved = False
        self.moving = False
        self.movement_hits = 0
        self.stop_hits = 0

        self.history = deque(maxlen=100)
        self.history.append((stamp, self.x[:2].copy()))

    @property
    def pos(self):
        return self.x[:2]

    def predict(self, dt):
        dt = float(np.clip(dt, .001, .5))

        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1.]
        ], dtype=float)

        q = .15
        Q = q * np.array([
            [dt**4/4, 0, dt**3/2, 0],
            [0, dt**4/4, 0, dt**3/2],
            [dt**3/2, 0, dt**2, 0],
            [0, dt**3/2, 0, dt**2]
        ])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, det, stamp, cfg):
        z = np.asarray(det[0], dtype=float)

        H = np.array([
            [1., 0., 0., 0.],
            [0., 1., 0., 0.]
        ])

        R = np.diag([.08, .08])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x += K @ (z - H @ self.x)

        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T

        self.size = .25 * np.asarray(det[1]) + .75 * self.size
        self.scan_points = np.asarray(det[2], dtype=float).copy()

        self.last = stamp
        self.hits += 1
        self.misses = 0
        self.confirmed |= self.hits >= cfg["confirmations"]

        self.history.append((stamp, self.pos.copy()))

        while (len(self.history) > 1 and stamp - self.history[0][0] > cfg["window"]):
            self.history.popleft()

        if len(self.history) < 5:
            return

        t0, p0 = self.history[0]
        t1, p1 = self.history[-1]
        dt = t1 - t0

        if dt < min(.5, cfg["window"] * .4):
            return

        displacement = float(np.linalg.norm(p1 - p0))
        speed = displacement / max(dt, 1e-6)

        if not self.ever_moved:
            if (
                displacement > cfg["move_dist"] and
                speed > cfg["move_speed"]
            ):
                self.movement_hits += 1
            else:
                self.movement_hits = max(0, self.movement_hits - 1)

            if self.movement_hits >= 3:
                self.ever_moved = True
                self.moving = True
                rospy.logdebug("Object ID %d confirmed MOVING", self.id)

        else:
            if speed > cfg["move_speed"]:
                self.stop_hits = 0
                self.moving = True

            elif speed < cfg["stop_speed"]:
                self.stop_hits += 1
                if self.stop_hits > 40:
                    self.stop_hits = 0
                    self.ever_moved = False
                    self.movement_hits = 0
                    rospy.logdebug("Object ID %d no longer moving", self.id)
                elif self.stop_hits >= 3:
                    self.moving = False
            else:
                self.stop_hits = 0


# ============================================================
# LIDAR TRACKER
# ============================================================

class LidarTracker:

    def __init__(self):
        rospy.init_node("lidar_tracking_node")
        p = rospy.get_param

        self.scan_topic = p("~scan_topic", "/scan")

        self.stop_zone = float(p("~stop_zone", 1.6))
        self.slow_zone = float(p("~slow_zone", 3.0))

        # Only process points within slow zone + extra margin.
        self.processing_range = self.slow_zone + 3.0
        self.max_range = float(p("~max_range", self.processing_range))
        self.track_range = self.processing_range

        self.no_object_distance = 10.0

        self.nearest_distance_topic = p(
            "~nearest_moving_object_distance_topic",
            "/tracking/nearest_moving_object_distance"
        )

        self.eps = float(p("~cluster_eps", .14))
        self.min_points = int(p("~min_cluster_points", 7))
        self.max_points = int(p("~max_cluster_points", 150))

        self.max_assoc = float(p("~max_association_distance", .6))
        self.active_timeout = float(p("~active_timeout", 1.0))
        self.archive_timeout = float(p("~archive_timeout", 30.0))
        self.reid_distance = float(p("~reid_distance", .5))
        self.confirmations = int(p("~min_confirmations", 4))

        self.move_dist = float(p("~movement_distance", .9))
        self.move_speed = float(p("~movement_speed", .35))
        self.stop_speed = float(p("~stop_speed", .12))
        self.window = float(p("~movement_window", 2.0))

        self.icp_corr = float(p("~icp_max_correspondence", .45))
        self.icp_iters = int(p("~icp_iterations", 20))
        self.icp_min = int(p("~icp_min_pairs", 35))
        self.icp_trim = float(p("~icp_trim_fraction", .70))
        self.icp_max_trans = float(p("~icp_max_translation", .80))
        self.icp_max_rot = math.radians(
            float(p("~icp_max_rotation_deg", 15.0))
        )
        self.icp_stride = max(1, int(p("~icp_point_stride", 2)))
        self.icp_voxel = float(p("~icp_voxel_size", .06))

        self.cfg = {
            "confirmations": self.confirmations,
            "window": self.window,
            "move_dist": self.move_dist,
            "move_speed": self.move_speed,
            "stop_speed": self.stop_speed,
        }

        self.tracks = []
        self.archive = []
        self.next_id = 1
        self.prev_stamp = None
        self.prev_scan = None
        self.T_local_current = np.eye(3)

        self.lock = threading.RLock()
        self.bridge = CvBridge()

        self.pub = rospy.Publisher(
            "/debug/lidar_tracking_image", Image, queue_size=1
        )

        self.distance_pub = rospy.Publisher(
            self.nearest_distance_topic, Float32, queue_size=1
        )

        rospy.Subscriber(
            self.scan_topic, LaserScan, self.callback, queue_size=1
        )

        rospy.logdebug(
            "LiDAR tracker ready: ICP; slow=%.2fm stop=%.2fm "
            "processing_range=%.2fm distance_topic=%s",
            self.slow_zone,
            self.stop_zone,
            self.processing_range,
            self.nearest_distance_topic
        )

    # ========================================================
    # LASER SCAN TO CARTESIAN POINTS
    # ========================================================

    def scan_points(self, scan):
        ranges = np.asarray(scan.ranges, dtype=float)

        # The range filter is applied BEFORE ICP and clustering.
        idx = np.flatnonzero(
            np.isfinite(ranges) &
            (ranges >= max(scan.range_min, .05)) &
            (ranges <= min(
                scan.range_max,
                self.max_range,
                self.processing_range
            ))
        )

        if len(idx) < self.min_points:
            return np.empty((0, 2), dtype=float)

        angles = scan.angle_min + idx * scan.angle_increment
        x = ranges[idx] * np.cos(angles)
        y = ranges[idx] * np.sin(angles)

        return np.column_stack((x, y))
    # ========================================================
    # REDUCE POINT COUNT FOR ICP
    # ========================================================

    def icp_subset(self, points):
        pts = points[::self.icp_stride]

        if self.icp_voxel <= 0 or len(pts) < 2:
            return pts

        keys = np.floor(pts / self.icp_voxel).astype(np.int32)
        _, indices = np.unique(
            keys, axis=0, return_index=True
        )
        return pts[np.sort(indices)]

    # ========================================================
    # ROBUST POINT-TO-POINT ICP
    # ========================================================

    def estimate_motion(self, previous, current):
        """
        Estimate transform from current scan to previous scan.
        Returned transform maps current LiDAR points into
        the previous LiDAR coordinate frame.
        """
        source = self.icp_subset(current)
        target = self.icp_subset(previous)

        if len(source) < self.icp_min or len(target) < self.icp_min:
            return None, 0, float("inf")

        tree = cKDTree(target)
        T = np.eye(3)
        used = 0
        rmse = float("inf")

        for iteration in range(self.icp_iters):
            transformed = transform_points(source, T)

            distances, indices = tree.query(
                transformed,
                k=1,
                distance_upper_bound=self.icp_corr
            )

            valid = np.isfinite(distances) & (indices < len(target))

            if np.count_nonzero(valid) < self.icp_min:
                return None, int(np.count_nonzero(valid)), float("inf")

            valid_distances = distances[valid]
            valid_indices = indices[valid]
            valid_source = transformed[valid]
            valid_target = target[valid_indices]

            keep_n = max(
                self.icp_min,
                int(len(valid_distances) * self.icp_trim)
            )

            keep = np.argsort(valid_distances)[
                :min(keep_n, len(valid_distances))
            ]

            delta = rigid_fit(
                valid_source[keep],
                valid_target[keep]
            )

            T = delta @ T
            used = len(keep)

            rmse = float(np.sqrt(
                np.mean(valid_distances[keep] ** 2)
            ))

            translation_change = np.linalg.norm(delta[:2, 2])
            rotation_change = abs(yaw_of(delta))

            if translation_change < 1e-4 and rotation_change < 1e-4:
                break

        total_translation = np.linalg.norm(T[:2, 2])
        total_rotation = abs(yaw_of(T))

        if (
            total_translation > self.icp_max_trans or
            total_rotation > self.icp_max_rot
        ):
            return None, used, rmse

        return T, used, rmse

    # ========================================================
    # DBSCAN OBJECT DETECTION
    # ========================================================

    def detections(self, points):
        if len(points) < self.min_points:
            return []

        labels = DBSCAN(
            eps=self.eps,
            min_samples=self.min_points
        ).fit_predict(points)

        detections = []

        for label in np.unique(labels):
            if label < 0:
                continue

            cluster = points[labels == label]
            count = len(cluster)

            if count < self.min_points or count > self.max_points:
                continue

            extent = np.ptp(cluster, axis=0)
            width = float(extent[0])
            height = float(extent[1])
            diagonal = float(np.linalg.norm(extent))

            if diagonal < .08 or diagonal > 1.2:
                continue

            if max(width, height) > .9:
                continue

            area = max(width * height, .001)
            density = count / area

            if density < 8.0:
                continue

            center = cluster.mean(axis=0)

            detections.append((
                center,
                extent,
                cluster.copy()
            ))

        return detections

    # ========================================================
    # DATA ASSOCIATION
    # ========================================================

    def association_cost(self, track, det):
        delta = det[0] - track.pos

        if np.linalg.norm(delta) > self.max_assoc:
            return 1e6

        H = np.array([
            [1., 0., 0., 0.],
            [0., 1., 0., 0.]
        ])

        S = H @ track.P @ H.T + np.diag([.08, .08])

        try:
            maha = float(delta @ np.linalg.solve(S, delta))
        except np.linalg.LinAlgError:
            return 1e6

        if maha > 9.21:
            return 1e6

        size_cost = .5 * np.sum(np.abs(track.size - det[1]))
        return maha + size_cost

    def associate(self, dets):
        if not self.tracks or not dets:
            return (
                [],
                list(range(len(self.tracks))),
                list(range(len(dets)))
            )

        C = np.array([
            [self.association_cost(t, d) for d in dets]
            for t in self.tracks
        ])

        rows, cols = linear_sum_assignment(C)

        matches = [
            (i, j) for i, j in zip(rows, cols)
            if C[i, j] < 1e5
        ]

        used_t = {i for i, _ in matches}
        used_d = {j for _, j in matches}

        lost = [
            i for i in range(len(self.tracks))
            if i not in used_t
        ]

        new = [
            j for j in range(len(dets))
            if j not in used_d
        ]

        return matches, lost, new

    # ========================================================
    # TRACK CREATION AND REIDENTIFICATION
    # ========================================================

    def new_track(self, det, stamp):
        self.tracks.append(Track(self.next_id, det, stamp))
        self.next_id += 1

    def reidentify(self, det, stamp):
        best = None
        best_dist = self.reid_distance

        for t in self.archive:
            if stamp - t.last > self.archive_timeout:
                continue

            if np.sum(np.abs(t.size - det[1])) > .5:
                continue

            d = np.linalg.norm(t.pos - det[0])

            if d < best_dist:
                best = t
                best_dist = d

        if best is not None:
            self.archive.remove(best)
            best.x[2:] = 0.
            best.misses = 0
            best.scan_points = np.asarray(det[2], dtype=float).copy()

            best.hits = max(
                best.hits,
                self.confirmations - 1
            )

            self.tracks.append(best)

        return best

    # ========================================================
    # UPDATE ALL TRACKS
    # ========================================================

    def update_tracks(self, dets, stamp):
        if self.prev_stamp is None:
            for d in dets:
                self.new_track(d, stamp)
            return

        dt = stamp - self.prev_stamp

        if dt <= 0 or dt > 1.0:
            return

        for t in self.tracks:
            t.predict(dt)

        matches, lost, new = self.associate(dets)

        for i, j in matches:
            self.tracks[i].update(
                dets[j],
                stamp,
                self.cfg
            )

        for i in lost:
            self.tracks[i].misses += 1

        active = []

        for t in self.tracks:
            age = stamp - t.last

            if age <= self.active_timeout and t.misses <= 5:
                active.append(t)
            elif t.confirmed:
                self.archive.append(t)

        self.tracks = active

        self.archive = [
            t for t in self.archive
            if stamp - t.last <= self.archive_timeout
        ]

        for j in new:
            if self.reidentify(dets[j], stamp) is None:
                self.new_track(dets[j], stamp)

    # ========================================================
    # NEAREST POINT ON AN OBJECT THAT HAS MOVED
    # ========================================================

    def nearest_moved_object_distance(self):
        """
        Distance from LiDAR origin to nearest raw point belonging
        to a confirmed track that has moved at least once.
        Only points from the current scan are considered.
        """
        nearest = self.no_object_distance

        for track in self.tracks:
            if not (track.confirmed and track.ever_moved):
                continue

            pts = getattr(track, "scan_points", None)

            if pts is None or len(pts) == 0:
                continue

            distances = np.linalg.norm(pts, axis=1)

            if len(distances):
                nearest = min(nearest, float(np.min(distances)))

        return nearest
    # ========================================================
    # DEBUG IMAGE
    # ========================================================

    def debug_image(self, raw_points, nearest_distance):
        size = 800
        view_range = 8.0

        center = size // 2
        scale = size / (2 * view_range)

        im = np.zeros((size, size, 3), np.uint8)

        def pixel(x, y):
            return (
                int(center + x * scale),
                int(center - y * scale)
            )

        white = (255, 255, 255)
        green = (0, 255, 0)
        orange = (0, 165, 255)
        grey = (180, 180, 180)
        yellow = (0, 255, 255)
        red = (0, 0, 255)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Draw current raw LiDAR points
        for x, y in raw_points:
            if math.hypot(x, y) <= view_range:
                cv2.circle(
                    im,
                    pixel(float(x), float(y)),
                    2,
                    (100, 100, 100),
                    -1
                )

        # Distance circles
        for r in range(1, 9):
            cv2.circle(
                im,
                (center, center),
                int(r * scale),
                (35, 35, 35),
                1
            )

        cv2.circle(im, (center, center), 9, white, -1)

        # Slow and stop zones
        cv2.circle(
            im,
            (center, center),
            int(self.slow_zone * scale),
            yellow,
            1
        )

        cv2.circle(
            im,
            (center, center),
            int(self.stop_zone * scale),
            red,
            2
        )

        # Tracks are stored in local-map coordinates.
        # Convert them back to current LiDAR coordinates.
        T_inv = np.linalg.inv(self.T_local_current)

        labels = []

        for t in self.tracks:
            if not t.confirmed:
                continue

            pos = transform_points(
                t.pos.reshape(1, 2),
                T_inv
            )[0]

            x = float(pos[0])
            y = float(pos[1])

            if math.hypot(x, y) > view_range:
                continue

            # Preserve the existing color coding.
            if not t.ever_moved:
                color = grey
            elif t.moving:
                color = green
            else:
                color = orange

            px, py = pixel(x, y)

            cv2.circle(
                im,
                (px, py),
                12,
                color,
                2
            )

            # Only show object ID. No status or speed text.
            labels.append((px, py, t.id, color))

        # Rotate image 90 degrees counterclockwise
        im = cv2.rotate(
            im,
            cv2.ROTATE_90_COUNTERCLOCKWISE
        )

        # Draw object IDs after rotation
        for px, py, ident, color in labels:
            tx = py
            ty = size - 1 - px

            cv2.putText(
                im,
                "ID:%d" % ident,
                (tx + 10, ty - 10),
                font,
                .45,
                color,
                1,
                cv2.LINE_AA
            )

        cv2.putText(
            im,
            "LIDAR TRACKING - LOCAL ICP",
            (20, 25),
            font,
            .55,
            white,
            1
        )

        # Color legend
        x = 20

        for label, color in [
            ("Green=MOVING  ", green),
            ("Orange=STOPPED  ", orange),
            ("Grey=NEW", grey)
        ]:
            cv2.putText(
                im,
                label,
                (x, 50),
                font,
                .4,
                color,
                1
            )

            x += cv2.getTextSize(
                label, font, .4, 1
            )[0][0]

        cv2.putText(
            im,
            "%.1fm=SLOW ZONE" % self.slow_zone,
            (20, 75),
            font,
            .4,
            yellow,
            1
        )

        cv2.putText(
            im,
            "%.1fm=STOP ZONE" % self.stop_zone,
            (190, 75),
            font,
            .4,
            red,
            1
        )

        zone_text = (
            "STOP ZONE" if nearest_distance <= self.stop_zone else
            ("SLOW ZONE" if nearest_distance <= self.slow_zone else "NORMAL")
        )

        cv2.putText(
            im,
            "Nearest moved object point: %.2f m  |  %s" %
            (nearest_distance, zone_text),
            (20, 100),
            font,
            .42,
            white,
            1,
            cv2.LINE_AA
        )

        return im

    # ========================================================
    # LASER SCAN CALLBACK
    # ========================================================

    def callback(self, scan):
        try:
            stamp = scan.header.stamp.to_sec()

            if stamp <= 0:
                return

            raw = self.scan_points(scan)

            # If there are too few valid points, publish the
            # "no moving object" fallback distance.
            if len(raw) < self.min_points:
                self.distance_pub.publish(
                    Float32(data=self.no_object_distance)
                )
                return

            # First scan establishes the local coordinate frame
            if self.prev_scan is None:
                T_prev_current = np.eye(3)
                pairs = 0
                rmse = 0.0

            else:
                # Estimate relative rover motion
                T_prev_current, pairs, rmse = self.estimate_motion(
                    self.prev_scan,
                    raw
                )

                # Reject scans if ICP fails.
                if T_prev_current is None:
                    rospy.logwarn_throttle(
                        1.0,
                        "ICP failed (pairs=%d rmse=%.3f); scan skipped",
                        pairs,
                        rmse
                    )
                    return

            # Accumulate current scan pose in local map frame
            if self.prev_scan is not None:
                self.T_local_current = (
                    self.T_local_current @ T_prev_current
                )

            # Clear old point sets. Only current-scan points
            # may contribute to nearest-point distance.
            for track in self.tracks:
                track.scan_points = np.empty((0, 2), dtype=float)

            # Cluster points in current scan coordinates
            det_current = self.detections(raw)

            # Transform detections into local map coordinates
            det_local = []

            for center, extent, cluster_points in det_current:
                # Points have already been range-filtered.
                mapped = transform_points(
                    center.reshape(1, 2),
                    self.T_local_current
                )[0]

                det_local.append(
                    (mapped, extent, cluster_points)
                )

            with self.lock:
                self.update_tracks(det_local, stamp)

                # Save current scan as next ICP reference
                self.prev_stamp = stamp
                self.prev_scan = raw.copy()

                nearest_distance = self.nearest_moved_object_distance()
                image = self.debug_image(raw, nearest_distance)

            msg = self.bridge.cv2_to_imgmsg(
                image,
                encoding="bgr8"
            )

            msg.header = scan.header

            self.pub.publish(msg)

            self.distance_pub.publish(
                Float32(data=nearest_distance)
            )

            # ICP details go to DEBUG, not INFO.
            rospy.logdebug_throttle(
                1.0,
                "ICP pairs=%d rmse=%.3f m translation=%.3f m yaw=%.2f deg",
                pairs,
                rmse,
                float(np.linalg.norm(T_prev_current[:2, 2])),
                math.degrees(yaw_of(T_prev_current))
            )

        except Exception as exc:
            rospy.logerr_throttle(
                1.0,
                "Tracking error: %s",
                str(exc)
            )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    try:
        LidarTracker()
        rospy.spin()

    except rospy.ROSInterruptException:
        pass
