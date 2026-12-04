#!/usr/bin/env python3

"""
Module containing code to run the safety supervisor which determines safety state
"""

import math
import rospy

from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32, Bool
from safety.msg import SafetyStatus


class SafetySupervisor:
    """
    Class determining safety status based on human and object detection
    """
    def __init__(self):
        self.ros_params = {
            "scan_topic": rospy.get_param("~supervisor/scan_topic", "/scan"),
            "publish_rate": rospy.get_param("~supervisor/publish_rate", 10.0),
            "scan_timeout": rospy.get_param("~supervisor/scan_timeout", 0.5),
            "stop_radius": rospy.get_param("~supervisor/stop_radius", 2.0),
            "stop_clear_radius": rospy.get_param("~supervisor/stop_clear_radius", 2.3),
            "slow_radius": rospy.get_param("~supervisor/slow_radius", 5.0),
            "slow_clear_radius": rospy.get_param("~supervisor/slow_clear_radius", 5.3),
            "stop_clear_time": rospy.get_param("~supervisor/stop_clear_time", 1.0),
            "normal_clear_time": rospy.get_param("~supervisor/normal_clear_time", 2.0),
            "sensor_recovery_time": rospy.get_param("~supervisor/sensor_recovery_time", 1.0)
        }

        if not (
            0.0
            < self.ros_params["stop_radius"]
            < self.ros_params["stop_clear_radius"]
            < self.ros_params["slow_radius"]
            < self.ros_params["slow_clear_radius"]
        ):
            raise ValueError("Radiuses must be reached: 0 < stop < stop_clear < slow < slow_clear")

        self.state = "SENSOR_FAULT"
        self.nearest_distance = math.inf
        self.last_scan_time = None
        self.last_valid_scan_time = None
        self.clear_since = None
        self.healthy_since = None

        self.state_pub = rospy.Publisher("/safety/state", String, queue_size = 1, latch = True)
        self.distance_pub = rospy.Publisher("/safety/nearest_obstacle", Float32, queue_size = 1, latch = True)
        self.stop_pub = rospy.Publisher("/safety/stop_active", Bool, queue_size = 1, latch = True)
        self.status_pub = rospy.Publisher("/safety/status", SafetyStatus, queue_size = 1, latch = True)

        rospy.Subscriber(self.ros_params["scan_topic"], LaserScan, self.scan_callback, queue_size = 1)

        self.timer = rospy.Timer(rospy.Duration(1.0 / self.ros_params["publish_rate"]), self.update)

        rospy.logwarn("Safety supervisor started in SENSOR_FAULT.")

    def scan_callback(self, msg):
        """Called when scan is updated"""
        now = rospy.Time.now()

        valid_readings = []
        valid_count = 0

        for r in msg.ranges:
            if math.isinf(r) and r > 0:
                valid_count += 1
            elif math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                valid_readings.append(r)
                valid_count += 1

        self.last_scan_time = now

        if valid_count == 0:
            self.last_valid_scan_time = None
            self.healthy_since = None
            return

        self.last_valid_scan_time = now
        self.nearest_distance = min(valid_readings) if valid_readings else math.inf

    def scan_healthy(self, now):
        """Check scan health"""
        if self.last_scan_time is None:
            return False
        if (now - self.last_scan_time).to_sec() > self.ros_params["scan_timeout"]:
            return False
        if self.last_valid_scan_time is None:
            return False
        if (now - self.last_valid_scan_time).to_sec() > self.ros_params["scan_timeout"]:
            return False

        return True

    def update(self, _event):
        """Update state"""
        now = rospy.Time.now()

        if not self.scan_healthy(now):
            self.state = "SENSOR_FAULT"
            self.clear_since = None
            self.healthy_since = None
            self.publish_status(now, False)
            return

        if self.healthy_since is None:
            self.healthy_since = now

        if self.state == "SENSOR_FAULT":
            recovery_time = self.ros_params["sensor_recovery_time"]
            if (now - self.healthy_since).to_sec() < recovery_time:
                self.publish_status(now, True)
                return

            self.state = "STOP"

        d = self.nearest_distance

        if d <= self.ros_params["stop_radius"]:
            self.state = "STOP"
            self.clear_since = None
            self.publish_status(now, True)
            return

        transitions = {
            "STOP": ("stop_clear_radius", "stop_clear_time", lambda: "SLOW" if d <= self.ros_params["slow_clear_radius"] else "NORMAL"),
            "SLOW": ("slow_clear_radius", "normal_clear_time", lambda: "NORMAL")
        }

        if self.state in transitions:
            radius, duration, next_state = transitions[self.state]
            if d <= self.ros_params[radius]:
                self.clear_since = None
            else:
                if self.clear_since is None:
                    self.clear_since = now

                elapsed = (now - self.clear_since).to_sec()
                if elapsed >= self.ros_params[duration]:
                    self.state = next_state()
                    self.clear_since = None

        elif d <= self.ros_params["slow_radius"]:
            self.state = "SLOW"
            self.clear_since = None
        else:
            self.clear_since = None

        self.publish_status(now, True)


    def _set_state(self, state):
        self.state = state
        self.clear_since = None

    def publish_status(self, now, lidar_healthy):
        """Send new state"""

        stopped = self.state in ("STOP", "SENSOR_FAULT")
        distance = self.nearest_distance if math.isfinite(self.nearest_distance) else -1.0

        self.state_pub.publish(String(data=self.state))
        self.distance_pub.publish(Float32(data=distance))
        self.stop_pub.publish(Bool(data=stopped))

        msg = SafetyStatus()
        msg.header.stamp = now
        msg.state = self.state
        msg.stop_active = stopped
        msg.nearest_obstacle_distance = distance
        msg.lidar_healthy = lidar_healthy
        msg.depth_camera_healthy = False
        msg.resume_allowed = self.state in ("NORMAL", "SLOW") and lidar_healthy
        self.status_pub.publish(msg)


if __name__ == "__main__":
    rospy.init_node("safety_supervisor")
    SafetySupervisor()
    rospy.spin()
