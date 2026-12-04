#!/usr/bin/env python3

import math
import rospy

from std_msgs.msg import String, Float32, Bool
from safety.msg import SafetyStatus


# ======================================================
# LIDAR INPUT
# ======================================================

class LidarDistanceInput:

    def __init__(self):

        self.topic = rospy.get_param(
            "~supervisor/distance_topic",
            "/tracking/nearest_moving_object_distance"
        )

        self.timeout = rospy.get_param(
            "~supervisor/distance_timeout", 1.5
        )

        self.distance = None
        self.last_update = None

        rospy.Subscriber(
            self.topic,
            Float32,
            self.callback,
            queue_size=1
        )

        self.invalid_readings = 0
        self.max_invalid_readings = 3
        self.healthy = False

        rospy.loginfo("Lidar input: %s", self.topic)

    def callback(self, msg):

        now = rospy.Time.now()
        distance = float(msg.data)

        self.last_update = now

        if not math.isfinite(distance):

            rospy.logwarn_throttle(
                1.0,
                "LIDAR INVALID: distance is NaN or Inf: %s",
                distance
            )

            self.distance = None
            return

        if distance < 0.0:

            rospy.logwarn_throttle(
                1.0,
                "LIDAR INVALID: negative distance: %.3f",
                distance
            )

            self.distance = None
            return

        self.distance = distance

    def is_healthy(self, now):

        if self.last_update is None:
            return False

        if self.distance is None:
            return False

        age = (now - self.last_update).to_sec()

        if age > self.timeout:

            rospy.logwarn_throttle(
                1.0,
                "LIDAR TIMEOUT: %.3f seconds vs %.3f",
                age,
                self.timeout
            )

            return False

        return True

    def get_distance(self):

        return self.distance


# ======================================================
# HUMAN DETECTION INPUT
# ======================================================

class HumanDetectionInput:

    def __init__(self):

        self.distance_topic = rospy.get_param(
            "~supervisor/human_distance_topic",
            "/human_detection/nearest_distance"
        )

        self.detected_topic = rospy.get_param(
            "~supervisor/human_detected_topic",
            "/human_detection/person_detected"
        )

        self.timeout = rospy.get_param(
            "~supervisor/human_detection_timeout",
            1.5
        )

        self.distance = None
        self.person_detected = None

        self.last_distance_update = None
        self.last_detection_update = None

        rospy.Subscriber(
            self.distance_topic,
            Float32,
            self.distance_callback,
            queue_size=1
        )

        rospy.Subscriber(
            self.detected_topic,
            Bool,
            self.detection_callback,
            queue_size=1
        )

        rospy.loginfo(
            "Human distance input: %s",
            self.distance_topic
        )

        rospy.loginfo(
            "Human detection input: %s",
            self.detected_topic
        )

    def distance_callback(self, msg):

        now = rospy.Time.now()
        distance = float(msg.data)

        self.last_distance_update = now

        if not math.isfinite(distance) or distance < 0.0:

            self.distance = None
            return

        self.distance = distance

    def detection_callback(self, msg):

        self.person_detected = bool(msg.data)
        self.last_detection_update = rospy.Time.now()

    def reset(self):

        self.distance = None
        self.person_detected = None

        self.last_distance_update = None
        self.last_detection_update = None

    def is_healthy(self, now):

        if self.last_distance_update is None:

            rospy.logwarn_throttle(
                2.0,
                "HumanDetection: No distance received"
            )

            return False

        if self.last_detection_update is None:

            rospy.logwarn_throttle(
                2.0,
                "HumanDetection: No detection received"
            )

            return False

        distance_age = (
            now - self.last_distance_update
        ).to_sec()

        detection_age = (
            now - self.last_detection_update
        ).to_sec()

        if distance_age > self.timeout:

            rospy.logwarn_throttle(
                2.0,
                "HumanDetection: Distance timeout: %.3f s vs %.3f",
                distance_age,
                self.timeout
            )

            return False

        if detection_age > self.timeout:

            rospy.logwarn_throttle(
                2.0,
                "HumanDetection: Detection timeout: %.3f s vs %.3f",
                detection_age,
                self.timeout
            )

            return False

        return True

    def has_person(self):

        return self.person_detected is True

    def has_valid_distance(self):

        return (
            self.distance is not None
            and math.isfinite(self.distance)
            and self.distance >= 0.0
        )

    def has_unknown_person_distance(self):

        return (
            self.has_person()
            and not self.has_valid_distance()
        )

    def get_distance(self):

        if not self.has_person():
            return None

        if not self.has_valid_distance():
            return None

        return self.distance


# ======================================================
# SAFETY SUPERVISOR
# ======================================================

class SafetySupervisor:

    def __init__(self):

        self.publish_rate = rospy.get_param(
            "~supervisor/publish_rate", 10.0
        )

        self.stop_radius = rospy.get_param(
            "~supervisor/stop_radius", 1.6
        )

        self.stop_clear_radius = rospy.get_param(
            "~supervisor/stop_clear_radius", 1.9
        )

        self.slow_radius = rospy.get_param(
            "~supervisor/slow_radius", 3.0
        )

        self.slow_clear_radius = rospy.get_param(
            "~supervisor/slow_clear_radius", 3.3
        )

        self.stop_clear_time = rospy.get_param(
            "~supervisor/stop_clear_time", 1.0
        )

        self.normal_clear_time = rospy.get_param(
            "~supervisor/normal_clear_time", 2.0
        )

        self.sensor_recovery_time = rospy.get_param(
            "~supervisor/sensor_recovery_time", 1.0
        )

        if not (
            0.0 < self.stop_radius
            < self.stop_clear_radius
            < self.slow_radius
            < self.slow_clear_radius
        ):

            raise ValueError(
                "Radiusene må oppfylle: "
                "0 < stop < stop_clear < slow < slow_clear"
            )

        # SENSOR INPUTS

        self.lidar = LidarDistanceInput()
        self.human = HumanDetectionInput()

        # HUMAN DETECTION ENABLE

        self.enable_topic = rospy.get_param(
            "~supervisor/human_detection_enable_topic",
            "/safety/human_detection_enabled"
        )

        self.human_detection_enabled = True

        # STATE VARIABLES

        self.state = "SENSOR_FAULT"
        self.nearest_distance = math.inf

        self.clear_since = None
        self.healthy_since = None

        # PUBLISHERS

        self.state_pub = rospy.Publisher(
            "/safety/state",
            String,
            queue_size=1,
            latch=True
        )

        self.stop_pub = rospy.Publisher(
            "/safety/stop_active",
            Bool,
            queue_size=1,
            latch=True
        )

        self.status_pub = rospy.Publisher(
            "/safety/status",
            SafetyStatus,
            queue_size=1,
            latch=True
        )

        # ENABLE SUBSCRIBER

        self.enable_sub = rospy.Subscriber(
            self.enable_topic,
            Bool,
            self.enable_callback,
            queue_size=1
        )

        rospy.loginfo(
            "Human detection enable topic: %s",
            self.enable_topic
        )

        rospy.loginfo(
            "Human detection enabled by default: True"
        )

        # TIMER

        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.publish_rate),
            self.update
        )

        rospy.logwarn(
            "Safety supervisor started in SENSOR_FAULT."
        )

        rospy.loginfo(
            "STOP radius: %.2f m | SLOW radius: %.2f m",
            self.stop_radius,
            self.slow_radius
        )

    # ==================================================
    # HUMAN DETECTION ENABLE CALLBACK
    # ==================================================

    def enable_callback(self, msg):

        enabled = bool(msg.data)

        if enabled == self.human_detection_enabled:
            return

        self.human_detection_enabled = enabled

        self.healthy_since = None
        self.clear_since = None

        if enabled:

            self.human.reset()

            self.state = "SENSOR_FAULT"
            self.nearest_distance = math.inf

            rospy.logwarn(
                "HUMAN DETECTION ENABLED - waiting for fresh measurements"
            )

        else:

            rospy.logwarn(
                "HUMAN DETECTION DISABLED - using LIDAR only"
            )

    # ==================================================
    # SENSOR HEALTH
    # ==================================================

    def sensors_are_healthy(self, now):

        lidar_healthy = self.lidar.is_healthy(now)

        if not self.human_detection_enabled:
            return lidar_healthy

        human_healthy = self.human.is_healthy(now)

        return lidar_healthy and human_healthy

    # ==================================================
    # GET NEAREST DISTANCE
    # ==================================================

    def get_nearest_distance(self):

        distances = []

        lidar_distance = self.lidar.get_distance()

        if lidar_distance is not None:
            distances.append(lidar_distance)

        if self.human_detection_enabled:

            human_distance = self.human.get_distance()

            if human_distance is not None:
                distances.append(human_distance)

        if not distances:
            return math.inf

        return min(distances)

    # ==================================================
    # MAIN SAFETY STATE MACHINE
    # ==================================================

    def update(self, _event):

        now = rospy.Time.now()

        lidar_healthy = self.lidar.is_healthy(now)

        if self.human_detection_enabled:

            human_healthy = self.human.is_healthy(now)

        else:

            human_healthy = True

        # SENSOR FAULT

        if not (lidar_healthy and human_healthy):

            self.state = "SENSOR_FAULT"

            self.clear_since = None
            self.healthy_since = None

            self.nearest_distance = math.inf

            self.publish_status(
                now,
                lidar_healthy,
                human_healthy,
                -1.0
            )

            return

        # UNKNOWN HUMAN DISTANCE = IMMEDIATE STOP

        if (
            self.human_detection_enabled
            and self.human.has_unknown_person_distance()
        ):

            self.state = "STOP"

            self.clear_since = None
            self.nearest_distance = math.inf

            self.publish_status(
                now,
                lidar_healthy,
                human_healthy,
                -1.0
            )

            return

        # SENSOR RECOVERY

        if self.healthy_since is None:
            self.healthy_since = now

        if self.state == "SENSOR_FAULT":

            if (
                now - self.healthy_since
            ).to_sec() < self.sensor_recovery_time:

                self.publish_status(
                    now,
                    lidar_healthy,
                    human_healthy
                )

                return

            # Always recover into STOP

            self.state = "STOP"
            self.clear_since = None

        # GET MINIMUM SENSOR DISTANCE

        self.nearest_distance = self.get_nearest_distance()

        d = self.nearest_distance

        # STOP HAS HIGHEST PRIORITY

        if d <= self.stop_radius:

            self.state = "STOP"
            self.clear_since = None

        # RECOVER FROM STOP

        elif self.state == "STOP":

            if d <= self.stop_clear_radius:

                self.clear_since = None

            else:

                if self.clear_since is None:
                    self.clear_since = now

                if (
                    now - self.clear_since
                ).to_sec() >= self.stop_clear_time:

                    if d <= self.slow_clear_radius:
                        self.state = "SLOW"
                    else:
                        self.state = "NORMAL"

                    self.clear_since = None

        # SLOW MODE

        elif self.state == "SLOW":

            if d <= self.slow_clear_radius:

                self.clear_since = None

            else:

                if self.clear_since is None:
                    self.clear_since = now

                if (
                    now - self.clear_since
                ).to_sec() >= self.normal_clear_time:

                    self.state = "NORMAL"
                    self.clear_since = None

        # NORMAL MODE

        else:

            self.clear_since = None

            if d <= self.slow_radius:
                self.state = "SLOW"

        # PUBLISH

        self.publish_status(
            now,
            lidar_healthy,
            human_healthy
        )

    # ==================================================
    # PUBLISH SAFETY STATUS
    # ==================================================

    def publish_status(
        self,
        now,
        lidar_healthy,
        human_healthy,
        distance_override=None
    ):

        stopped = self.state in (
            "STOP",
            "SENSOR_FAULT"
        )

        if distance_override is not None:

            distance = distance_override

        elif math.isfinite(self.nearest_distance):

            distance = self.nearest_distance

        else:

            distance = -1.0

        # STATE

        self.state_pub.publish(
            String(data=self.state)
        )

        # STOP FLAG

        self.stop_pub.publish(
            Bool(data=stopped)
        )

        # COMBINED STATUS

        msg = SafetyStatus()

        msg.header.stamp = now
        msg.state = self.state
        msg.stop_active = stopped
        msg.nearest_obstacle_distance = distance
        msg.lidar_healthy = lidar_healthy
        msg.depth_camera_healthy = human_healthy

        msg.resume_allowed = (
            self.state in ("NORMAL", "SLOW")
            and lidar_healthy
            and human_healthy
        )

        self.status_pub.publish(msg)


# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":

    rospy.init_node("safety_supervisor")

    SafetySupervisor()

    rospy.spin()
