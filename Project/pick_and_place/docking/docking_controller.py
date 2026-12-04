#!/usr/bin/env python3

"""
Module containg class running docking sequence
"""

import math
import rospy

from geometry_msgs.msg import Twist


class DockingController:
    """
    Dual-camera ArUco docking controller.
    """

    SEARCH_ZED = "SEARCH_ZED"
    APPROACH_ZED = "APPROACH_ZED"
    ALIGN_ZED_GEOMETRY = "ALIGN_ZED_GEOMETRY"

    SEARCH_PI = "SEARCH_PI"
    APPROACH_PI = "APPROACH_PI"
    PI_CORRECTION = "PI_CORRECTION"

    DONE = "DONE"

    def __init__(self):
        # Distances
        self.params = {
            "zed_distance": rospy.get_param("~zed_distance", 0.60),
            "zed_distance_tol": rospy.get_param("~zed_distance_tolerance", 0.10),
            "pi_distance": rospy.get_param("~pi_distance", 0.25),
            "pi_distance_tol": rospy.get_param("~pi_distance_tolerance", 0.02)
        }

        # ZED geometry tolerance
        self.params["zed_lateral_tol"] = rospy.get_param("~zed_lateral_tolerance", 0.1)
        self.params["zed_bearing_tol"] = math.radians(rospy.get_param("~zed_bearing_tolerance_deg", 8.0))
        self.params["zed_normal_tol"] = math.radians(rospy.get_param("~zed_normal_tolerance_deg", 8.0))

        # Pi camera geometry tolerance
        self.params["pi_bearing_tol"] = math.radians(rospy.get_param("~pi_bearing_tolerance_deg", 2.0))
        self.params["pi_normal_tol"] = math.radians(rospy.get_param("~pi_normal_tolerance_deg", 2.0))

        self.params["target_yaw"] = math.radians(rospy.get_param("~target_yaw_deg", 180.0))
        self.params["k_bearing"] = rospy.get_param("~k_bearing", 0.8)

        # Optional marker yaw
        self.params["use_marker_yaw"] = rospy.get_param("~use_marker_yaw", False)
        self.params["marker_yaw_target"] = math.radians(rospy.get_param("~marker_yaw_target_deg", 0.0))
        self.params["marker_yaw_tol"] = math.radians(rospy.get_param("~marker_yaw_tolerance_deg", 5.0))

        # Speeds
        self.params["zed_forward_speed"] = rospy.get_param("~zed_forward_speed", 0.04)
        self.params["pi_forward_speed"] = rospy.get_param("~pi_forward_speed", 0.025)
        self.params["max_angular_speed"] = rospy.get_param("~max_angular_speed", 0.25)

        # ZED reverse/arc correction
        self.params["zed_correction_reverse_speed"] = rospy.get_param("~correction_reverse_speed", 0.1)
        self.params["correction_max_duration"] = rospy.get_param("~correction_max_duration", 2.0)
        self.params["correction_angle_step"] = rospy.get_param("~correction_angle_step", 0.4)
        self.params["correction_lateral_threshold"] = rospy.get_param("~correction_lateral_threshold", 0.035)
        self.params["zed_correction_phase_duration"] = rospy.get_param(
            "~zed_correction_phase_duration",
            self.params["correction_max_duration"] / 2.0
        )
        self.params["zed_correction_phase"] = 0
        self.params["correction_direction"] = 0
        self.params["correction_active"] = False

        # PI reverse/arc correction
        self.params["pi_correction_reverse_speed"] = rospy.get_param("~pi_correction_reverse_speed", 0.1)
        self.params["pi_correction_duration"] = rospy.get_param("~pi_correction_duration", 1.0)
        self.params["pi_correction_angular_speed"] = rospy.get_param("~pi_correction_angular_speed", 0.23)
        self.params["pi_correction_phase"] = 0
        self.params["pi_correction_direction"] = 0

        # PI center
        self.params["pi_center_tol"] = math.radians(rospy.get_param("~pi_center_tolerance_deg", 2.0))
        self.params["pi_center_max_bearing"] = math.radians(rospy.get_param("~pi_center_max_bearing_deg", 4.0))
        self.params["pi_min_angular_speed"] = rospy.get_param("~pi_min_angular_speed", 0.035)

        self.params["lost_timeout"] = rospy.Duration(rospy.get_param("~lost_timeout", 0.8))

        self.params["confirmations_required"] = rospy.get_param("~geometry_confirmations_required", 4)

        cmd_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel_in")
        self.params["cmd_pub"] = rospy.Publisher(cmd_topic, Twist, queue_size = 1)

        # State
        self.state = self.SEARCH_ZED
        self.state_params = {
            "state_start_time": rospy.Time.now(),
            "last_zed_result": None,
            "last_zed_time": None,
            "last_pi_result": None,
            "last_pi_time": None
        }

        self.geometry_confirmations = 0

        self.finished = False

        # Startup information
        rospy.loginfo("       Dual Camera Docking")
        rospy.loginfo("Camera switch distance: %.3f m", self.params["zed_distance"])
        rospy.loginfo("Final distance: %.3f m", self.params["pi_distance"])
        rospy.loginfo("ZED bearing tolerance: %.1f deg", math.degrees(self.params["zed_bearing_tol"]))
        rospy.loginfo("ZED normal tolerance: %.1f deg", math.degrees(self.params["zed_normal_tol"]))
        rospy.loginfo("PI bearing tolerance: %.1f deg", math.degrees(self.params["pi_bearing_tol"]))
        rospy.loginfo("PI normal tolerance: %.1f deg", math.degrees(self.params["pi_normal_tol"]))

    @staticmethod
    def normalize_angle(angle):
        """Normalize angle"""

        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def is_done(self):
        """Returns state of process"""
        return self.finished or self.state == self.DONE

    def stop(self):
        """Publish stop velocity"""
        self.params["cmd_pub"].publish(Twist())

    def _set_state(self, new_state):
        """Set docking state"""
        if new_state == self.state:
            return

        rospy.loginfo("DOCKING STATE: %s -> %s", self.state, new_state)

        self.state = new_state
        self.state_params["state_start_time"] = rospy.Time.now()

        self.geometry_confirmations = 0
        self.params["correction_active"] = False

    # Availability
    def zed_available(self):
        """Check ZED camera state"""
        return (
            self.state_params["last_zed_result"] is not None
            and self.state_params["last_zed_time"] is not None
            and rospy.Time.now() - self.state_params["last_zed_time"] < self.params["lost_timeout"]
        )

    def pi_available(self):
        """Check Pi camera state"""
        return (
            self.state_params["last_pi_result"] is not None
            and self.state_params["last_pi_time"] is not None
            and rospy.Time.now() - self.state_params["last_pi_time"] < self.params["lost_timeout"]
        )

    # Geometry
    @staticmethod
    def calculate_bearing(result):
        """Calculate correction bearing"""
        return math.atan2(result.pose[1], result.pose[0])

    def calculate_normal_error(self, result):
        """Calculate yaw error"""
        if result is None or result.normal_yaw is None:
            return None
        return self.normalize_angle(result.normal_yaw - self.params["target_yaw"])

    def calculate_marker_yaw_error(self, result):
        """Calculate marker yaw error"""
        return self.normalize_angle(result.pose[3] - self.params["marker_yaw_target"])

    def approach_zed(self, result):
        """Perform step of docking using ZED camera"""
        if self.state == self.SEARCH_ZED:
            self.stop()
            if result is not None:
                self._set_state(self.APPROACH_ZED)
            else:
                return

        if result is None:
            self.stop()
            if not self.zed_available():
                rospy.logwarn_throttle(2.0, "ZED marker lost.")
                self._set_state(self.SEARCH_ZED)
            return

        distance = result.distance
        bearing = self.calculate_bearing(result)

        if distance <= self.params["zed_distance"]:
            self.stop()
            rospy.loginfo("ZED reached %.3f m.", distance)
            self._set_state(self.ALIGN_ZED_GEOMETRY)

            return

        cmd = Twist()
        cmd.linear.x = self.params["zed_forward_speed"]
        cmd.angular.z = max(-self.params["max_angular_speed"], min(self.params["max_angular_speed"], -self.params["k_bearing"] * bearing))

        self.params["cmd_pub"].publish(cmd)

        rospy.loginfo_throttle(
            0.5,
            "ZED APPROACH | distance=%.3f | y=%+.3f | bearing=%+.1f deg | v=%.3f | w=%+.3f",
            distance,
            result.pose[1],
            math.degrees(bearing),
            cmd.linear.x,
            cmd.angular.z
        )

    def align_zed_geometry(self, result):
        """Align geometry using ZED camera"""
        if result is None:
            self.stop()
            if not self.zed_available():
                self._set_state(self.SEARCH_ZED)
            return

        distance = result.distance
        y = result.pose[1]

        bearing = self.calculate_bearing(result)
        normal_error = self.calculate_normal_error(result)

        distance_ok = abs(distance - self.params["zed_distance"]) <= self.params["zed_distance_tol"]
        lateral_ok = abs(y) <= self.params["zed_lateral_tol"]
        bearing_ok = abs(bearing) <= self.params["zed_bearing_tol"]
        normal_ok = normal_error is not None and abs(normal_error) <= self.params["zed_normal_tol"]
        yaw_ok = True

        if self.params["use_marker_yaw"]:
            yaw_error = self.calculate_marker_yaw_error(result)
            yaw_ok = abs(yaw_error) <= self.params["marker_yaw_tol"]

        # All ZED geometry acceptable
        if distance_ok and lateral_ok and bearing_ok and normal_ok and yaw_ok:
            self.stop()

            self.geometry_confirmations += 1

            rospy.loginfo_throttle(
                0.5,
                "ZED GEOMETRY OK | distance=%.3f | "
                "y=%+.3f | bearing=%+.1f deg | "
                "normal=%+.1f deg | confirm=%d/%d",
                distance,
                y,
                math.degrees(bearing),
                math.degrees(normal_error),
                self.geometry_confirmations,
                self.params["confirmations_required"])

            if self.geometry_confirmations >= self.params["confirmations_required"]:
                rospy.loginfo("ZED geometry confirmed.")
                rospy.loginfo("Switching to PI camera.")
                self._set_state(self.SEARCH_PI)

            return

        # Geometry not OK
        self.geometry_confirmations = 0
        distance_error = distance - self.params["zed_distance"]

        # Distance correction
        if abs(distance_error) > self.params["zed_distance_tol"]:
            if distance > self.params["zed_distance"]:
                cmd = Twist()
                cmd.linear.x = min(self.params["zed_forward_speed"], 0.025)
                cmd.angular.z = max(-self.params["max_angular_speed"], min(self.params["max_angular_speed"], -self.params["k_bearing"] * bearing))
                self.params["cmd_pub"].publish(cmd)
            else:
                self.stop()

            return

        if not lateral_ok:
            self.start_lateral_correction(y)
            return

        if not bearing_ok  or not normal_ok or not yaw_ok:
            self.start_orientation_correction(bearing, normal_error, 0.0)
            return

        self.stop()

    def start_lateral_correction(self, y):
        """Correct lateral error"""
        self.params["correction_active"] = True
        self.params["zed_correction_phase"] = 1
        self.state_params["state_start_time"] = rospy.Time.now()
        self.params["correction_direction"] = +1 if y > 0.0 else -1

        rospy.loginfo("Starting ZED S correction | y=%+.3f | first=%s", y, "LEFT" if self.params["correction_direction"] > 0 else "RIGHT")
        self.execute_correction()

    def start_orientation_correction(self, bearing, normal_error, yaw_error):
        """Prepare orientation correction"""
        self.params["correction_active"] = True

        self.params["zed_correction_phase"] = 1
        self.state_params["state_start_time"] = rospy.Time.now()

        error = normal_error if normal_error is not None else bearing

        if self.params["use_marker_yaw"] and abs(yaw_error) > abs(error):
            error = yaw_error

        self.params["correction_direction"] = -1 if error > 0.0 else +1

        rospy.loginfo(
            "Starting ZED S correction | bearing=%+.1f deg | normal=%+.1f deg | first=%s",
            math.degrees(bearing),
            math.degrees(normal_error) if normal_error is not None else 0.0,
            "LEFT" if self.params["correction_direction"] > 0 else "RIGHT")

        self.execute_correction()

    def execute_correction(self):
        """Perform orientation correction with an arc movement"""
        if not self.params["correction_active"]:
            self.stop()
            return

        elapsed = (rospy.Time.now() - self.state_params["state_start_time"]).to_sec()
        if elapsed >= self.params["zed_correction_phase_duration"]:
            self.stop()
            if self.params["zed_correction_phase"] == 1:
                self.params["zed_correction_phase"] = 2
                self.state_params["state_start_time"] = rospy.Time.now()
                return

            # Correction finished, measured again.
            self.params["zed_correction_phase"] = 0
            self.params["correction_active"] = False

            rospy.loginfo("Correction done, remeasuring")

            return

        direction = self.params["correction_direction"]

        if self.params["zed_correction_phase"] == 2:
            direction = -direction

        angular_speed = max(
            0.03,
            min(self.params["correction_angle_step"] / max(self.params["correction_max_duration"], 0.1), self.params["max_angular_speed"])
        )

        cmd = Twist()
        cmd.linear.x = -self.params["correction_reverse_speed"]
        cmd.angular.z = direction * angular_speed

        self.params["cmd_pub"].publish(cmd)

        rospy.loginfo_throttle(
            0.3,
            "ZED REVERSE/TURN | phase=%d | reverse=%.3f | w=%+.3f",
            self.params["zed_correction_phase"],
            cmd.linear.x, cmd.angular.z
        )

    def approach_pi(self, result):
        """Perform approach using Pi camera"""

        if self.state == self.SEARCH_PI:
            self.stop()
            if result is not None:
                rospy.loginfo("Pi camera acquired marker.")
                self._set_state(self.APPROACH_PI)
            else:
                return

        if result is None:
            self.stop()
            if not self.pi_available():
                rospy.logwarn_throttle(2.0, "Pi marker lost.")
                self._set_state(self.SEARCH_PI)

            return

        distance = result.distance
        bearing = self.calculate_bearing(result)
        normal_error = self.calculate_normal_error(result)

        # At final distance
        if abs(distance - self.params["pi_distance"]) <= self.params["pi_distance_tol"]:
            self.stop()
            bearing_ok = abs(bearing) <= self.params["pi_bearing_tol"]
            normal_ok = normal_error is not None and abs(normal_error) <= self.params["pi_normal_tol"]
            yaw_ok = True

            if self.params["use_marker_yaw"]:
                yaw_error = self.calculate_marker_yaw_error(result)
                yaw_ok = abs(yaw_error) <= self.params["marker_yaw_tol"]

            # Final geometry OK
            if bearing_ok and normal_ok and yaw_ok:
                self.geometry_confirmations += 1

                rospy.loginfo(
                    "FINAL CONFIRMATION %d/%d | distance=%.3f | bearing=%+.1f deg | normal=%+.1f deg",
                    self.geometry_confirmations,
                    self.params["confirmations_required"],
                    distance,
                    math.degrees(bearing),
                    math.degrees(normal_error)
                )

                if self.geometry_confirmations >= self.params["confirmations_required"]:
                    self.finished = True
                    self._set_state(self.DONE)
                    self.stop()
                    rospy.loginfo("          Docking complete")

                return

            self.geometry_confirmations = 0
            self.start_pi_correction(bearing, normal_error)

            return

        # Too close
        if distance < self.params["pi_distance"]:
            self.stop()
            self.geometry_confirmations = 0
            rospy.logwarn_throttle(1.0, "Pi reports %.3f m. Already closer than target %.3f m.", distance, self.params["pi_distance"])
            return

        # Normal approach
        self.geometry_confirmations = 0

        angular = self.params["k_bearing"] * bearing
        if normal_error is not None:
            angular += 0.5 * normal_error

        angular = max(-self.params["max_angular_speed"], min(self.params["max_angular_speed"], angular))

        cmd = Twist()
        cmd.linear.x = self.params["pi_forward_speed"]
        cmd.angular.z = angular
        self.params["cmd_pub"].publish(cmd)

        rospy.loginfo_throttle(
            0.4,
            "PI APPROACH | distance=%.3f | bearing=%+.1f deg | normal_error=%+.1f deg | v=%.3f | w=%+.3f",
            distance,
            math.degrees(bearing),
            math.degrees(normal_error) if normal_error is not None else 0.0,
            cmd.linear.x,
            cmd.angular.z
        )

    def start_pi_correction(self, bearing, normal_error):
        """Prepare correction using Pi camera"""
        self.stop()

        if bearing > 0.0:
            self.params["pi_correction_direction"] = -1
        else:
            self.params["pi_correction_direction"] = +1

        self.params["pi_correction_phase"] = 1
        self.state_params["state_start_time"] = rospy.Time.now()

        rospy.loginfo(
            "PI CORRECTION START | bearing=%+.1f deg | normal=%+.1f deg | first=%s",
            math.degrees(bearing),
            math.degrees(normal_error) if normal_error is not None else 0.0,
            "RIGHT" if self.params["pi_correction_direction"] < 0 else "LEFT"
        )

        self._set_state(self.PI_CORRECTION)

    def execute_pi_correction(self):
        """Perform correction using pi camera"""
        elapsed = (rospy.Time.now() - self.state_params["state_start_time"]).to_sec()

        # Phase complete
        if elapsed >= self.params["pi_correction_duration"]:

            self.stop()

            if self.params["pi_correction_phase"] == 1:
                self.params["pi_correction_phase"] = 2
                self.state_params["state_start_time"] = rospy.Time.now()

                return

            self.params["pi_correction_phase"] = 0
            rospy.loginfo("Pi correction done, remeasuring")
            self._set_state(self.APPROACH_PI)

            return

        direction = self.params["pi_correction_direction"]
        if self.params["pi_correction_phase"] == 2:
            direction = -direction

        cmd = Twist()
        cmd.linear.x = -self.params["pi_correction_reverse_speed"]
        cmd.angular.z = direction * self.params["pi_correction_angular_speed"]
        self.params["cmd_pub"].publish(cmd)

        rospy.loginfo_throttle(
            0.3,
            "PI REVERSE/TURN | phase=%d | reverse=%.3f | w=%+.3f",
            self.params["pi_correction_phase"],
            cmd.linear.x,
            cmd.angular.z
        )

    # Main update
    def update(self, zed_result, pi_result):
        """Main method"""
        if zed_result is not None:
            self.state_params["last_zed_result"] = zed_result
            self.state_params["last_zed_time"] = rospy.Time.now()

        if pi_result is not None:
            self.state_params["last_pi_result"] = pi_result
            self.state_params["last_pi_time"] = rospy.Time.now()

        # Done
        if self.state == self.DONE:
            self.stop()
            return

        # ZED
        if self.state in (self.APPROACH_ZED, self.SEARCH_ZED):
            self.approach_zed(zed_result)
            return

        if self.state == self.ALIGN_ZED_GEOMETRY:
            if self.params["correction_active"]:
                self.execute_correction()
            else:
                self.align_zed_geometry(zed_result)
            return

        # Pi
        if self.state in (self.APPROACH_PI, self.SEARCH_PI):
            self.approach_pi(pi_result)
            return

        # Pi correction
        if self.state == self.PI_CORRECTION:
            if pi_result is None:
                self.stop()
                if not self.pi_available():
                    rospy.logwarn_throttle(1.0, "Pi marker lost during correction.")
                    self._set_state(self.SEARCH_PI)
            else:
                self.execute_pi_correction()
            return

    def shutdown(self):
        """Stopping sequence"""
        rospy.loginfo("Stopping docking controller...")
        self.stop()
