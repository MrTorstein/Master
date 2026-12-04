#!/usr/bin/env python3

import math
import rospy

from geometry_msgs.msg import Twist


class ArucoDockingController:
    """
    Standalone controller for driving a Leo Rover to 50 cm in front
    of an ArUco marker.

    Input coordinates are expected to be in the rover's base_link frame:

        x    = forward distance to marker [m]
        y    = lateral position of marker [m]
        yaw  = marker yaw relative to rover [rad]

    Desired final pose:

        x   = 0.50 m
        y   = 0.00 m
        yaw = 0.00 rad

    The controller publishes geometry_msgs/Twist.

    Usage:
        controller = ArucoDockingController()
        controller.update(x=0.60, y=0.05, yaw=0.10)

    """

    TARGET_DISTANCE = rospy.get_param("~target_distance", 0.50)

    def __init__(self):
        self.distance_tolerance = rospy.get_param("~distance_tolerance", 0.02)
        self.lateral_tolerance = rospy.get_param("~lateral_tolerance", 0.02)
        self.yaw_tolerance = rospy.get_param("~yaw_tolerance", math.radians(3.0))

        # Maximum speeds.
        self.max_linear_speed = rospy.get_param("~max_linear_speed", 0.10)
        self.max_angular_speed = rospy.get_param("~max_angular_speed", 0.30)

        cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size = 1)

        # State
        self.last_update_time = None
        self.docked = False

        rospy.loginfo("========================================")
        rospy.loginfo("      ARUCO DOCKING CONTROLLER")
        rospy.loginfo("========================================")
        rospy.loginfo("Target distance:    %.3f m", self.target_distance)
        rospy.loginfo("Distance tolerance:  %.3f m", self.distance_tolerance)
        rospy.loginfo("Lateral tolerance:   %.3f m", self.lateral_tolerance)
        rospy.loginfo("Yaw tolerance:       %.2f deg", math.degrees(self.yaw_tolerance))
        rospy.loginfo("Max linear speed:    %.3f m/s", self.max_linear_speed)
        rospy.loginfo("Max angular speed:   %.3f rad/s", self.max_angular_speed)
        rospy.loginfo("cmd_vel topic:       %s", cmd_vel_topic)
        rospy.loginfo("========================================")

    @staticmethod
    def _clamp(value, minimum, maximum):
        return max(minimum, min(value, maximum))

    @staticmethod
    def _normalize_angle(angle):
        """
        Normalize angle to [-pi, +pi].
        """

        while angle > math.pi:
            angle -= 2.0 * math.pi

        while angle < -math.pi:
            angle += 2.0 * math.pi

        return angle

    def stop(self):
        """
        Immediately stop the rover.
        """

        cmd = Twist()

        cmd.linear.x = 0.0
        cmd.linear.y = 0.0
        cmd.linear.z = 0.0

        cmd.angular.x = 0.0
        cmd.angular.y = 0.0
        cmd.angular.z = 0.0

        self.cmd_pub.publish(cmd)

    def update(self, x, y, yaw):
        """
        Update controller with the latest marker pose.

        Parameters
        ----------
        x : float
            Marker forward distance [m].

        y : float
            Marker lateral position [m].

        yaw : float
            Marker yaw relative to rover [rad].
        """

        self.last_update_time = rospy.Time.now()

        x = float(x)
        y = float(y)
        yaw = float(yaw)
        yaw = self._normalize_angle(yaw) # Normalize yaw

        # Calculate errors
        distance_error = x - self.target_distance
        lateral_error = y
        yaw_error = self._normalize_angle(yaw)

        # Check docking condition
        if abs(distance_error) <= self.distance_tolerance and abs(lateral_error) <= self.lateral_tolerance and abs(yaw_error) <= self.yaw_tolerance:
            if not self.docked:
                rospy.loginfo("========================================")
                rospy.loginfo("DOCKED")
                rospy.loginfo("x=%.3f m  y=%.3f m  yaw=%.2f deg", x, y, math.degrees(yaw))
                rospy.loginfo("========================================")
            self.docked = True
            self.stop()
            return

        self.docked = False

        # ANGULAR CONTROL
        # There are two things we want:
        #
        #   1. Marker centered in y
        #   2. Rover facing marker / marker aligned with rover
        #
        # We therefore combine lateral error and yaw error.
        angular_from_y = 1.5 * lateral_error
        angular_from_yaw = 1.5 * yaw_error
        angular = angular_from_y + angular_from_yaw
        angular = self._clamp(angular, -self.max_angular_speed, self.max_angular_speed)

        # LINEAR CONTROL
        # Never drive backwards.
        #
        # If the marker is already closer than 50 cm,
        # linear velocity becomes zero.
        if x > self.target_distance:
            linear = 0.8 * distance_error
            linear = self._clamp(linear, 0.0, self.max_linear_speed)
        else:
            linear = 0.0

        # REDUCE FORWARD SPEED WHILE BADLY ALIGNED

        # If the marker is far off to the side or the yaw error
        # is large, turn first rather than driving straight into
        # the marker.

        lateral_factor = 1.0
        if abs(lateral_error) > 0.10:
            lateral_factor = 0.25

        yaw_factor = 1.0
        if abs(yaw_error) > math.radians(20.0):
            yaw_factor = 0.25

        linear *= min(lateral_factor, yaw_factor)

        # Publish
        cmd = Twist()
        cmd.linear.x = linear
        cmd.linear.y = 0.0
        cmd.linear.z = 0.0
        cmd.angular.x = 0.0
        cmd.angular.y = 0.0
        cmd.angular.z = angular
        self.cmd_pub.publish(cmd)

        # Debug output
        rospy.loginfo_throttle(
            0.5,
            "DOCK | x=%.3f y=%.3f yaw=%.1fdeg | ex=%.3f ey=%.3f eyaw=%.1fdeg | v=%.3f w=%.3f",
            x,
            y,
            math.degrees(yaw),
            distance_error,
            lateral_error,
            math.degrees(yaw_error),
            linear,
            angular
        )

    def watchdog(self):
        """
        Stop the rover if update() has not been called recently.

        Call this periodically from the main program.
        """

        if self.last_update_time is None:
            self.stop()
            return

        age = (rospy.Time.now() - self.last_update_time).to_sec()
        if age > 0.5:
            rospy.logwarn_throttle(2.0, "ArUco controller timeout (%.2f s) - STOP", age)
            self.stop()

    def reset(self):
        """
        Reset docking state.
        """

        self.docked = False
        self.last_update_time = None

        self.stop()
