#!/usr/bin/env python3

"""
Pick up gripper

This process does not work because the arm is not precise enough to be able to perform the pick up routine.
"""

import sys
import rospy
import moveit_commander

from geometry_msgs.msg import Pose
from std_msgs.msg import Float64


class PickGripper:

    def __init__(self):
        # Initialize MoveIt
        moveit_commander.roscpp_initialize(sys.argv)

        self.move_group_name = rospy.get_param("~move_group", "arm")
        self.move_group = moveit_commander.MoveGroupCommander(self.move_group_name)

        # Movement settings
        self.move_group.set_goal_position_tolerance(0.005)
        self.move_group.set_goal_orientation_tolerance(0.05)
        self.move_group.set_planning_time(5.0)
        self.move_group.set_num_planning_attempts(10)

        self.move_group.set_max_velocity_scaling_factor(0.10)
        self.move_group.set_max_acceleration_scaling_factor(0.10)

        # End-effector orientation
        self.orientation = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 0.1}

        self.points = [
            {"x": 0.29, "y": 0.0, "z": 0.234},  # Point 1
            {"x": 0.33, "y": 0.0, "z": 0.234},  # Point 2
            {"x": 0.33, "y": 0.0, "z": 0.240},  # Point 3
            {"x": 0.29, "y": 0.0, "z": 0.240},  # Point 4
        ]

        self.nr_attempts = 5

        rospy.loginfo("MoveIt initialized.")
        rospy.loginfo("Pose reference frame: %s", self.move_group.get_pose_reference_frame())

    def gripper(self, mode = "open"):
        """Repeatedly publish the open command until ROS shuts down."""

        if mode == "open":
            rospy.loginfo("Opening gripper.")
            pos = 0.0
        elif mode == "mid":
            rospy.loginfo("Opening midway gripper.")
            pos = -0.5
        elif mode == "close":
            rospy.loginfo("Close gripper.")
            pos = -1.1
        else:
            sys.exit(1)

        gripper_pub = rospy.Publisher("/gripper_joint/command", Float64, queue_size = 1)

        while not rospy.is_shutdown():
            if gripper_pub.get_num_connections() > 0:
                gripper_pub.publish(Float64(pos))
                rospy.sleep(1.0)

                return True

            rospy.logwarn("Waiting for gripper controller connection.")
            rospy.sleep(1.0)

        return False

    def retry_operation(self, operation, description, attempts = 3):
        """
        Retry an operation from the robot's current state.
        Return True on success, False after all attempts fail.
        """

        for attempt in range(1, attempts + 1):
            if rospy.is_shutdown():
                return False

            rospy.loginfo("%s: attempt %d/%d", description, attempt, attempts)

            try:
                if operation():
                    rospy.loginfo("%s succeeded.", description)
                    return True
            except Exception as exc:
                rospy.logwarn(
                    "%s failed on attempt %d/%d: %s",
                    description, attempt, attempts, str(exc)
                )

            if attempt < attempts:
                rospy.sleep(0.5)

        rospy.logerr("%s failed after %d attempts.", description, attempts)
        return False

    def move_to_point(self, point, index):
        """Move the end effector to a predefined Cartesian point."""

        pose = Pose()

        pose.position.x = point["x"]
        pose.position.y = point["y"]
        pose.position.z = point["z"]

        pose.orientation.x = self.orientation["x"]
        pose.orientation.y = self.orientation["y"]
        pose.orientation.z = self.orientation["z"]
        pose.orientation.w = self.orientation["w"]

        rospy.loginfo("Moving to point %d: x=%.3f, y=%.3f, z=%.3f", index, point["x"], point["y"], point["z"])

        self.move_group.set_pose_target(pose)

        try:
            success = self.move_group.go(wait=True)
            if success:
                rospy.loginfo("Reached point %d.", index)
            else:
                rospy.logerr("Movement to point %d failed.", index)

            rospy.loginfo("Reached point %d.", index)
            return success
        finally:
            self.move_group.stop()
            self.move_group.clear_pose_targets()

    def retry_until_success(self, operation, description):
        """Retry indefinitely until success or ROS shutdown."""

        attempt = 0

        while not rospy.is_shutdown():
            attempt += 1
            rospy.loginfo("%s: attempt %d", description, attempt)

            try:
                if operation():
                    rospy.loginfo("%s succeeded.", description)
                    return True
            except Exception as exc:
                rospy.logwarn("%s failed: %s", description, str(exc))

            rospy.sleep(1.0)

        return False

    def move_to_rest(self):
        """Return to rest."""

        rospy.loginfo("Returning to resting position.")

        self.move_group.set_named_target("resting")

        try:
            plan = self.move_group.plan()

            if isinstance(plan, tuple):
                success = plan[0]
                trajectory = plan[1]
            else:
                trajectory = plan
                success = trajectory is not None and len(trajectory.joint_trajectory.points) > 0
            if not success:
                rospy.logerr("Planning to resting position failed.")
                return False

            success = self.move_group.execute(trajectory, wait=True)
            if success:
                rospy.loginfo("Returned to resting position.")
            else:
                rospy.logerr("Execution to resting position failed.")

            return success

        finally:
            self.move_group.stop()
            self.move_group.clear_pose_targets()

    def pick(self):
        """Pick gripper, then return to rest."""

        # Open the gripper first
        if not self.gripper("mid"):
            return False

        success = self.retry_operation(lambda p = self.points[0], i = 1: self.move_to_point(p, i), "Move to point 1", attempts = self.nr_attempts)
        success = self.retry_operation(lambda p = self.points[1], i = 2: self.move_to_point(p, i), "Move to point 2", attempts = self.nr_attempts)
        self.gripper("close")
        success = self.retry_operation(lambda p = self.points[2], i = 3: self.move_to_point(p, i), "Move to point 3", attempts = self.nr_attempts)
        success = self.retry_operation(lambda p = self.points[3], i = 4: self.move_to_point(p, i), "Move to point 4", attempts = self.nr_attempts)
        self.gripper("mid")

        success = self.retry_until_success(self.move_to_rest, "Return to resting position")
        self.gripper("open")

        if success:
            rospy.loginfo("Gripper picked. Robot returned to rest.")

        return success

    def place(self):
        """Place gripper, then return to rest."""

        if not self.gripper("mid"):
            return False

        success = self.retry_operation(lambda p = self.points[3], i = 4: self.move_to_point(p, i), "Move to point 4", attempts = self.nr_attempts)
        success = self.retry_operation(lambda p = self.points[2], i = 3: self.move_to_point(p, i), "Move to point 3", attempts = self.nr_attempts)
        self.gripper("open")
        success = self.retry_operation(lambda p = self.points[1], i = 2: self.move_to_point(p, i), "Move to point 2", attempts = self.nr_attempts)
        success = self.retry_operation(lambda p = self.points[0], i = 1: self.move_to_point(p, i), "Move to point 1", attempts = self.nr_attempts)
        self.gripper("mid")

        success = self.retry_until_success(self.move_to_rest, "Return to resting position")
        self.gripper("open")

        if success:
            rospy.loginfo("Gripper placed. Robot returned to rest.")

        return success

if __name__ == "__main__":
    rospy.init_node("pick_gripper")
    robot = PickGripper()

    try:
        robot.pick()
        robot.place()
    finally:
        robot.move_group.stop()
        moveit_commander.roscpp_shutdown()
