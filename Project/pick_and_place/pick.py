#!/usr/bin/env python3

"""
Module containging picking algorithm
"""

import sys

import rospy
import moveit_commander

from geometry_msgs.msg import Pose
from std_msgs.msg import Float64

class Gripper:
    """
    Styrer PhantomX Pincher-griperen via:
        /gripper_joint/command

    Type:
        std_msgs/Float64
    """

    def __init__(self, close_width):
        self.orientation = {"x": 0.0, "y": 0.573576, "z": 0.0, "w": 0.819152} # Orientation 70 degrees down
        self.command_topic = rospy.get_param("~gripper_command_topic", "/gripper_joint/command")

        self.open_position = rospy.get_param("~gripper_open_position", 0.0)
        self.closed_position = rospy.get_param("~gripper_closed_position", close_width)

        self.publisher = rospy.Publisher(self.command_topic, Float64, queue_size = 1)

        rospy.loginfo("Gripper command topic: %s", self.command_topic)
        rospy.loginfo("Gripper open position: %.4f", self.open_position)
        rospy.loginfo("Gripper closed position: %.4f", self.closed_position)

        rospy.sleep(0.5)

    def command(self, position):
        """
        Send a raw joint-position to the gripper controller.
        """

        position = float(position)
        rospy.loginfo("Sending gripper position: %.4f", position)
        self.publisher.publish(Float64(position))

    def open(self):
        """
        Open gripper
        """

        rospy.loginfo("Opening gripper.")
        self.command(self.open_position)

    def close(self):
        """
        Close gripper around object
        """

        rospy.loginfo("Closing gripper.")
        self.command(self.closed_position)

class Picker():
    """
    Responisible for picking commands sendt to MoveIt
    """

    def __init__(self, object_name, possible_objects = None):
        if possible_objects is None:
            possible_objects = {"blue_duplo": -0.8, "aruco_duplo": -0.8}
        if object_name not in possible_objects:
            rospy.logerr("Unknown object '%s'. Expected one of these [%s].", object_name, ",".join(possible_objects.keys()))
            raise ValueError

        self.target = {"target": {"x": None}, "pos": [None]}
        self.target_frame = rospy.get_param("~target_frame", "arm_base_link")
        self.move_group_name = rospy.get_param("~move_group", "arm")

        moveit_commander.roscpp_initialize(sys.argv)

        self.move_group = moveit_commander.MoveGroupCommander(self.move_group_name)
        self.gripper = Gripper(possible_objects[object_name])

        rospy.loginfo("Pose reference frame: %s", self.move_group.get_pose_reference_frame())

        # Precision
        self.move_group.set_goal_position_tolerance(0.005)
        self.move_group.set_goal_orientation_tolerance(0.05)

        self.move_group.set_planning_time(5.0)
        self.move_group.set_num_planning_attempts(10)

        # Hastighet
        self.move_group.set_max_velocity_scaling_factor(0.10)
        self.move_group.set_max_acceleration_scaling_factor(0.10)

        rospy.loginfo("MoveIt velocity scaling: 10%%")
        rospy.loginfo("MoveIt acceleration scaling: 10%%")
        rospy.loginfo("MoveIt initialized. Planning frame: %s", self.move_group.get_planning_frame())
        rospy.loginfo("End effector: %s", self.move_group.get_end_effector_link())

    def _get_target_xyz(self):
        """
        Support both DetectionResult and dict
        """

        if hasattr(self.target["target"], "x"):
            self.target["pos"] = (self.target["target"].x, self.target["target"].y, self.target["target"].z)
        elif isinstance(self.target["target"], dict):
            self.target["pos"] = (
                float(self.target["target"]["x"]), float(self.target["target"]["y"]), float(self.target["target"]["z"])
            )
        else:
            print(type(self.target["target"]))
            raise TypeError("Target must be DetectionResult or dict.")

    def create_pose(self, height = 0.05):
        """
        Create a MoveIt-pos on or over an object.
        """

        target_pos = Pose()

        target_pos.position.x = self.target["pos"][0] + 0.015
        target_pos.position.y = self.target["pos"][1]
        target_pos.position.z = self.target["pos"][2] + height

        # Orientering omtrent 70 grader nedover
        target_pos.orientation.x = self.gripper.orientation["x"]
        target_pos.orientation.y = self.gripper.orientation["y"]
        target_pos.orientation.z = self.gripper.orientation["z"]
        target_pos.orientation.w = self.gripper.orientation["w"]

        return target_pos

    def move_to_target(self, height = 0.05):
        """
        Move end effector to target
        """

        pos = self.create_pose(height = height)

        rospy.loginfo(
            "Detected target position: x=%.3f, y=%.3f, z=%.3f", self.target["pos"][0], self.target["pos"][1], self.target["pos"][2]
        )
        rospy.loginfo("Approach height: %.3f m", height)
        rospy.loginfo("MoveIt target: x=%.3f, y=%.3f, z=%.3f", pos.position.x, pos.position.y, pos.position.z)
        rospy.loginfo("Planning frame: %s", self.move_group.get_planning_frame())
        rospy.loginfo("End effector: %s", self.move_group.get_end_effector_link())
        rospy.loginfo("Pose reference frame: %s", self.move_group.get_pose_reference_frame())
        rospy.loginfo("Current pose: %s", self.move_group.get_current_pose().pose)
        rospy.loginfo("Target pose: %s", pos)

        self.move_group.set_pose_target(pos) # Send pose til MoveIt

        rospy.loginfo("Planning trajectory...")
        plan = self.move_group.plan()

        # MoveIt/ROS-versjoner kan returnere ulike strukturer
        if isinstance(plan, tuple):
            success = plan[0]
            trajectory = plan[1]
        else:
            trajectory = plan
            success = trajectory is not None and len(trajectory.joint_trajectory.points) > 0

        if not success:
            rospy.logerr("MoveIt failed to find a plan.")
            self.move_group.clear_pose_targets()
            return False

        rospy.loginfo("MoveIt plan found.")
        rospy.loginfo("Executing trajectory...")

        execution_success = self.move_group.execute(trajectory, wait=True)
        self.move_group.clear_pose_targets()

        if not execution_success:
            rospy.logerr("MoveIt failed to execute trajectory.")
            return False

        rospy.loginfo("Successfully moved.")
        return True

    def move_to_rest(self):
        """Move arm to rest position for travel"""

        rospy.loginfo("Target state: 'Resting'")

        while not rospy.is_shutdown():
            try:
                self.move_group.set_named_target("resting")
                rospy.loginfo("Planning trajectory...")
                plan = self.move_group.plan()

                if isinstance(plan, tuple):
                    success = plan[0]
                    trajectory = plan[1]
                else:
                    trajectory = plan
                    success = trajectory is not None and len(trajectory.joint_trajectory.points) > 0
                if not success:
                    rospy.logerr("MoveIt failed to find a plan.")
                    self.move_group.clear_pose_targets()
                    rospy.sleep(1.0)
                    continue

                rospy.loginfo("MoveIt plan found.")
                rospy.loginfo("Executing trajectory...")

                execution_success = self.move_group.execute(trajectory, wait = True)
                if execution_success:
                    rospy.loginfo("Successfully moved to rest position.")
                    return True

                rospy.logwarn("Execution to rest failed. Retrying in 1 second.")
            except Exception as exc:
                rospy.logwarn("Error moving to rest: %s", str(exc))
                try:
                    self.move_group.clear_pose_targets()
                except Exception:
                    pass

            rospy.sleep(1.0)

        rospy.logwarn("ROS shutdown requested; stopping rest-position retries.")
        return False

    def retry_operation(self, operation, description, attempts = 3):
        """
        Retry an operation 'attempts' number of times.
        Returning True with suksess, or False if not.
        """

        for attempt in range(1, attempts + 1):
            rospy.loginfo("%s: attempt %d/%d", description, attempt, attempts)
            try:
                if operation():
                    rospy.loginfo("%s succeeded.", description)
                    return True
                rospy.logwarn("%s failed on attempt %d/%d.", description, attempt, attempts)
            except Exception as exc:
                rospy.logwarn("%s raised an exception on attempt %d/%d: %s", description, attempt, attempts, str(exc))

            if attempt < attempts:
                rospy.sleep(0.5)

        rospy.logerr("%s failed after %d attempts.", description, attempts)
        return False

    def grip(self, mode):
        """
        Open or close gripper.

        mode:
            "open"
            "close"
        """
        if mode not in ("open", "close"):
            rospy.logerr("Unknown gripper mode '%s'. Expected 'open' or 'close'.", mode)
            return False

        rospy.loginfo("Starting gripper operation: %s", mode)

        try:
            if mode == "open":
                self.gripper.open()
            elif mode == "close":
                self.gripper.close()

            rospy.sleep(0.5)

            rospy.loginfo("Gripper operation completed: %s", mode)
            return True
        except rospy.ROSException as exc:
            rospy.logerr("Gripper ROS operation failed: %s", str(exc))
            return False
        except Exception as exc:
            rospy.logerr("Gripper operation failed: %s", str(exc))
            return False

    def pick(self, target):
        """
        Perform pick-approach.
        """

        if target is None:
            rospy.logerr("Cannot pick: target is None.")
            return False
        rospy.loginfo("Starting pick sequence.")
        self.target["target"] = target
        self._get_target_xyz()

        success = self.retry_operation(lambda: self.grip(mode = "open"), "Open gripper")
        if success:
            success = self.retry_operation(lambda: self.move_to_target(height = 0.03), "Move above target")
        if success:
            success = self.retry_operation(lambda: self.move_to_target(height = -0.01), "Move to target")
        if success:
            success = self.retry_operation(lambda: self.grip(mode = "close"), "Close gripper")
        if success:
            success = self.retry_operation(lambda: self.move_to_target(height = 0.05), "Lift object")
        if success:
            success = self.move_to_rest()
        if success:
            rospy.loginfo("Pick sequence completed successfully.")
            return True
        rospy.logerr("Pick sequence failed.")
        return False

if __name__ == "__main__":
    rospy.init_node("Resting")
    picker = Picker("blue_duplo")
    picker.move_to_rest()
