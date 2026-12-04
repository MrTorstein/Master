#!/usr/bin/env python3

"""
Module containing methods for placing object after it was picked up.
"""

import rospy

from pick import Picker

class Placer(Picker):
    """
    Responisible for placing commands sendt to MoveIt
    """

    def __init__(self, object_name):
        possible_objects = {"blue_duplo": 0.005, "aruco_duplo": 0.005}
        super().__init__(object_name, possible_objects)
        self.height = possible_objects[object_name]

    def _get_target_xyz(self):
        """Unused function"""
        rospy.logerr("This function is not in use! This is a place class")

    def move_to_target(self, height = 0.05):
        """
        Move end effector to the target
        """

        self.target["pos"] = (0.29 - 0.015, 0.0, 0.206110)
        pos = self.create_pose(height = height)

        rospy.loginfo("Approach height: %.3f m", height)
        rospy.loginfo("MoveIt target: x=%.3f, y=%.3f, z=%.3f", pos.position.x, pos.position.y, pos.position.z)
        rospy.loginfo("Planning frame: %s", self.move_group.get_planning_frame())
        rospy.loginfo("End effector: %s", self.move_group.get_end_effector_link())
        rospy.loginfo("Pose reference frame: %s", self.move_group.get_pose_reference_frame())
        rospy.loginfo("Current pose: %s", self.move_group.get_current_pose().pose)
        rospy.loginfo("Target pose: %s", pos)

        self.move_group.set_pose_target(pos) # Send pos to MoveIt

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

    def grip(self, mode = "open"):
        """
        Open gripper
        """
        return super().grip("open")

    def pick(self, target = None):
        """Unused function"""
        rospy.logerr("This function is not in use! This is a place class")

    def place(self):
        """
        Perform placing of object
        """

        rospy.loginfo("Starting place sequence.")

        success = self.retry_operation(lambda: self.move_to_target(height = 0.03), "Move above target")
        if success:
            success = self.retry_operation(lambda: self.move_to_target(height = self.height), "Move to target")
        if success:
            success = self.retry_operation(self.grip, "Open gripper")
        if success:
            success = self.retry_operation(lambda: self.move_to_target(height = 0.05), "Move away from object")
        if success:
            success = self.move_to_rest()
        if success:
            rospy.loginfo("Arm is now at rest.")
            rospy.loginfo("Place sequence completed successfully.")
            return True
        rospy.logerr("Place sequence failed.")
        return False

if __name__ == "__main__":
    rospy.init_node("place")

    picker = Picker("blue_duplo")
    placer = Placer("blue_duplo")
    picker.move_to_rest()
    placer.place()
