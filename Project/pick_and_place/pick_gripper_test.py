#!/usr/bin/env python3

import sys
import rospy
import moveit_commander
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64

rospy.init_node("test_arm")
moveit_commander.roscpp_initialize(sys.argv)
arm = moveit_commander.MoveGroupCommander("arm")
gripper = rospy.Publisher("/gripper_joint/command", Float64, queue_size = 1)
arm.set_max_velocity_scaling_factor(0.1)
arm.set_max_acceleration_scaling_factor(0.1)

def move_to(x, y, z):
    pose = Pose()
    pose.position.x = x
    pose.position.y = y
    pose.position.z = z

    pose.orientation.x = 0.0
    pose.orientation.y = 0.0
    pose.orientation.z = 0.0
    pose.orientation.w = 0.1

    arm.set_pose_target(pose)
    arm.go(wait = True)
    arm.stop()
    arm.clear_pose_targets()

    #gripper.publish(Float64(0.0))  # Åpne
    #gripper.publish(Float64(-0.8)) # Lukk

X = 0.1
Y = 0.2
Z = 0.3
move_to(X, Y, Z)

moveit_commander.roscpp_shutdown()
