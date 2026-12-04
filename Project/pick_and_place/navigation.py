#!/usr/bin/env python3

"""
Module containing navigation methods
"""

import math
import rospy
import actionlib

from geometry_msgs.msg import Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from tf.transformations import quaternion_from_euler


def send_goal(x, y, yaw):
    """
    Send a navigation goal using the move_base action server.

    x, y : position in meters, in the 'map' frame
    yaw  : orientation in radians
    """

    rospy.loginfo("Waiting for move_base...")

    client = actionlib.SimpleActionClient('/move_base', MoveBaseAction)

    if not client.wait_for_server(rospy.Duration(10.0)):
        rospy.logerr("Could not connect to move_base!")
        return False

    goal = MoveBaseGoal()

    # Coordinate frame
    goal.target_pose.header.frame_id = 'map'
    goal.target_pose.header.stamp = rospy.Time.now()

    # Position
    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y
    goal.target_pose.pose.position.z = 0.0

    # Orientation
    q = quaternion_from_euler(0.0, 0.0, yaw)

    goal.target_pose.pose.orientation.x = q[0]
    goal.target_pose.pose.orientation.y = q[1]
    goal.target_pose.pose.orientation.z = q[2]
    goal.target_pose.pose.orientation.w = q[3]

    rospy.loginfo("Sending goal: x=%.2f, y=%.2f, yaw=%.1f degrees", x, y, math.degrees(yaw))
    client.send_goal(goal)

    rospy.loginfo("Waiting for rover to reach goal...")
    finished = client.wait_for_result()

    if not finished:
        rospy.logerr("Navigation timed out.")
        client.cancel_goal()
        return False

    state = client.get_state()
    if state == actionlib.GoalStatus.SUCCEEDED:
        rospy.loginfo("Goal reached!")
        return True

    rospy.logwarn("Navigation failed. Action state: %d", state)
    return False

def reverse(duration = 4, speed = 0.15):
    """
    Drive the rover straight backwards for a given amount of time.

    duration : seconds
    speed    : backwards speed in m/s
    """

    rospy.loginfo("Reversing for %.2f seconds at %.2f m/s", duration, speed)

    # Publisher to actuator
    cmd_pub = rospy.Publisher('/cmd_vel_in', Twist, queue_size=1)

    # Give publisher time to connect
    rospy.sleep(0.5)

    cmd = Twist()
    cmd.linear.x = -abs(speed)
    cmd.angular.z = 0.0

    rate = rospy.Rate(20)
    start_time = rospy.Time.now()

    while not rospy.is_shutdown():
        elapsed = (rospy.Time.now() - start_time).to_sec()
        if elapsed >= duration:
            break

        cmd_pub.publish(cmd)
        rate.sleep()

    cmd.linear.x = 0.0
    cmd.angular.z = 0.0
    for _ in range(5):
        cmd_pub.publish(cmd)
        rate.sleep()

    rospy.loginfo("Reverse complete.")


if __name__ == '__main__':
    rospy.init_node('leo_navigation_goal')

    # Example:
    SUCCESS = send_goal(x = 2.0, y = 1.0, yaw = math.radians(90))

    if SUCCESS:
        rospy.loginfo("Done!")
    else:
        rospy.logwarn("Could not reach goal.")
