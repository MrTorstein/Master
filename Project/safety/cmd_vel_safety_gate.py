#!/usr/bin/env python3

"""
Module containing the CmdVelSafetyGate class responsible for recieving velocity instructions and filtering them based on safety status, 
before sending them to actuators.
"""

import math
import rospy

from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32


class CmdVelSafetyGate:
    """
    Class running as a ROS 1 node listening to cmd_vel_in topic and filtering any velocity data, based on recieved safety status. 
    """

    def __init__(self):
        self.topics = {
            "input": rospy.get_param("~gate/input_topic", "/safety/cmd_vel_in"),
            "output": rospy.get_param("~gate/output_topic", "/cmd_vel")
            }
        self.publish_rate = rospy.get_param("~gate/publish_rate", 20.0)
        self.timeouts = {
            "command": rospy.get_param("~gate/command_timeout", 0.3),
            "safety": rospy.get_param("~gate/safety_timeout", 0.5),
        }
        # Bypass mode
        self.bypass = rospy.get_param("~gate/bypass", False)
        if self.bypass:
            rospy.logwarn("BYPASS MODE ENABLED: Forwarding commands without safety processing!")

        self.latest_cmd = {"value": None, "time": None}
        self.safety_state = {"value": None, "time": None}
        self.speed_limit = 0.3

        self.cmd_pub = rospy.Publisher(self.topics["output"], Twist, queue_size = 1)

        rospy.Subscriber(self.topics["input"], Twist, self.cmd_callback, queue_size = 1)
        rospy.Subscriber("/safety/state", String, self.state_callback, queue_size = 1)

        _ = rospy.Timer(rospy.Duration(1.0 / self.publish_rate), self.publish_command)

        rospy.logwarn("cmd_vel safety gate started. Output to: %s", self.topics["output"])

    def cmd_callback(self, msg):
        """Called when velocity updates"""
        if self.bypass:
            self.cmd_pub.publish(msg)
            return

        self.latest_cmd["value"] = msg
        self.latest_cmd["time"] = rospy.Time.now()

    def state_callback(self, msg):
        """Called when safety state updates"""
        self.safety_state["value"] = msg.data.strip().upper()
        self.safety_state["time"] = rospy.Time.now()

    @staticmethod
    def zero_twist():
        """Return twist"""
        return Twist()

    def safety_is_valid(self, now):
        """Check safety situation"""
        if self.safety_state["value"] not in ("NORMAL", "SLOW"):
            return False
        if self.safety_state["time"] is None:
            return False
        if (now - self.safety_state["time"]).to_sec() > self.timeouts["safety"]:
            return False

        return True

    def publish_command(self, _event):
        """Publish velocity command to actuator topic"""
        now = rospy.Time.now()

        if not self.safety_is_valid(now):
            if self.latest_cmd["time"] is not None:
                self.cmd_pub.publish(self.zero_twist())
                self.latest_cmd["time"] = None
            return

        if self.latest_cmd["value"] is None or self.latest_cmd["time"] is None:
            self.cmd_pub.publish(self.zero_twist())
            return

        if (now - self.latest_cmd["time"]).to_sec() > self.timeouts["command"]:
            self.cmd_pub.publish(self.zero_twist())
            return

        out = Twist()
        out.linear = self.latest_cmd["value"].linear
        out.angular = self.latest_cmd["value"].angular
        speed = math.sqrt(self.latest_cmd["value"].x**2 + self.latest_cmd["value"].y**2 + self.latest_cmd["value"].z**2)
        if self.safety_state["value"] == "SLOW" and speed > self.speed_limit:
            scale = self.speed_limit / speed
            out.linear.x = self.latest_cmd["value"].linear.x * scale
            out.linear.y = self.latest_cmd["value"].linear.y * scale
            out.linear.z = self.latest_cmd["value"].linear.z * scale

        self.cmd_pub.publish(out)


if __name__ == "__main__":
    rospy.init_node("cmd_vel_safety_gate")
    CmdVelSafetyGate()
    rospy.spin()
