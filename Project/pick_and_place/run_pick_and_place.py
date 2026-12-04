#!/usr/bin/env python3
"""
Main pick and place module
"""

import argparse

import rospy

from detect import ZedDetector
from pick import Picker
from place import Placer

from detectors.blue_duplo import BlueDuploDetector
from detectors.aruco_duplo import ArucoDuploDetector

class PickAndPlace():
    """
    Class resplonsible for picking and placing objects
    Possible actions:
        detect
        pick
        place
        all
    Possible objects:
        blue_duplo
    """

    AVAILABLE_ACTIONS = [None, "detect", "pick", "place", "all"]
    AVAILABLE_OBJECTS = [None, "blue_duplo", "aruco_duplo"]

    def __init__(self, action = None, object_name = None):
        self.detector = None
        self.zed_detector = None

        self.action = action
        self.object = object_name

        self._get_action_object()

    def help(self):
        """Prints and returns available actions and objects"""
        actions_text = "Available actions: ", ",".join(map(str, self.AVAILABLE_ACTIONS))
        objects_text = "Available objects: ", ",".join(map(str, self.AVAILABLE_OBJECTS))
        rospy.loginfo(actions_text)
        rospy.loginfo(objects_text)

        return f"{actions_text} | {objects_text}"

    def create_detectors(self, object_name):
        """Create object detector"""
        if object_name == "blue_duplo":
            self.detector = BlueDuploDetector()
        elif object_name == "aruco_duplo":
            self.detector = ArucoDuploDetector()
        else:
            raise ValueError(f"Unsupported object: {object_name}")

        self.zed_detector = ZedDetector(detector = self.detector)

    def detect_target(self):
        """
        Detect selected object
        Returns:
            Success state | DetectionResult or None if ROS exits.
        """

        rospy.loginfo("Starting detection.")
        rate = rospy.Rate(1)
        while not rospy.is_shutdown():
            success, target = self.zed_detector.detect()
            if success:
                rospy.loginfo("DETECT: SUCCESS | target x=%.3f y=%.3f z=%.3f", target.x, target.y, target.z)
                return True, target
            rospy.logwarn_throttle(2.0, "DETECT: FAILED - trying again...")
            rate.sleep()
        return False, None

    def _get_action_object(self):
        """
        Getting action and object_name from either commandline arguments or class input.
        """
        parser = argparse.ArgumentParser(description = "Modular pick and place system for Leo Rover, PhantomX Pincher and ZED2")
        actions = parser.add_mutually_exclusive_group(required = False)
        actions.add_argument("--detect", action = "store_const", dest = "action", const = "detect", help = "Detect the selected object")
        actions.add_argument("--pick", action = "store_const", dest = "action", const = "pick", help = "Detect object and pick it up")
        actions.add_argument("--place", action = "store_const", dest = "action", const = "place", help = "Place the selected object")
        actions.add_argument("--all", action = "store_const", dest = "action", const = "all", help = "Detect, pick and place the selected object")
        objects = parser.add_mutually_exclusive_group(required = False)
        objects.add_argument("--blue_duplo", action = "store_const", dest = "object", const = "blue_duplo", help = "Select blue Duplo as target object")
        objects.add_argument("--aruco_duplo", action = "store_const", dest = "object", const = "aruco_duplo", help = "Select ArUco DUPLO as target object")
        args, _ = parser.parse_known_args()

        if self.object is None:
            if args.object is None:
                parser.error("No object selected.")
                raise ValueError()
            self.object = args.object
        if self.action is None:
            if args.action is None:
                parser.error("No action selected.")
                raise ValueError()
            self.action = args.action

        if self.action not in self.AVAILABLE_ACTIONS:
            rospy.logerr("Unavailable action selected. %s", str(self.action))
            self.help()
            raise ValueError()
        if self.object not in self.AVAILABLE_OBJECTS:
            rospy.logerr("Unavailable object selected. %s", str(self.object))
            self.help()
            raise ValueError()

    def main(self):
        """
        Main function controlling pick and place operation
        """

        rospy.loginfo("       Pick and place")
        rospy.loginfo("Selected object: %s", self.object)
        rospy.loginfo("Selected action: %s", self.action)

        picker = Picker(self.object)
        picker.move_to_rest()

        success = False
        target = None
        if self.action in ["detect", "pick", "all"]:                        # Detect
            self.create_detectors(self.object)
            success, target = self.detect_target()
        if success and self.action in ["pick", "all"]:                      # Pick
            success = picker.pick(target)
        if self.action == "place" or (success and self.action == "all"):    # Place
            success = Placer(self.object).place()
        if success:
            rospy.loginfo("%s: SUCCESS", self.action.upper())
            return True
        rospy.logwarn("%s: FAILED", self.action.upper())
        return False


if __name__ == "__main__":
    rospy.init_node("pick_and_place")

    pick_and_place = PickAndPlace(action = "pick", object_name = "blue_duplo")
    try:
        pick_and_place.main()
    except rospy.ROSInterruptException:
        pass
