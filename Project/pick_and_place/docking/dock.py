#!/usr/bin/env python3

"""
Main module for running a docking proceedure.
"""

import rospy

from docking.aruco_detector import ArucoDetectorZed, ArucoDetectorPi
from docking.docking_controller import DockingController


def dock():
    """
    Function running a docking sequence, simply import and run.
    """

    zed_detector = ArucoDetectorZed(param_prefix = "zed")
    pi_detector = ArucoDetectorPi(param_prefix = "pi")
    controller = DockingController()

    rospy.on_shutdown(controller.shutdown)
    rate = rospy.Rate(10)

    try:
        while not rospy.is_shutdown():
            zed_result = zed_detector.detect()
            pi_result = pi_detector.detect()

            controller.update(zed_result, pi_result)

            if controller.is_done():
                rospy.loginfo("Docking controller reports DONE.")
                rospy.loginfo("Stopping main docking loop.")
                break

            rate.sleep()
    except rospy.ROSInterruptException:
        return False
    finally:
        controller.stop()
        rospy.loginfo("ARUCO docking program terminated.")

    return True


if __name__ == "__main__":
    rospy.init_node("aruco_docking")
    dock()
