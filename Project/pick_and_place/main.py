#!/usr/bin/env python3

"""
Navigation control for a Leo Rover.

Commands are read from ThingSpeak field 1.
Rover status is written to field 2.
Available navigation points are written to field 3.

ThingSpeak writer runs as a background thread.
Only the latest pending status is kept.
Failed writes are retried automatically after 30 sec.
"""

import sys
import time
import pathlib
import threading

import actionlib
import requests
import rospy

from move_base_msgs.msg import MoveBaseAction
from std_msgs.msg import Bool

from navigation import send_goal, reverse
from run_pick_and_place import PickAndPlace
from docking.dock import dock


class LeoNavigation:
    """Handle ThingSpeak communication and rover navigation."""

    CHECK_INTERVAL = 5.0
    WRITE_INTERVAL = 30.0
    READ_RESULTS = 20

    # Points are (x, y, yaw)
    POINTS = {
        "POINT1": (-0.097, -0.277, 0.778),
        "POINT2": (0.090, 1.171, 1.690),
        "TRIM1": (-5.12, 0.93, 3.50),
        "TRIM2": (-1.57, 1.78, 0.12),
    }

    POINTHOME = (-0.111, -0.289, 0.802)
    TRIMHOME = (-1.9, 3.36, -1.00)
    POINTS_LIST = ", ".join(POINTS.keys())

    HUMAN_DETECTION_PUB = rospy.Publisher("/safety/human_detection_enabled", Bool, queue_size = 1, latch = True)

    def __init__(self, object_name):
        """Initialize the navigation controller."""

        self.home = None

        self.picker = PickAndPlace(action = "pick", object_name = object_name)
        self.placer = PickAndPlace(action = "place", object_name = object_name)

        self.ts_params = {
            "pending update": None,
            "last write": 0.0,
            "last command entry id": None,
            "write lock": threading.Lock(),
            "stop event": threading.Event(),
            "writer thread": threading.Thread(target = self._thingspeak_writer, name = "thingspeak-writer", daemon = True)
        }

        self._load_secrets()

        self.ts_params["writer thread"].start()

    def _load_secrets(self):
        """Load ThingSpeak credentials from secrets.txt."""

        secrets_path = pathlib.Path(__file__).parent.resolve() / "secrets.txt"
        try:
            with open(secrets_path, "r", encoding="utf-8") as infile:
                for line in infile:
                    line = line.strip()
                    if not line or ":" not in line:
                        continue

                    param, value = line.split(":", 1)
                    self.ts_params[param.strip()] = value.strip()
        except OSError as error:
            raise RuntimeError("Could not read secrets.txt.") from error

        required_parameters = ("CHANNEL_ID", "READ_API_KEY", "WRITE_API_KEY",)
        missing_parameters = [parameter for parameter in required_parameters if parameter not in self.ts_params]
        if missing_parameters:
            raise ValueError("Missing parameters in secrets.txt: " + ", ".join(missing_parameters))

    def _write_to_thingspeak(self, status=None, points=None):
        """
        Queue the latest ThingSpeak update without blocking navigation.

        A new update replaces any pending update. Existing field values
        are retained when a new update changes only one field.
        """

        if status is None and points is None:
            return False

        with self.ts_params["write lock"]:
            if self.ts_params["pending update"] is not None:
                params = self.ts_params["pending update"].copy()
            else:
                params = {"api_key": self.ts_params["WRITE_API_KEY"]}

            if status is not None:
                params["field2"] = status

            if points is not None:
                params["field3"] = points

            self.ts_params["pending update"] = params

        rospy.logdebug("ThingSpeak update queued: status=%s, points=%s", status, points)
        return True

    def _thingspeak_writer(self):
        """
        Send ThingSpeak updates in the background.

        Failed writes are retried. While waiting, newer updates can
        replace the pending update without blocking the main program.
        """

        url = "https://api.thingspeak.com/update"

        while not self.ts_params["stop event"].is_set() and not rospy.is_shutdown():

            # Wait until there is an update to send.
            with self.ts_params["write lock"]:
                has_pending_update = self.ts_params["pending update"] is not None

            if not has_pending_update:
                self.ts_params["stop event"].wait(0.5)
                continue

            # Respect the minimum interval between successful writes.
            elapsed = time.monotonic() - self.ts_params["last write"]
            wait_time = self.WRITE_INTERVAL - elapsed

            if wait_time > 0:
                if self.ts_params["stop event"].wait(wait_time):
                    break
                continue

            # Take a snapshot of the latest update.
            with self.ts_params["write lock"]:
                if self.ts_params["pending update"] is None:
                    continue

                params = self.ts_params["pending update"].copy()

            try:
                response = requests.get(url, params = params, timeout = 10)
                response.raise_for_status()

                result = response.text.strip()

                if result == "0":
                    rospy.logwarn("ThingSpeak rejected the update. Retrying in %.0f seconds.", self.WRITE_INTERVAL)
                else:
                    self.ts_params["last write"] = time.monotonic()
                    rospy.loginfo("ThingSpeak update successful. Entry ID: %s", result)

                    # Clear the pending update only if no newer update has replaced it while the HTTP request was running.
                    with self.ts_params["write lock"]:
                        if self.ts_params["pending update"] == params:
                            self.ts_params["pending update"] = None

                    continue
            except requests.RequestException as error:
                rospy.logwarn("Could not update ThingSpeak: %s. Retrying in %.0f seconds.", error, self.WRITE_INTERVAL)

            # Wait before retrying. New status updates may replace the pending update during this wait.
            if self.ts_params["stop event"].wait(self.WRITE_INTERVAL):
                break

    def get_recent_entries(self):
        """Read the most recent ThingSpeak entries."""

        url = f"https://api.thingspeak.com/channels/{self.ts_params["CHANNEL_ID"]}/feeds.json"

        params = {"api_key": self.ts_params["READ_API_KEY"], "results": self.READ_RESULTS}

        try:
            response = requests.get(url, params = params, timeout = 10)
            response.raise_for_status()

            data = response.json()
            return data.get("feeds", [])
        except requests.RequestException as error:
            rospy.logwarn("Could not read ThingSpeak: %s", error)
            return []
        except ValueError:
            rospy.logwarn("ThingSpeak returned invalid JSON.")
            return []

    def find_new_command(self):
        """
        Find the newest ThingSpeak field 1 entry containing a command.

        Returns:
            (entry_id, command)
        """

        entries = self.get_recent_entries()

        newest_command_id = None
        newest_command = None

        for entry in entries:
            try:
                entry_id = int(entry["entry_id"])
            except (KeyError, ValueError, TypeError):
                continue

            if self.ts_params["last command entry id"] is not None  and entry_id <= self.ts_params["last command entry id"]:
                continue

            command = entry.get("field1")
            if command is None:
                continue
            command = command.strip()
            if not command:
                continue
            if newest_command_id is None or entry_id > newest_command_id:
                newest_command_id = entry_id
                newest_command = command

        return newest_command_id, newest_command

    def _get_latest_command_entry(self):
        """
        Find the newest existing command entry.

        This prevents an old command from being executed after restart.
        """

        entries = self.get_recent_entries()
        newest_id = None

        for entry in entries:
            command = entry.get("field1")
            if command is None or not command.strip():
                continue

            try:
                entry_id = int(entry["entry_id"])
            except (KeyError, ValueError, TypeError):
                continue

            if newest_id is None or entry_id > newest_id:
                newest_id = entry_id

        self.ts_params["last command entry id"] = newest_id

    def set_human_detection(self, enabled):
        """Enable or disable human detection."""

        self.HUMAN_DETECTION_PUB.publish(Bool(data = enabled))
        rospy.sleep(0.1)

    def stop_navigation(self):
        """
        Cancel all active navigation goals.
        This command has not been tested, and the delay in ThingSpeak updates without paying makes it unsusable within any resonable timeframe
        anyways.
        """

        rospy.logwarn("STOP command received!")

        client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
        if client.wait_for_server(rospy.Duration(2.0)):
            client.cancel_all_goals()
            rospy.loginfo("Navigation goal cancelled.")
            self._write_to_thingspeak(status = "Idle")
        else:
            rospy.logwarn("Could not connect to move_base.")

    def navigate_to_point(self, point_name):
        """Navigate to a named point using navigation.send_goal()."""

        self._write_to_thingspeak(status = f"Going to {point_name}")

        if point_name == "home":
            x, y, yaw = self.home
            rospy.loginfo("Going to Home")
        else:
            x, y, yaw = self.POINTS[point_name]
            rospy.loginfo("Going to %s: x = %.2f, y = %.2f, yaw = %.1f", point_name, x, y, yaw)

        success = send_goal(x = x, y = y, yaw = yaw)
        if success:
            rospy.loginfo("Successfully reached %s.", point_name)
            if point_name == "home":
                self._write_to_thingspeak(status="Idle")
        else:
            rospy.logwarn("Could not reach %s.", point_name)
            self._write_to_thingspeak(status = "Movement failed")

        return success

    def process_command(self, command):
        """Process one command received from ThingSpeak."""

        command = command.strip().upper()
        rospy.loginfo("Processing command: %s", command)
        if command == "STOP":
            self.stop_navigation()
            return

        parts = command.split()
        if len(parts) != 2:
            rospy.logwarn("Invalid command: %s", command)
            self._write_to_thingspeak(status = "Invalid command")
            return

        action = parts[0]
        point_name = parts[1]
        if action != "GO":
            rospy.logwarn("Unknown action: %s", action)
            self._write_to_thingspeak(status = "Invalid command")
            return

        if point_name not in self.POINTS:
            rospy.logwarn("Unknown point: %s", point_name)
            self._write_to_thingspeak(status = "Unknown point")
            return

        other_point_name = None
        if point_name in ["POINT1", "POINT2"]:
            points = ["POINT1", "POINT2"]
            self.home = self.POINTHOME
            other_point_name = points[points.index(point_name) - 1]
        elif point_name in ["TRIM1", "TRIM2"]:
            points = ["TRIM1", "TRIM2"]
            self.home = self.TRIMHOME
            other_point_name = points[points.index(point_name) - 1]

        try:
            self.set_human_detection(True)
            success = self.navigate_to_point(point_name)

            self._write_to_thingspeak(status="Docking")
            success = dock()

            self.set_human_detection(False)
            self._write_to_thingspeak(status="Picking")
            success = False
            while not success:
                success = self.picker.main()
            self.set_human_detection(True)

            reverse()
            success = self.navigate_to_point(other_point_name)

            self._write_to_thingspeak(status="Docking")
            success = dock()

            self.set_human_detection(False)
            self._write_to_thingspeak(status="Placing")
            success = False
            while not success:
                success = self.placer.main()
            self.set_human_detection(True)

            reverse()
            success = self.navigate_to_point("home")
            self.set_human_detection(False)
        except KeyboardInterrupt:
            sys.exit()

    def run(self):
        """Run the main navigation loop, resding istructions from ThingSpeak."""

        rospy.loginfo("Leo Rover Navigation")
        rospy.loginfo("Available navigation points:")

        for name, point in self.POINTS.items():
            rospy.loginfo("  %s -> X %.2f / Y %.2f / Yaw %.1f", name, point[0], point[1], point[2])

        # Queue initial status and available points.
        self._write_to_thingspeak(status = "Idle", points = self.POINTS_LIST)

        # Ignore commands that existed before program startup.
        self._get_latest_command_entry()

        while not rospy.is_shutdown():
            entry_id, command = self.find_new_command()
            if command is not None:
                rospy.loginfo("New command found: %s", command)
                self.ts_params["last command entry id"] = entry_id
                self.process_command(command)

            rospy.sleep(self.CHECK_INTERVAL)


if __name__ == "__main__":
    try:
        rospy.init_node("leo_thingspeak_navigation")

        OBJECT_NAME = "aruco_duplo" # blue_duplo

        navigation = LeoNavigation(OBJECT_NAME)
        navigation.run()

    except rospy.ROSInterruptException:
        pass
