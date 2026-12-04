#!/usr/bin/env python3

"""
Simple GUI for controlling the Leo Rover through ThingSpeak.

The GUI reads:
    field 2 - rover status
    field 3 - available navigation points

The GUI writes:
    field 1 - navigation command
"""

import time
import pathlib
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timezone

import requests


class ThingSpeakGUI:
    """Graphical user interface for ThingSpeak rover navigation."""

    CHECK_INTERVAL = 5.0
    WRITE_INTERVAL = 30.0
    READ_RESULTS = 10

    def __init__(self, root):
        """Initialize the GUI and ThingSpeak connection."""
        self.root = root
        self.root.title("Leo Rover Navigation")
        self.root.geometry("600x400")
        self.root.minsize(500, 350)

        self.ts_params = {
            "last_ts_write": 0.0,
            "pending_command":  None,
            "retry_after_id": None,
            "latest_thingspeak_time": None,
            "latest_thingspeak_entry_id": None
        }
        self._load_secrets()
        self._load_last_write_time()

        self.point_dropdown = None

        self.points = []

        self.tk_string_var = {
            "selected_point": tk.StringVar(),
            "status_text": tk.StringVar(value = "Connecting to ThingSpeak..."),
            "connection_text": tk.StringVar(value = "Connecting..."),
            "last_update_text": tk.StringVar(value = "Never")
        }

        self._create_gui()

        self.root.after(0, self.update_from_thingspeak)

    def _load_secrets(self):
        """Load ThingSpeak credentials from secrets.txt."""
        try:
            with open(str(pathlib.Path(__file__).parent.resolve()) + "/secrets.txt", "r", encoding = "utf-8") as infile:
                for line in infile:
                    line = line.strip()
                    if not line or ":" not in line:
                        continue
                    param, value = line.split(":", 1)
                    self.ts_params[param.strip()] = value.strip()

        except OSError as error:
            raise RuntimeError("Could not read secrets.txt.") from error

        required_parameters = ("CHANNEL_ID", "READ_API_KEY", "WRITE_API_KEY")
        missing_parameters = [parameter for parameter in required_parameters if parameter not in self.ts_params]
        if missing_parameters:
            raise ValueError("Missing parameters in secrets.txt: " + ", ".join(missing_parameters))

    def _load_last_write_time(self):
        """Initialize the local write timer from the latest ThingSpeak entry."""
        entries = self.get_recent_entries()
        if not entries:
            return

        latest_entry = entries[-1]
        created_at = latest_entry.get("created_at")
        if not created_at:
            return

        try:
            created_at = created_at.replace("Z", "+00:00")

            thing_speak_time = datetime.fromisoformat(created_at)
            now = datetime.now(timezone.utc)
            elapsed = (now - thing_speak_time).total_seconds()
            if elapsed < self.WRITE_INTERVAL:
                self.ts_params["last_ts_write"] = (time.monotonic() - max(0.0, elapsed))

        except (ValueError, TypeError): # If the timestamp cannot be parsed, keep the default timer.
            pass

    def _create_gui(self):
        """Create the main GUI."""
        self._create_menu()
        self.main_frame = ttk.Frame(self.root, padding = 20)
        self.main_frame.pack(fill = "both", expand = True)
        self._create_navigation_page()

    def _create_menu(self):
        """Create navigation labels for the application pages."""
        page_bar = ttk.Frame(self.root)
        page_bar.pack(fill = "x", padx = 10, pady = 10)

        navigation_label = ttk.Label(page_bar, text = "Navigation", cursor = "hand2")
        navigation_label.pack(side = "left", padx = (0, 20))
        navigation_label.bind("<Button-1>", lambda _: self.show_navigation_page())

        help_label = ttk.Label(page_bar, text = "Help", cursor = "hand2")
        help_label.pack(side = "left")
        help_label.bind("<Button-1>", lambda _: self._create_help_page())

    def _clear_main_frame(self):
        """Remove all widgets from the main frame."""
        for widget in self.main_frame.winfo_children():
            widget.destroy()
        self.point_dropdown = None

    def _create_navigation_page(self):
        """Create the navigation control page."""
        self._clear_main_frame()

        ttk.Label(self.main_frame, text = "Leo Rover Navigation", font = ("TkDefaultFont", 18, "bold")).pack(pady = (0, 20))
        ttk.Label(self.main_frame, text = "Select navigation point:").pack(anchor = "w")

        self.point_dropdown = ttk.Combobox(self.main_frame, textvariable = self.tk_string_var["selected_point"], state = "readonly", width=30)
        self.point_dropdown.pack(fill = "x", pady = (5, 15))

        ttk.Button(self.main_frame, text = "Send navigation command", command = self.send_navigation_command).pack(fill = "x", pady = (0, 25))
        ttk.Label(self.main_frame, text = "Rover status:", font = ("TkDefaultFont", 10, "bold")).pack(anchor = "w")
        ttk.Label(self.main_frame, textvariable = self.tk_string_var["status_text"]).pack(anchor = "w", pady = (5, 20))

    def _create_help_page(self):
        """Create the help page."""
        self._clear_main_frame()

        ttk.Label(self.main_frame, text = "Help", font = ("TkDefaultFont", 18, "bold")).pack(pady = (0, 20))

        with open(str(pathlib.Path(__file__).parent.resolve()) + "/helptext.txt", "r", encoding = "utf-8") as infile:
            help_text = infile.read()

        help_label = ttk.Label(self.main_frame, text = help_text, justify = "left", wraplength = 520)
        help_label.pack(fill = "both", expand = True, anchor = "nw")

    def show_navigation_page(self):
        """Show the navigation page."""
        self._create_navigation_page()
        self._update_point_dropdown(self.points)

    def _can_write_to_thingspeak(self):
        """Return True when the minimum write interval has passed."""
        current_time = time.monotonic()
        return current_time - self.ts_params["last_ts_write"] >= self.WRITE_INTERVAL

    def get_remaining_write_time(self):
        """Return the number of seconds until the next allowed write."""
        elapsed = time.monotonic() - self.ts_params["last_ts_write"]
        return max(0.0, self.WRITE_INTERVAL - elapsed)

    def _update_write_timer_from_timestamp(self, entry):
        """Update the local write timer from the latest ThingSpeak entry."""
        entry_id = entry.get("entry_id")
        created_at = entry.get("created_at")
        if not entry_id or not created_at:
            return
        if entry_id == self.ts_params["latest_thingspeak_entry_id"]:
            return

        try:
            created_at = created_at.replace("Z", "+00:00")

            thing_speak_time = datetime.fromisoformat(created_at)
            now = datetime.now(timezone.utc)
            elapsed = (now - thing_speak_time).total_seconds()
            if elapsed < 0:
                return
            self.ts_params["last_ts_write"] = time.monotonic() - elapsed
            self.ts_params["latest_thingspeak_entry_id"] = entry_id
        except (ValueError, TypeError):
            pass

    def get_recent_entries(self):
        """Read recent entries from ThingSpeak."""
        url = ("https://api.thingspeak.com/channels/" + self.ts_params["CHANNEL_ID"] + "/feeds.json")
        params = {"api_key": self.ts_params["READ_API_KEY"], "results": self.READ_RESULTS}

        try:
            response = requests.get(url, params = params, timeout = 10)
            response.raise_for_status()

            data = response.json()
            entries = data.get("feeds", [])

            if entries:
                latest_entry = entries[-1]
                self._update_write_timer_from_timestamp(latest_entry)

            return entries
        except requests.RequestException as error:
            self.tk_string_var["connection_text"].set("Connection error: " + str(error))
            return []
        except ValueError:
            self.tk_string_var["connection_text"].set("ThingSpeak returned invalid JSON.")
            return []

    def get_latest_information(self):
        """Extract the latest status and available points."""
        entries = self.get_recent_entries()

        if not entries:
            return None, []

        latest_status = None
        latest_points = []

        for entry in reversed(entries):
            status = entry.get("field2")

            if status and latest_status is None:
                latest_status = status.strip()

            points = entry.get("field3")

            if points:
                latest_points = [point.strip() for point in points.split(",") if point.strip()]
            if latest_status is not None and latest_points:
                break

        return latest_status, latest_points

    def _update_point_dropdown(self, points):
        """Update the navigation point drop-down menu."""
        if self.point_dropdown is None:
            return

        self.point_dropdown["values"] = points
        if points:
            if self.tk_string_var["selected_point"].get() not in points:
                self.tk_string_var["selected_point"].set(points[0])
        else:
            self.tk_string_var["selected_point"].set("")

    def update_from_thingspeak(self):
        """Read status and navigation points from ThingSpeak."""
        status, points = self.get_latest_information()

        if status is not None:
            self.tk_string_var["status_text"].set(status)

        if points:
            self.points = points
            self._update_point_dropdown(points)

        if self.ts_params["pending_command"] is None:
            self.tk_string_var["connection_text"].set("Connected to ThingSpeak")
        self.tk_string_var["last_update_text"].set("Last update: " + time.strftime("%H:%M:%S"))

        self.root.after(int(self.CHECK_INTERVAL * 1000), self.update_from_thingspeak)

    def _start_command_countdown(self):
        """Start or continue the countdown before retrying the command."""
        if self.ts_params["pending_command"] is None:
            return

        remaining = int(self.get_remaining_write_time() + 0.5)
        if remaining <= 0:
            self._send_command_to_thingspeak()
            return

        self.tk_string_var["connection_text"].set(f"ThingSpeak busy. Retrying in {remaining} seconds...")
        self.ts_params["retry_after_id"] = self.root.after(1000, self._countdown_command_retry)

    def _countdown_command_retry(self):
        """Update the retry countdown and retry when ready."""
        if self.ts_params["pending_command"] is None:
            self.ts_params["retry_after_id"] = None
            return

        remaining = int(self.get_remaining_write_time() + 0.5)
        if remaining <= 0:
            self.ts_params["retry_after_id"] = None
            self._send_command_to_thingspeak()
            return

        self.tk_string_var["connection_text"].set(f"ThingSpeak busy. Retrying in {remaining} seconds...")
        self.ts_params["retry_after_id"] = self.root.after(1000, self._countdown_command_retry)

    def _send_command_to_thingspeak(self):
        """Send the pending command to ThingSpeak."""
        if self.ts_params["pending_command"] is None:
            return

        command = self.ts_params["pending_command"]

        url = "https://api.thingspeak.com/update"
        params = {"api_key": self.ts_params["WRITE_API_KEY"], "field1": command}

        try:
            response = requests.get(url, params = params, timeout = 10)
            response.raise_for_status()

            result = response.text.strip()

            if result == "0":
                # ThingSpeak rejected the write. Try again later
                self.tk_string_var["connection_text"].set("ThingSpeak busy. Waiting before retry...")
                self.ts_params["last_ts_write"] = time.monotonic()
                self._start_command_countdown()
                return

            # ThingSpeak accepted the command.
            self.ts_params["last_ts_write"] = time.monotonic()
            self.ts_params["pending_command"] = None

            self.tk_string_var["connection_text"].set(f"Command sent: {command}")

        except requests.RequestException as error:
            self.ts_params["pending_command"] = None
            messagebox.showerror("Connection error", "Could not send command to ThingSpeak:\n\n" + str(error))

    def send_navigation_command(self):
        """Send the selected navigation point to ThingSpeak."""
        point = self.tk_string_var["selected_point"].get().strip()

        if not point:
            messagebox.showwarning("No point selected", "Please select a navigation point.")
            return

        if self.ts_params["pending_command"] is not None:
            messagebox.showwarning("Command pending", "A navigation command is already waiting to be sent.")
            return

        self.ts_params["pending_command"] = f"GO {point}"

        if not self._can_write_to_thingspeak():
            self._start_command_countdown()
            return

        self._send_command_to_thingspeak()

    def run(self):
        """Start the GUI."""
        self.root.mainloop()


if __name__ == "__main__":
    gui_root = tk.Tk()

    try:
        app = ThingSpeakGUI(gui_root)
        app.run()
    except (RuntimeError, ValueError) as error:
        messagebox.showerror("Startup error", str(error))
        gui_root.destroy()
