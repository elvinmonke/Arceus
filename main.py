#!/usr/bin/env python3.11
"""Main entry point — ties together hand tracking, gesture recognition, action execution, and debug overlay.

On macOS, both tkinter and cv2.imshow need the main thread.
Solution: render the camera feed inside the tkinter window via PIL.
Camera capture + processing runs in a background thread.
"""

import signal
import sys
import threading
import time

import cv2
import numpy as np
import pyautogui
import yaml

from hand_tracker import HandTracker
from gesture_recognizer import GestureRecognizer
from action_executor import ActionExecutor
from debug_overlay import DebugOverlay
from control_panel import ControlPanel


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[WARN] Config file '{path}' not found, using defaults.")
        return {}


# ── Shared state between threads ────────────────────────────────────
_running = True
_lock = threading.Lock()
_latest_status = {"state": "IDLE", "action": None, "fps": 0.0}
_latest_frame = None  # BGR numpy array, set by camera thread


def camera_loop(config: dict, panel: "ControlPanel"):
    """Camera capture + gesture processing loop (runs in background thread)."""
    global _running, _latest_frame

    cam_cfg = config.get("camera", {})
    debug_cfg = config.get("debug", {})

    # Initialize camera
    cap = cv2.VideoCapture(cam_cfg.get("index", 0))
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check that a webcam is connected.")
        _running = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 640))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 480))
    cap.set(cv2.CAP_PROP_FPS, cam_cfg.get("target_fps", 60))

    # Initialize modules
    tracker = HandTracker(config)
    recognizer = GestureRecognizer(config)
    executor = ActionExecutor(config)
    overlay = DebugOverlay(config) if debug_cfg.get("show_overlay", True) else None

    frame_times = []

    print("[INFO] Hand Tracker started (two-hand mode).")
    print("[INFO] Right hand = cursor movement | Left hand = interactions.")
    print("[INFO] Show open left palm (all 5 fingers) to pause/resume.")

    try:
        while _running:
            ret, frame = cap.read()
            if not ret:
                continue

            # Convert BGR -> RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Hand tracking
            results = tracker.process(rgb)
            hands = tracker.get_landmarks_by_hand(results)

            # Gesture recognition (right hand = cursor, left hand = interactions)
            action_result = recognizer.update(hands["right"], hands["left"])

            # If cursor is over the control panel, only allow cursor movement
            cur_pos = pyautogui.position()
            over_panel = panel.cursor_is_over_panel(cur_pos[0], cur_pos[1])
            if over_panel:
                # Still allow cursor movement so the user can move away from the panel
                if action_result.get("action") == "move":
                    executor.execute(action_result)
            else:
                executor.execute(action_result)

            # FPS calculation
            frame_times.append(time.time())
            frame_times[:] = frame_times[-30:]
            fps = 0.0
            if len(frame_times) >= 2:
                dt = frame_times[-1] - frame_times[0]
                if dt > 0:
                    fps = (len(frame_times) - 1) / dt

            state = action_result["state"]
            action = action_result.get("action")

            # Draw overlay onto the frame
            if overlay:
                frame = overlay.draw(frame, results, state, action)

            # Share frame + status with the UI thread
            with _lock:
                _latest_status["state"] = state.name
                _latest_status["action"] = action
                _latest_status["fps"] = fps
                _latest_frame = frame  # BGR with overlays drawn

            # Re-read live config changes from the control panel
            executor.sensitivity = config.get("screen", {}).get("sensitivity", 1800)

            if debug_cfg.get("log_gestures", True) and action:
                print(f"  [{state.name}] {action}", end="\r")

    finally:
        print("\n[INFO] Shutting down camera...")
        executor.release()
        tracker.release()
        cap.release()


def main():
    global _running

    config = load_config()

    # Handle Ctrl+C
    def handle_signal(sig, frame):
        global _running
        _running = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Create panel first (but don't start mainloop yet)
    panel = ControlPanel(config)

    # Start camera loop in background thread, passing panel for exclusion zone
    cam_thread = threading.Thread(target=camera_loop, args=(config, panel), daemon=True)
    cam_thread.start()

    # Give camera a moment to initialize
    time.sleep(0.5)

    if not _running:
        print("[ERROR] Camera failed to start.")
        sys.exit(1)

    def poll_status():
        """Periodically pull status + frame from the camera thread."""
        if not _running:
            panel.destroy()
            return

        # Update window bounds for cursor exclusion
        panel.update_window_bounds()

        with _lock:
            panel.update_status(
                _latest_status["state"],
                _latest_status["action"],
                _latest_status["fps"],
            )
            frame = _latest_frame

        # Update the camera feed in the panel
        if frame is not None:
            panel.update_camera_frame(frame)

        # Schedule next poll (~30fps)
        if panel._root:
            try:
                panel._root.after(33, poll_status)
            except Exception:
                pass

    # Start the panel — this blocks on mainloop
    panel.start_on_main_thread(poll_callback=poll_status)

    # If we get here, the panel was closed
    _running = False
    cam_thread.join(timeout=3)
    print("[INFO] Goodbye.")


if __name__ == "__main__":
    main()
