"""Debug overlay module — draws landmarks, gesture state, and FPS on the camera frame."""

import time

import cv2
import numpy as np

from gesture_recognizer import GestureState
from hand_tracker import HandTracker

# Color scheme (BGR) for gesture states
COLORS = {
    GestureState.IDLE: (128, 128, 128),
    GestureState.CURSOR: (0, 255, 0),
    GestureState.LEFT_CLICK: (0, 200, 255),
    GestureState.RIGHT_CLICK: (255, 0, 150),
    GestureState.DRAGGING: (0, 0, 255),
    GestureState.ZOOMING: (255, 255, 0),
    GestureState.SWIPING: (255, 0, 0),
    GestureState.PAUSED: (0, 165, 255),
    GestureState.DESKTOP_SWITCH: (255, 128, 0),
}

# Per-hand colors (BGR)
HAND_COLORS = {
    "Right": (0, 255, 0),    # Green for right hand (cursor)
    "Left": (0, 200, 255),   # Orange/yellow for left hand (interactions)
}


class DebugOverlay:
    """Renders debug information on the camera frame."""

    def __init__(self, config: dict):
        self.show_landmarks = config.get("debug", {}).get("show_landmarks", True)
        self.show_fps = config.get("debug", {}).get("show_fps", True)
        self._frame_times = []
        self._fps = 0.0

    def draw(
        self,
        frame: np.ndarray,
        results,
        gesture_state: GestureState,
        action: str | None = None,
    ) -> np.ndarray:
        """Draw overlays on the frame."""
        h, w, _ = frame.shape
        color = COLORS.get(gesture_state, (255, 255, 255))

        # Draw hand landmarks with per-hand coloring
        if self.show_landmarks and results and results.hand_landmarks:
            for i, hand in enumerate(results.hand_landmarks):
                # Determine hand label for color
                hand_color = color
                label = None
                if i < len(results.handedness):
                    label = results.handedness[i][0].category_name
                    hand_color = HAND_COLORS.get(label, color)

                landmarks = [(lm.x, lm.y) for lm in hand]
                # Draw connections
                for a, b in HandTracker.HAND_CONNECTIONS:
                    x1, y1 = int(landmarks[a][0] * w), int(landmarks[a][1] * h)
                    x2, y2 = int(landmarks[b][0] * w), int(landmarks[b][1] * h)
                    cv2.line(frame, (x1, y1), (x2, y2), hand_color, 2)
                # Draw landmark points
                for lm in landmarks:
                    cx, cy = int(lm[0] * w), int(lm[1] * h)
                    cv2.circle(frame, (cx, cy), 4, hand_color, -1)

                # Label each hand
                if label:
                    wrist = landmarks[0]
                    role = "CURSOR" if label == "Right" else "INTERACT"
                    cv2.putText(
                        frame, role,
                        (int(wrist[0] * w) - 20, int(wrist[1] * h) + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color, 1, cv2.LINE_AA,
                    )

        # State label
        state_text = gesture_state.name
        if action:
            state_text += f" | {action}"
        cv2.putText(
            frame, state_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA,
        )

        # Status bar at bottom
        bar_h = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), color, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(
            frame, f"State: {gesture_state.name}", (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # FPS counter
        if self.show_fps:
            now = time.time()
            self._frame_times.append(now)
            self._frame_times = self._frame_times[-30:]
            if len(self._frame_times) >= 2:
                dt = self._frame_times[-1] - self._frame_times[0]
                if dt > 0:
                    self._fps = (len(self._frame_times) - 1) / dt
            cv2.putText(
                frame, f"FPS: {self._fps:.0f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
            )

        # Paused overlay
        if gesture_state == GestureState.PAUSED:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            cv2.putText(
                frame, "PAUSED", (w // 2 - 80, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3, cv2.LINE_AA,
            )
            cv2.putText(
                frame, "Open left palm to resume", (w // 2 - 150, h // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA,
            )

        return frame
