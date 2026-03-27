"""Hand tracking module using MediaPipe Tasks API (0.10.x+)."""

import os

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)


class HandTracker:
    """Wraps MediaPipe HandLandmarker (Tasks API) to extract hand landmarks."""

    # Landmark indices
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    # Connections for drawing (pairs of landmark indices)
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),        # Index
        (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
        (0, 13), (13, 14), (14, 15), (15, 16), # Ring
        (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
        (5, 9), (9, 13), (13, 17),             # Palm
    ]

    def __init__(self, config: dict):
        mp_cfg = config.get("mediapipe", {})
        model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=mp_cfg.get("max_num_hands", 1),
            min_hand_detection_confidence=mp_cfg.get("min_detection_confidence", 0.7),
            min_tracking_confidence=mp_cfg.get("min_tracking_confidence", 0.6),
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def process(self, frame_rgb: np.ndarray):
        """Process an RGB frame and return HandLandmarkerResult.

        Returns:
            HandLandmarkerResult, or None on failure.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._timestamp_ms += 33  # ~30fps increment
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
        return result

    @staticmethod
    def get_landmarks(results) -> list | None:
        """Extract normalized landmark list from results (first hand found).

        Returns:
            List of (x, y, z) tuples for 21 landmarks, or None.
        """
        if results and results.hand_landmarks:
            hand = results.hand_landmarks[0]
            return [(lm.x, lm.y, lm.z) for lm in hand]
        return None

    @staticmethod
    def get_landmarks_by_hand(results) -> dict:
        """Extract landmarks separated by handedness.

        MediaPipe labels hands from the camera's perspective, but since the
        image is mirrored, "Left" label = user's left hand, "Right" = user's
        right hand.

        Returns:
            dict with 'left' and 'right' keys, each either a list of 21
            (x, y, z) tuples or None.
        """
        hands = {"left": None, "right": None}
        if not results or not results.hand_landmarks:
            return hands
        for i, hand_lms in enumerate(results.hand_landmarks):
            if i < len(results.handedness):
                label = results.handedness[i][0].category_name  # "Left" or "Right"
                key = label.lower()
                if key in hands:
                    hands[key] = [(lm.x, lm.y, lm.z) for lm in hand_lms]
        return hands

    @staticmethod
    def finger_is_extended(landmarks: list, finger: str) -> bool:
        """Check if a finger is extended based on landmark positions."""
        if finger == "thumb":
            tip = landmarks[HandTracker.THUMB_TIP]
            ip = landmarks[HandTracker.THUMB_IP]
            mcp = landmarks[HandTracker.THUMB_MCP]
            return abs(tip[0] - mcp[0]) > abs(ip[0] - mcp[0])
        elif finger == "index":
            return landmarks[HandTracker.INDEX_TIP][1] < landmarks[HandTracker.INDEX_PIP][1]
        elif finger == "middle":
            return landmarks[HandTracker.MIDDLE_TIP][1] < landmarks[HandTracker.MIDDLE_PIP][1]
        elif finger == "ring":
            return landmarks[HandTracker.RING_TIP][1] < landmarks[HandTracker.RING_PIP][1]
        elif finger == "pinky":
            return landmarks[HandTracker.PINKY_TIP][1] < landmarks[HandTracker.PINKY_PIP][1]
        return False

    @staticmethod
    def get_extended_fingers(landmarks: list) -> dict:
        """Return dict of finger name -> bool for all five fingers."""
        return {
            finger: HandTracker.finger_is_extended(landmarks, finger)
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        }

    @staticmethod
    def distance(p1: tuple, p2: tuple) -> float:
        """Euclidean distance between two landmark points (x, y)."""
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

    def release(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
