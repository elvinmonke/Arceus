"""Gesture recognition with finite state machine.

Two-hand mode:
  - Right hand: cursor movement only (index finger tracking)
  - Left hand: all interactions (clicks, drag, right-click, zoom, swipe, pause, desktop switch)
  - During drag, cursor movement comes from the right hand.
"""

import time
from enum import Enum, auto

from hand_tracker import HandTracker


class GestureState(Enum):
    IDLE = auto()
    CURSOR = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    DRAGGING = auto()
    ZOOMING = auto()
    SWIPING = auto()
    SCROLLING = auto()
    PAUSED = auto()
    DESKTOP_SWITCH = auto()


class GestureRecognizer:
    """Finite state machine for recognizing hand gestures from landmarks.

    Right hand controls cursor movement. Left hand controls interactions.
    """

    def __init__(self, config: dict):
        self.config = config
        self.gesture_cfg = config.get("gestures", {})
        self.state = GestureState.IDLE

        # Timing
        self._last_right_click_time = 0.0
        self._pinch_start_time = 0.0
        self._drag_active = False

        # Click-on-release tracking
        self._tap_count = 0
        self._last_tap_time = 0.0
        self._pinch_was_active = False

        # Zoom tracking
        self._prev_pinch_distance = None

        # Swipe tracking
        self._swipe_positions = []
        self._swipe_fired = False

        # Trackpad-style relative cursor (right hand)
        self._prev_raw_x = None
        self._prev_raw_y = None
        self._prev_cursor_time = 0.0
        self._delta_smooth_x = 0.0
        self._delta_smooth_y = 0.0

        # Pause toggle
        self._pause_released = True

        # Desktop switch tracking (open palm wave)
        self._palm_positions = []
        self._desktop_switch_fired = False
        self._desktop_switch_cooldown_until = 0.0
        self._palm_last_seen = 0.0  # timestamp when palm was last detected

        # Scroll tracking (left hand index-only pointing)
        self._scroll_prev_y = None
        self._scroll_accum = 0.0

        # Hysteresis and grace period for pinch detection
        self._left_pinch_active = False
        self._left_pinch_last_seen = 0.0
        self._right_pinch_active = False
        self._right_pinch_last_seen = 0.0
        # Release requires distance > enter_threshold * this factor
        self._pinch_release_factor = 1.5
        # Brief dropout tolerance (seconds) — prevents single-frame jitter
        self._pinch_grace_period = 0.06

    def update(self, right_landmarks: list | None, left_landmarks: list | None,
               now: float = None) -> dict:
        """Process landmarks from both hands and return action dict.

        Args:
            right_landmarks: 21 (x, y, z) tuples for right hand (cursor), or None.
            left_landmarks: 21 (x, y, z) tuples for left hand (interactions), or None.
            now: Current timestamp (default: time.time()).

        Returns:
            dict with keys:
                'state': GestureState
                'action': str or None
                'cursor': (dx, dy) normalized delta or None
                'zoom_delta': float or None
                'swipe_direction': str or None
        """
        if now is None:
            now = time.time()

        result = {
            "state": self.state,
            "action": None,
            "cursor": None,
            "zoom_delta": None,
            "swipe_direction": None,
        }

        # --- Handle no hands at all ---
        if right_landmarks is None and left_landmarks is None:
            if self.state == GestureState.DRAGGING:
                result["action"] = "drag_end"
            if self.state != GestureState.PAUSED:
                self.state = GestureState.IDLE
            self._reset_transients()
            self._reset_cursor()
            result["state"] = self.state
            return result

        # --- Right hand lost while dragging → end drag ---
        if right_landmarks is None and self.state == GestureState.DRAGGING:
            self.state = GestureState.IDLE
            self._drag_active = False
            self._pinch_start_time = 0.0
            self._prev_pinch_distance = None
            result["action"] = "drag_end"
            self._reset_cursor()
            result["state"] = self.state
            return result

        # --- Left hand lost → reset interaction transients ---
        if left_landmarks is None:
            if self.state == GestureState.DRAGGING:
                result["action"] = "drag_end"
                self._drag_active = False
            self._reset_interaction_transients()
            if self.state != GestureState.PAUSED:
                self.state = GestureState.IDLE

        # --- Process left hand interactions ---
        if left_landmarks is not None:
            interaction = self._process_left_hand(left_landmarks, now, result)
            if interaction is not None:
                # Left hand produced an action — attach cursor from right hand if moving
                if interaction.get("action") in ("drag_move", "drag_start"):
                    if right_landmarks is not None:
                        index_tip = right_landmarks[HandTracker.INDEX_TIP]
                        interaction["cursor"] = self._smooth_cursor(index_tip)
                    else:
                        interaction["cursor"] = (0.0, 0.0)
                return interaction

        # --- Process right hand cursor (only if not paused) ---
        if self.state == GestureState.PAUSED:
            result["state"] = self.state
            return result

        if right_landmarks is not None:
            if self.gesture_cfg.get("cursor", {}).get("enabled", True):
                index_tip = right_landmarks[HandTracker.INDEX_TIP]
                self.state = GestureState.CURSOR
                result["state"] = self.state
                result["action"] = "move"
                result["cursor"] = self._smooth_cursor(index_tip)
                return result
        else:
            self._reset_cursor()

        # Nothing matched
        if self.state not in (GestureState.PAUSED,):
            self.state = GestureState.IDLE
        result["state"] = self.state
        return result

    # ── Left hand interaction processing ─────────────────────────────

    def _process_left_hand(self, landmarks, now, result):
        """Process gestures from the left hand (interactions only).

        Returns a result dict if an interaction was detected, or None to
        fall through to cursor processing.
        """
        fingers = HandTracker.get_extended_fingers(landmarks)
        thumb_tip = landmarks[HandTracker.THUMB_TIP]
        index_tip = landmarks[HandTracker.INDEX_TIP]
        middle_tip = landmarks[HandTracker.MIDDLE_TIP]
        wrist = landmarks[HandTracker.WRIST]

        thumb_index_dist = HandTracker.distance(thumb_tip, index_tip)
        thumb_middle_dist = HandTracker.distance(thumb_tip, middle_tip)

        # --- Check for open palm (4+ fingers extended to tolerate thumb flicker) ---
        extended_count = sum(fingers.values())
        palm_open = extended_count >= 4

        if palm_open:
            self._palm_last_seen = now
            palm_result = self._handle_open_palm(landmarks, wrist, now, result)
            if palm_result is not None:
                return palm_result
            # Palm is open but no action yet — fall through to allow cursor
            return None
        else:
            # Grace period: don't nuke palm tracking for brief flickers (e.g. thumb)
            palm_grace = 0.15  # seconds
            if now - self._palm_last_seen > palm_grace:
                self._palm_positions = []
                self._desktop_switch_fired = False
                self._pause_released = True

        if self.state == GestureState.PAUSED:
            return {
                "state": self.state,
                "action": None,
                "cursor": None,
                "zoom_delta": None,
                "swipe_direction": None,
            }

        # --- Thresholds with hysteresis ---
        right_click_thresh = self.gesture_cfg.get("right_click", {}).get("pinch_threshold", 0.07)
        drag_thresh = self.gesture_cfg.get("drag", {}).get("pinch_threshold", 0.07)
        zoom_thresh = self.gesture_cfg.get("zoom", {}).get("pinch_threshold", 0.08)

        # Hysteresis: once a pinch is active, use a wider threshold to release
        release_factor = self._pinch_release_factor
        grace = self._pinch_grace_period

        # Left pinch (thumb-index) with hysteresis + grace period
        if self._left_pinch_active:
            if thumb_index_dist < drag_thresh * release_factor:
                thumb_index_pinching = True
                self._left_pinch_last_seen = now
            elif now - self._left_pinch_last_seen < grace:
                thumb_index_pinching = True  # grace period — tolerate brief dropout
            else:
                thumb_index_pinching = False
                self._left_pinch_active = False
        else:
            if thumb_index_dist < drag_thresh:
                thumb_index_pinching = True
                self._left_pinch_active = True
                self._left_pinch_last_seen = now
            else:
                thumb_index_pinching = False

        # Right pinch (thumb-middle) with hysteresis + grace period
        if self._right_pinch_active:
            if thumb_middle_dist < right_click_thresh * release_factor:
                thumb_middle_pinching = True
                self._right_pinch_last_seen = now
            elif now - self._right_pinch_last_seen < grace:
                thumb_middle_pinching = True
            else:
                thumb_middle_pinching = False
                self._right_pinch_active = False
        else:
            if thumb_middle_dist < right_click_thresh:
                thumb_middle_pinching = True
                self._right_pinch_active = True
                self._right_pinch_last_seen = now
            else:
                thumb_middle_pinching = False

        # Scroll: only index extended, others folded (pointing gesture)
        index_only = (
            fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
            and not fingers["thumb"]
        )

        # Swipe: index + middle extended, others folded
        index_middle_only = (
            fingers["index"]
            and fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        )

        # --- Ongoing scroll state ---
        if self.state == GestureState.SCROLLING:
            if index_only:
                return self._handle_scroll(landmarks, now)
            else:
                self._scroll_prev_y = None
                self._scroll_accum = 0.0
                self.state = GestureState.IDLE

        # --- Ongoing drag state ---
        if self.state == GestureState.DRAGGING:
            return self._handle_dragging_left(
                landmarks, thumb_index_dist, drag_thresh, now
            )

        # --- Ongoing zoom state ---
        if self.state == GestureState.ZOOMING:
            return self._handle_zooming(
                landmarks, thumb_index_dist, zoom_thresh, now
            )

        # --- Scroll gesture (index finger only) ---
        if index_only and self.gesture_cfg.get("scroll", {}).get("enabled", True):
            return self._handle_scroll(landmarks, now)

        # Reset scroll tracking when not in scroll pose
        self._scroll_prev_y = None
        self._scroll_accum = 0.0

        # --- Swipe gesture ---
        if index_middle_only and self.gesture_cfg.get("swipe", {}).get("enabled", True):
            return self._handle_swipe(landmarks, now)

        # Reset swipe tracking when not in swipe pose
        self._swipe_positions = []
        self._swipe_fired = False

        # --- Pinch gestures (click, drag, zoom) ---
        if thumb_index_pinching:
            self._pinch_was_active = True
            return self._handle_thumb_index_pinch(
                landmarks, thumb_index_dist, now
            )

        # --- Right click (middle finger tap to thumb) ---
        if thumb_middle_pinching and self.gesture_cfg.get("right_click", {}).get("enabled", True):
            cooldown = self.gesture_cfg.get("right_click", {}).get("cooldown", 0.3)
            if now - self._last_right_click_time > cooldown:
                self._last_right_click_time = now
                self.state = GestureState.RIGHT_CLICK
                return {
                    "state": self.state,
                    "action": "right_click",
                    "cursor": None,
                    "zoom_delta": None,
                    "swipe_direction": None,
                }
            self.state = GestureState.RIGHT_CLICK
            return None  # in cooldown, fall through

        # --- Pinch just released ---
        if self._pinch_was_active:
            self._pinch_was_active = False
            release_result = self._handle_pinch_release(now)
            if release_result is not None:
                return release_result

        # Reset pinch timing when not pinching
        self._pinch_start_time = 0.0
        self._prev_pinch_distance = None

        # Clear tap count if too much time has passed
        double_click_window = self.gesture_cfg.get("left_click", {}).get(
            "double_click_window", 0.4
        )
        if self._tap_count > 0 and now - self._last_tap_time > double_click_window:
            self._tap_count = 0

        return None  # No interaction — let cursor processing happen

    def _handle_open_palm(self, landmarks, wrist, now, result):
        """Handle open palm for pause toggle and desktop switch."""
        # Use palm center (average of wrist + middle MCP) for better motion tracking
        middle_mcp = landmarks[HandTracker.MIDDLE_MCP]
        palm_x = (wrist[0] + middle_mcp[0]) / 2
        self._palm_positions.append((palm_x, now))
        wave_window = self.gesture_cfg.get("desktop_switch", {}).get("time_window", 0.4)
        self._palm_positions = [
            p for p in self._palm_positions if now - p[1] < wave_window
        ]

        # Check for desktop switch wave
        ds_enabled = self.gesture_cfg.get("desktop_switch", {}).get("enabled", True)
        if ds_enabled and not self._desktop_switch_fired and now > self._desktop_switch_cooldown_until:
            if len(self._palm_positions) >= 2:
                first = self._palm_positions[0]
                last = self._palm_positions[-1]
                dt = last[1] - first[1]
                if dt > 0.02:
                    dx = last[0] - first[0]
                    velocity = abs(dx) / dt
                    min_vel = self.gesture_cfg.get("desktop_switch", {}).get("velocity_threshold", 1.2)
                    min_dist = self.gesture_cfg.get("desktop_switch", {}).get("min_distance", 0.12)
                    if velocity > min_vel and abs(dx) > min_dist:
                        # Match macOS trackpad: wave left = screen slides left = go to right desktop
                        direction = "desktop_switch_left" if dx < 0 else "desktop_switch_right"
                        self.state = GestureState.DESKTOP_SWITCH
                        self._desktop_switch_fired = True
                        cooldown = self.gesture_cfg.get("desktop_switch", {}).get("cooldown", 0.8)
                        self._desktop_switch_cooldown_until = now + cooldown
                        self._palm_positions = []
                        return {
                            "state": self.state,
                            "action": direction,
                            "cursor": None,
                            "zoom_delta": None,
                            "swipe_direction": None,
                        }

        # Check for pause toggle (palm held still)
        if self.gesture_cfg.get("pause", {}).get("enabled", True):
            if self._pause_released:
                if len(self._palm_positions) >= 2:
                    first = self._palm_positions[0]
                    last = self._palm_positions[-1]
                    dt = last[1] - first[1]
                    pause_hold = self.gesture_cfg.get("pause", {}).get("hold_time", 0.5)
                    if dt >= pause_hold:
                        dx = last[0] - first[0]
                        if abs(dx) < 0.06:
                            self._pause_released = False
                            if self.state == GestureState.PAUSED:
                                self.state = GestureState.IDLE
                            else:
                                action = None
                                if self.state == GestureState.DRAGGING:
                                    action = "drag_end"
                                self.state = GestureState.PAUSED
                                if action:
                                    self._palm_positions = []
                                    return {
                                        "state": self.state,
                                        "action": action,
                                        "cursor": None,
                                        "zoom_delta": None,
                                        "swipe_direction": None,
                                    }
                            self._palm_positions = []
                            return {
                                "state": self.state,
                                "action": None,
                                "cursor": None,
                                "zoom_delta": None,
                                "swipe_direction": None,
                            }

        return None  # No palm action yet

    def _handle_thumb_index_pinch(self, landmarks, thumb_index_dist, now):
        """Handle thumb-index pinch on left hand — hold for drag, release for click."""
        if self._pinch_start_time == 0.0:
            self._pinch_start_time = now

        hold_duration = now - self._pinch_start_time
        drag_hold_time = self.gesture_cfg.get("drag", {}).get("hold_time", 0.4)

        # If held long enough → drag or zoom
        if hold_duration >= drag_hold_time:
            if self._prev_pinch_distance is not None:
                dist_change = abs(thumb_index_dist - self._prev_pinch_distance)
                zoom_change_thresh = self.gesture_cfg.get("zoom", {}).get(
                    "distance_change_threshold", 0.01
                )
                if dist_change > zoom_change_thresh and self.gesture_cfg.get("zoom", {}).get("enabled", True):
                    self.state = GestureState.ZOOMING
                    self._prev_pinch_distance = thumb_index_dist
                    return {
                        "state": self.state,
                        "action": None,
                        "cursor": None,
                        "zoom_delta": None,
                        "swipe_direction": None,
                    }

            self._prev_pinch_distance = thumb_index_dist

            if self.gesture_cfg.get("drag", {}).get("enabled", True):
                self.state = GestureState.DRAGGING
                self._drag_active = True
                self._tap_count = 0
                return {
                    "state": self.state,
                    "action": "drag_start",
                    "cursor": (0.0, 0.0),
                    "zoom_delta": None,
                    "swipe_direction": None,
                }

        # Still holding but not long enough for drag — freeze cursor
        self.state = GestureState.LEFT_CLICK
        return None  # No action yet, allow cursor to continue

    def _handle_dragging_left(self, landmarks, thumb_index_dist, drag_thresh, now):
        """Handle ongoing drag state (left hand holds pinch, right hand moves cursor)."""
        if thumb_index_dist > drag_thresh * 1.5:
            # Fingers separated — end drag
            self.state = GestureState.IDLE
            self._drag_active = False
            self._pinch_start_time = 0.0
            self._prev_pinch_distance = None
            return {
                "state": self.state,
                "action": "drag_end",
                "cursor": None,
                "zoom_delta": None,
                "swipe_direction": None,
            }

        # Continue dragging — cursor comes from right hand (handled in update())
        return {
            "state": self.state,
            "action": "drag_move",
            "cursor": None,  # Will be filled by right hand cursor in update()
            "zoom_delta": None,
            "swipe_direction": None,
        }

    def _handle_zooming(self, landmarks, thumb_index_dist, zoom_thresh, now):
        """Handle zoom state."""
        r = {
            "state": self.state,
            "action": None,
            "cursor": None,
            "zoom_delta": None,
            "swipe_direction": None,
        }

        if self._prev_pinch_distance is None:
            self._prev_pinch_distance = thumb_index_dist
            return r

        dist_change = thumb_index_dist - self._prev_pinch_distance
        change_thresh = self.gesture_cfg.get("zoom", {}).get("distance_change_threshold", 0.01)

        if thumb_index_dist > zoom_thresh * 2.5:
            self.state = GestureState.IDLE
            self._prev_pinch_distance = None
            self._pinch_start_time = 0.0
            r["state"] = self.state
            return r

        if abs(dist_change) > change_thresh:
            speed = self.gesture_cfg.get("zoom", {}).get("speed_multiplier", 3.0)
            r["zoom_delta"] = dist_change * speed
            r["action"] = "zoom_in" if dist_change > 0 else "zoom_out"

        self._prev_pinch_distance = thumb_index_dist
        r["state"] = self.state
        return r

    def _handle_swipe(self, landmarks, now):
        """Handle swipe detection with two fingers on left hand."""
        wrist = landmarks[HandTracker.WRIST]
        index_mcp = landmarks[HandTracker.INDEX_MCP]
        hand_center = ((wrist[0] + index_mcp[0]) / 2, (wrist[1] + index_mcp[1]) / 2)

        self._swipe_positions.append((hand_center[0], hand_center[1], now))
        time_window = self.gesture_cfg.get("swipe", {}).get("time_window", 0.3)
        self._swipe_positions = [
            p for p in self._swipe_positions if now - p[2] < time_window
        ]

        if len(self._swipe_positions) >= 2 and not self._swipe_fired:
            first = self._swipe_positions[0]
            last = self._swipe_positions[-1]
            dt = last[2] - first[2]

            if dt > 0.01:
                dx = last[0] - first[0]
                dy = last[1] - first[1]
                distance = (dx ** 2 + dy ** 2) ** 0.5
                velocity = distance / dt

                min_vel = self.gesture_cfg.get("swipe", {}).get("velocity_threshold", 1.5)
                min_dist = self.gesture_cfg.get("swipe", {}).get("min_distance", 0.15)

                if velocity > min_vel and distance > min_dist:
                    if abs(dx) > abs(dy):
                        direction = "swipe_right" if dx < 0 else "swipe_left"
                    else:
                        direction = "swipe_down" if dy > 0 else "swipe_up"

                    self.state = GestureState.SWIPING
                    self._swipe_fired = True
                    return {
                        "state": self.state,
                        "action": direction,
                        "cursor": None,
                        "zoom_delta": None,
                        "swipe_direction": direction,
                    }

        self.state = GestureState.SWIPING
        return None  # Swiping but no action yet

    def _handle_scroll(self, landmarks, now):
        """Handle continuous scroll with index-finger-only pointing gesture.

        Tracks the vertical movement of the index fingertip and translates
        it into scroll_up / scroll_down actions.
        """
        index_tip = landmarks[HandTracker.INDEX_TIP]
        cur_y = index_tip[1]

        if self._scroll_prev_y is None:
            self._scroll_prev_y = cur_y
            self.state = GestureState.SCROLLING
            return {
                "state": self.state,
                "action": None,
                "cursor": None,
                "zoom_delta": None,
                "swipe_direction": None,
            }

        dy = cur_y - self._scroll_prev_y
        self._scroll_prev_y = cur_y

        # Accumulate movement to smooth out jitter
        scroll_cfg = self.gesture_cfg.get("scroll", {})
        dead_zone = scroll_cfg.get("dead_zone", 0.005)
        speed = scroll_cfg.get("speed", 8.0)

        self._scroll_accum += dy

        self.state = GestureState.SCROLLING

        if abs(self._scroll_accum) > dead_zone:
            # Positive dy = finger moved down in frame = scroll down on page
            scroll_amount = self._scroll_accum * speed
            action = "scroll_down" if self._scroll_accum > 0 else "scroll_up"
            self._scroll_accum = 0.0
            return {
                "state": self.state,
                "action": action,
                "cursor": None,
                "zoom_delta": None,
                "swipe_direction": None,
                "scroll_amount": abs(scroll_amount),
            }

        return {
            "state": self.state,
            "action": None,
            "cursor": None,
            "zoom_delta": None,
            "swipe_direction": None,
        }

    def _handle_pinch_release(self, now):
        """Handle pinch release on left hand — fire click if it was a short tap."""
        if self._pinch_start_time > 0.0 and self.state != GestureState.DRAGGING:
            hold_duration = now - self._pinch_start_time
            drag_hold_time = self.gesture_cfg.get("drag", {}).get("hold_time", 0.4)

            if hold_duration < drag_hold_time:
                double_click_window = self.gesture_cfg.get("left_click", {}).get(
                    "double_click_window", 0.4
                )
                r = {
                    "state": None,
                    "action": None,
                    "cursor": None,
                    "zoom_delta": None,
                    "swipe_direction": None,
                }

                if (self._tap_count >= 1
                        and now - self._last_tap_time < double_click_window
                        and self.gesture_cfg.get("left_click", {}).get("enabled", True)):
                    self._tap_count = 0
                    self._last_tap_time = now
                    self.state = GestureState.LEFT_CLICK
                    r["state"] = self.state
                    r["action"] = "double_click"
                    self._pinch_start_time = 0.0
                    self._prev_pinch_distance = None
                    return r
                elif self.gesture_cfg.get("left_click", {}).get("enabled", True):
                    self._tap_count = 1
                    self._last_tap_time = now
                    self.state = GestureState.LEFT_CLICK
                    r["state"] = self.state
                    r["action"] = "left_click"
                    self._pinch_start_time = 0.0
                    self._prev_pinch_distance = None
                    return r
        return None

    # ── Cursor smoothing (right hand) ────────────────────────────────

    def _smooth_cursor(self, point: tuple) -> tuple:
        """Trackpad-style relative cursor with velocity-adaptive aim assist.

        Returns a (dx, dy) delta in normalized coordinates.
        """
        now = time.time()
        aim_cfg = self.config.get("screen", {}).get("aim_assist", {})
        base_alpha = self.config.get("screen", {}).get("smoothing_factor", 0.7)

        if self._prev_raw_x is None:
            self._prev_raw_x = point[0]
            self._prev_raw_y = point[1]
            self._prev_cursor_time = now
            self._delta_smooth_x = 0.0
            self._delta_smooth_y = 0.0
            return (0.0, 0.0)

        dt = now - self._prev_cursor_time
        if dt < 0.001:
            dt = 0.001

        raw_dx = point[0] - self._prev_raw_x
        raw_dy = point[1] - self._prev_raw_y
        velocity = (raw_dx ** 2 + raw_dy ** 2) ** 0.5 / dt

        self._prev_raw_x = point[0]
        self._prev_raw_y = point[1]
        self._prev_cursor_time = now

        aim_enabled = aim_cfg.get("enabled", True)
        if aim_enabled:
            stick_velocity = aim_cfg.get("stick_velocity", 0.15)
            free_velocity = aim_cfg.get("free_velocity", 0.8)
            max_alpha = aim_cfg.get("max_smoothing", 0.95)

            if velocity <= stick_velocity:
                alpha = max_alpha
            elif velocity >= free_velocity:
                alpha = base_alpha
            else:
                t = (velocity - stick_velocity) / (free_velocity - stick_velocity)
                alpha = max_alpha + t * (base_alpha - max_alpha)
        else:
            alpha = base_alpha

        self._delta_smooth_x = alpha * self._delta_smooth_x + (1 - alpha) * raw_dx
        self._delta_smooth_y = alpha * self._delta_smooth_y + (1 - alpha) * raw_dy

        return (self._delta_smooth_x, self._delta_smooth_y)

    # ── Reset helpers ────────────────────────────────────────────────

    def _reset_cursor(self):
        """Reset cursor anchor so next hand appearance doesn't jump."""
        self._prev_raw_x = None
        self._prev_raw_y = None
        self._delta_smooth_x = 0.0
        self._delta_smooth_y = 0.0

    def _reset_interaction_transients(self):
        """Reset left-hand interaction transients."""
        self._pinch_start_time = 0.0
        self._pinch_was_active = False
        self._drag_active = False
        self._prev_pinch_distance = None
        self._swipe_positions = []
        self._swipe_fired = False
        self._palm_positions = []
        self._desktop_switch_fired = False
        self._palm_last_seen = 0.0
        self._scroll_prev_y = None
        self._scroll_accum = 0.0
        self._left_pinch_active = False
        self._left_pinch_last_seen = 0.0
        self._right_pinch_active = False
        self._right_pinch_last_seen = 0.0

    def _reset_transients(self):
        """Reset all transient state when both hands are lost."""
        self._reset_interaction_transients()
        self._reset_cursor()
