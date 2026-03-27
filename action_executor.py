"""Action execution module — translates gesture actions into mouse/keyboard inputs."""

import platform
import subprocess
import time

import pyautogui
from pynput.keyboard import Key, Controller as KBController
from pynput.mouse import Button, Controller as MouseController


# Disable pyautogui's built-in pause and failsafe for responsiveness
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False  # Disabled — cursor can reach screen edges

IS_MACOS = platform.system() == "Darwin"

_kb = KBController()
_mouse = MouseController()


class ActionExecutor:
    """Maps gesture actions to system inputs via PyAutoGUI."""

    def __init__(self, config: dict):
        self.screen_w, self.screen_h = pyautogui.size()
        screen_cfg = config.get("screen", {})
        self.sensitivity = screen_cfg.get("sensitivity", 1800)
        self._dragging = False

    def execute(self, action_result: dict):
        """Execute the action described by the gesture recognizer output."""
        action = action_result.get("action")
        if action is None:
            return

        if action == "move":
            self._move_cursor_relative(action_result["cursor"])
        elif action == "left_click":
            pyautogui.click()
        elif action == "double_click":
            pyautogui.doubleClick()
        elif action == "right_click":
            pyautogui.rightClick()
        elif action == "drag_start":
            # Press and hold via pynput — no click was fired, clean grab
            _mouse.press(Button.left)
            self._dragging = True
        elif action == "drag_move":
            if self._dragging:
                self._drag_cursor_relative(action_result["cursor"])
        elif action == "drag_end":
            if self._dragging:
                _mouse.release(Button.left)
                self._dragging = False
        elif action == "zoom_in":
            self._zoom(direction=1)
        elif action == "zoom_out":
            self._zoom(direction=-1)
        elif action == "scroll_up":
            amount = action_result.get("scroll_amount", 3)
            self._scroll(direction=1, amount=amount)
        elif action == "scroll_down":
            amount = action_result.get("scroll_amount", 3)
            self._scroll(direction=-1, amount=amount)
        elif action.startswith("swipe_"):
            self._execute_swipe(action)
        elif action.startswith("desktop_switch_"):
            self._switch_desktop(action)

    def _move_cursor_relative(self, delta: tuple):
        """Move cursor by a relative delta. Works like a trackpad.

        Args:
            delta: (dx, dy) in normalized coordinates from gesture recognizer.
        """
        dx, dy = delta

        # Mirror X so hand-right = cursor-right
        dx = -dx

        # Scale normalized delta to pixels
        pixel_dx = dx * self.sensitivity
        pixel_dy = dy * self.sensitivity

        # Ignore tiny sub-pixel jitter
        if abs(pixel_dx) < 0.5 and abs(pixel_dy) < 0.5:
            return

        # Get current position and compute new clamped position
        cur_x, cur_y = pyautogui.position()
        new_x = max(0, min(self.screen_w - 1, cur_x + int(pixel_dx)))
        new_y = max(0, min(self.screen_h - 1, cur_y + int(pixel_dy)))
        pyautogui.moveTo(new_x, new_y)

    def _drag_cursor_relative(self, delta: tuple):
        """Move cursor during drag using pynput (keeps mouseDown held properly)."""
        dx, dy = delta
        dx = -dx  # mirror X
        pixel_dx = int(dx * self.sensitivity)
        pixel_dy = int(dy * self.sensitivity)
        if abs(pixel_dx) < 1 and abs(pixel_dy) < 1:
            return
        # pynput move is relative — perfect for drag
        _mouse.move(pixel_dx, pixel_dy)

    def _scroll(self, direction: int, amount: float = 3):
        """Scroll up or down. direction: 1 = up, -1 = down."""
        clicks = max(1, int(amount))
        _mouse.scroll(0, direction * clicks)

    def _zoom(self, direction: int):
        """Zoom in/out using modifier + scroll (Cmd+scroll on macOS, Ctrl+scroll elsewhere)."""
        scroll_amount = 3 * direction
        mod_key = Key.cmd if IS_MACOS else Key.ctrl
        _kb.press(mod_key)
        _mouse.scroll(0, scroll_amount)
        _kb.release(mod_key)

    def _execute_swipe(self, direction: str):
        """Execute swipe action."""
        if direction == "swipe_left":
            if IS_MACOS:
                # Cmd+[ = browser back on Safari/Chrome
                pyautogui.hotkey("command", "[")
            else:
                pyautogui.hotkey("alt", "left")
        elif direction == "swipe_right":
            if IS_MACOS:
                pyautogui.hotkey("command", "]")
            else:
                pyautogui.hotkey("alt", "right")
        elif direction == "swipe_up":
            pyautogui.scroll(15)
        elif direction == "swipe_down":
            pyautogui.scroll(-15)

    def _switch_desktop(self, direction: str):
        """Switch to adjacent desktop/space.

        macOS: Uses AppleScript + key code for reliable Ctrl+Arrow delivery.
        Windows: Ctrl+Win+Left/Right
        Linux: Ctrl+Alt+Left/Right
        """
        if IS_MACOS:
            # key code 123 = Left arrow, 124 = Right arrow
            arrow_code = 123 if direction == "desktop_switch_left" else 124
            script = (
                f'tell application "System Events" to key code {arrow_code}'
                f' using control down'
            )
            subprocess.Popen(
                ["osascript", "-e", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            arrow = Key.left if direction == "desktop_switch_left" else Key.right
            if platform.system() == "Windows":
                _kb.press(Key.ctrl)
                _kb.press(Key.cmd)
                time.sleep(0.02)
                _kb.press(arrow)
                time.sleep(0.02)
                _kb.release(arrow)
                _kb.release(Key.cmd)
                _kb.release(Key.ctrl)
            else:
                _kb.press(Key.ctrl)
                _kb.press(Key.alt)
                time.sleep(0.02)
                _kb.press(arrow)
                time.sleep(0.02)
                _kb.release(arrow)
                _kb.release(Key.alt)
                _kb.release(Key.ctrl)

    def release(self):
        """Clean up — release any held buttons."""
        if self._dragging:
            _mouse.release(Button.left)
            self._dragging = False
