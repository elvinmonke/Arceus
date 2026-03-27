"""Iron Man / JARVIS-style holographic blue control panel for Hand Tracker."""

import tkinter as tk
from tkinter import font as tkfont

import cv2
import numpy as np
from PIL import Image, ImageTk


# ── Iron Man holographic color palette ────────────────────────────────
BG           = "#040d1a"    # Deep dark navy/black background
BG_PANEL     = "#0a1628"    # Slightly lighter panel background
BORDER       = "#0e4a6e"    # Dark blue border
BORDER_LIGHT = "#1a8acd"    # Lighter blue border / accent line
CYAN         = "#00d4ff"    # Primary cyan/electric blue
CYAN_DIM     = "#0088aa"    # Dimmed cyan
CYAN_GLOW    = "#00e5ff"    # Bright glow cyan
BLUE_MED     = "#1565c0"    # Medium blue
BLUE_DARK    = "#0d47a1"    # Darker blue
WHITE        = "#e0f7fa"    # Cool white with blue tint
WHITE_DIM    = "#80cbc4"    # Dimmed label text
TEXT_GREEN    = "#00ff88"    # Green for ON / active
TEXT_RED      = "#ff3040"    # Red for OFF / warning
TEXT_ORANGE   = "#ffab00"    # Orange accent
TROUGH       = "#0a2540"    # Slider trough
SLIDER_FG    = "#00d4ff"    # Slider knob color

CAMERA_W = 320
CAMERA_H = 240


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


class HoloToggle(tk.Frame):
    """Iron Man style toggle with glowing indicator."""

    def __init__(self, master, label: str, initial: bool, callback, fonts=None, **kw):
        super().__init__(master, bg=BG_PANEL, **kw)
        self._on = initial
        self._callback = callback
        self._fonts = fonts or {}

        # Glowing indicator dot
        self._indicator = tk.Canvas(self, width=14, height=14,
                                    bg=BG_PANEL, highlightthickness=0)
        self._indicator.pack(side="left", padx=(4, 8))
        self._draw_indicator()

        # Button
        self._btn = tk.Button(
            self, text=label.upper(), width=18, anchor="w",
            relief="flat", bd=0, bg=BG_PANEL,
            fg=CYAN, activebackground=BG,
            activeforeground=CYAN_GLOW,
            font=self._fonts.get("main"),
            cursor="hand2",
            command=self._toggle,
        )
        self._btn.pack(side="left", fill="x", expand=True)

        # Status text
        self._status = tk.Label(
            self, text="ON" if self._on else "OFF",
            width=4, bg=BG_PANEL, anchor="e",
            font=self._fonts.get("small"),
        )
        self._status.pack(side="right", padx=(4, 4))
        self._update_colors()

    def _draw_indicator(self):
        self._indicator.delete("all")
        color = TEXT_GREEN if self._on else TEXT_RED
        # Outer glow ring
        self._indicator.create_oval(1, 1, 13, 13, fill="", outline=color, width=1)
        # Inner filled circle
        self._indicator.create_oval(3, 3, 11, 11, fill=color, outline="")

    def _update_colors(self):
        color = TEXT_GREEN if self._on else TEXT_RED
        self._status.config(text="ON" if self._on else "OFF", fg=color)
        self._draw_indicator()

    def _toggle(self):
        self._on = not self._on
        self._update_colors()
        self._callback(self._on)

    @property
    def is_on(self):
        return self._on


class HoloSlider(tk.Frame):
    """Iron Man style labeled slider with cyan accents."""

    def __init__(self, master, label: str, from_: float, to: float,
                 initial: float, callback, resolution=1, fonts=None, **kw):
        super().__init__(master, bg=BG_PANEL, **kw)
        self._fonts = fonts or {}

        tk.Label(self, text=label.upper(), bg=BG_PANEL, fg=WHITE_DIM,
                 anchor="w", font=self._fonts.get("small")).pack(
            side="left", padx=(4, 8))

        self._var = tk.DoubleVar(value=initial)
        self._scale = tk.Scale(
            self, from_=from_, to=to, orient="horizontal",
            variable=self._var, resolution=resolution,
            bg=BG_PANEL, fg=CYAN, troughcolor=TROUGH,
            highlightthickness=0, bd=0, relief="flat",
            length=160, sliderlength=16,
            activebackground=CYAN_GLOW,
            font=self._fonts.get("small"),
            command=lambda v: callback(float(v)),
        )
        self._scale.pack(side="left", fill="x", expand=True, padx=(0, 4))


# ── State color map (holographic theme) ──────────────────────────────
STATE_COLORS = {
    "IDLE":           CYAN_DIM,
    "CURSOR":         CYAN_GLOW,
    "LEFT_CLICK":     TEXT_ORANGE,
    "RIGHT_CLICK":    "#ff00ff",
    "DRAGGING":       "#4488ff",
    "ZOOMING":        "#ffee00",
    "SWIPING":        TEXT_RED,
    "PAUSED":         TEXT_ORANGE,
    "DESKTOP_SWITCH": "#ff6600",
}


class ControlPanel:
    """Iron Man / JARVIS holographic control panel with embedded camera feed.

    Must be run on the main thread (macOS requirement for both tkinter and NSWindow).
    """

    def __init__(self, config: dict):
        self.config = config
        self._gesture_cfg = config.setdefault("gestures", {})
        self._screen_cfg = config.setdefault("screen", {})
        self._root = None
        self._state_label = None
        self._action_label = None
        self._fps_label = None
        self._state_indicator = None
        self._camera_label = None
        self._camera_photo = None  # must keep a reference to prevent GC
        self._fonts = {}
        # Window bounds for cursor exclusion (shared with camera thread)
        self.window_bounds = None  # (x, y, w, h) or None

    def start_on_main_thread(self, poll_callback=None):
        """Build the UI and enter mainloop. Blocks until window is closed."""
        self._build_ui()
        if poll_callback:
            self._root.after(100, poll_callback)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._root.mainloop()

    def update_status(self, state_name: str, action: str | None, fps: float):
        """Update the status display. Must be called from main thread."""
        if self._state_label:
            self._state_label.config(text=state_name)
            color = STATE_COLORS.get(state_name, CYAN_DIM)
            if self._state_indicator:
                self._state_indicator.delete("all")
                # Glow ring
                self._state_indicator.create_oval(1, 1, 17, 17, fill="",
                                                   outline=color, width=1)
                self._state_indicator.create_oval(4, 4, 14, 14, fill=color,
                                                   outline="")
        if self._action_label:
            self._action_label.config(text=action if action else "---")
        if self._fps_label:
            self._fps_label.config(text=f"{fps:.0f}")

    def update_camera_frame(self, bgr_frame: np.ndarray):
        """Display a BGR frame in the embedded camera view. Main thread only."""
        if self._camera_label is None:
            return
        try:
            small = cv2.resize(bgr_frame, (CAMERA_W, CAMERA_H))
            # Apply blue tint overlay for holographic feel
            blue_tint = np.zeros_like(small)
            blue_tint[:, :, 0] = 40   # B channel boost
            blue_tint[:, :, 1] = 10   # G slight
            small = cv2.addWeighted(small, 0.85, blue_tint, 0.15, 0)
            # Draw scan line effect (subtle horizontal lines)
            for y in range(0, CAMERA_H, 3):
                small[y, :] = (small[y, :].astype(np.int16) * 0.7).clip(0, 255).astype(np.uint8)
            # BGR -> RGB for PIL
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._camera_photo = ImageTk.PhotoImage(image=img)
            self._camera_label.config(image=self._camera_photo)
        except Exception:
            pass

    def _make_holo_separator(self, parent):
        """Create a glowing horizontal separator line."""
        sep = tk.Canvas(parent, height=2, bg=BG_PANEL, highlightthickness=0)
        sep.pack(fill="x", padx=12, pady=4)
        sep.bind("<Configure>", lambda e: self._draw_sep_line(sep))
        return sep

    def _draw_sep_line(self, canvas):
        canvas.delete("all")
        w = canvas.winfo_width()
        canvas.create_line(0, 1, w, 1, fill=BORDER_LIGHT, width=1)

    def _make_section_header(self, parent, text):
        """Create a section header with decorative brackets."""
        frame = tk.Frame(parent, bg=BG_PANEL)
        frame.pack(fill="x", padx=8, pady=(8, 2))

        # Left bracket decoration
        tk.Label(frame, text="▸", bg=BG_PANEL, fg=CYAN,
                 font=self._fonts.get("small")).pack(side="left")
        tk.Label(frame, text=f" {text} ", bg=BG_PANEL, fg=CYAN,
                 font=self._fonts.get("title")).pack(side="left")
        # Right decorative line
        line = tk.Canvas(frame, height=1, bg=BG_PANEL, highlightthickness=0)
        line.pack(side="left", fill="x", expand=True, padx=(8, 0), pady=1)
        line.bind("<Configure>", lambda e, c=line: c.delete("all") or
                  c.create_line(0, 0, c.winfo_width(), 0, fill=BORDER, width=1))

        return frame

    def _build_ui(self):
        self._root = tk.Tk()
        self._root.title("J.A.R.V.I.S. — HAND TRACKER")
        self._root.configure(bg=BG)
        self._root.resizable(False, False)
        self._root.attributes("-topmost", True)

        # Bind Q key to quit
        self._root.bind("<q>", lambda e: self._on_close())
        self._root.bind("<Q>", lambda e: self._on_close())

        # Fonts
        try:
            self._fonts["main"] = tkfont.Font(family="Helvetica Neue", size=10, weight="bold")
            self._fonts["title"] = tkfont.Font(family="Helvetica Neue", size=11, weight="bold")
            self._fonts["header"] = tkfont.Font(family="Helvetica Neue", size=14, weight="bold")
            self._fonts["small"] = tkfont.Font(family="Menlo", size=9)
            self._fonts["mono"] = tkfont.Font(family="Menlo", size=10, weight="bold")
        except Exception:
            self._fonts["main"] = tkfont.Font(size=10, weight="bold")
            self._fonts["title"] = tkfont.Font(size=11, weight="bold")
            self._fonts["header"] = tkfont.Font(size=14, weight="bold")
            self._fonts["small"] = tkfont.Font(size=9)
            self._fonts["mono"] = tkfont.Font(size=10, weight="bold")

        self._root.option_add("*Font", self._fonts["main"])

        # ── Outer border glow frame ────────────────────────────────────
        glow_border = tk.Frame(self._root, bg=BORDER_LIGHT, bd=1)
        glow_border.pack(fill="both", expand=True, padx=1, pady=1)

        inner_border = tk.Frame(glow_border, bg=BORDER, bd=1)
        inner_border.pack(fill="both", expand=True, padx=1, pady=1)

        # ── Title bar ──────────────────────────────────────────────────
        title_bar = tk.Frame(inner_border, bg=BG, height=36)
        title_bar.pack(fill="x", padx=2, pady=(2, 0))
        title_bar.pack_propagate(False)

        # Left accent
        tk.Label(title_bar, text="◆", bg=BG, fg=CYAN,
                 font=self._fonts["main"]).pack(side="left", padx=(8, 4))
        tk.Label(title_bar, text="HAND TRACKER  //  CONTROL INTERFACE",
                 bg=BG, fg=CYAN_GLOW, font=self._fonts["header"],
                 anchor="w").pack(side="left", fill="x", expand=True)
        # Right accent
        tk.Label(title_bar, text="◆", bg=BG, fg=CYAN,
                 font=self._fonts["main"]).pack(side="right", padx=(4, 8))

        # Separator under title
        sep_canvas = tk.Canvas(inner_border, height=2, bg=BG, highlightthickness=0)
        sep_canvas.pack(fill="x", padx=4)
        sep_canvas.bind("<Configure>", lambda e: (
            sep_canvas.delete("all"),
            sep_canvas.create_line(0, 1, sep_canvas.winfo_width(), 1,
                                   fill=CYAN, width=1)
        ))

        # ── Main content area ──────────────────────────────────────────
        outer = tk.Frame(inner_border, bg=BG_PANEL)
        outer.pack(fill="both", expand=True, padx=3, pady=3)

        # ── Camera feed ────────────────────────────────────────────────
        self._make_section_header(outer, "VISUAL FEED")

        cam_border = tk.Frame(outer, bg=BORDER_LIGHT, bd=1)
        cam_border.pack(padx=12, pady=(2, 4))
        cam_inner = tk.Frame(cam_border, bg=BG, bd=1)
        cam_inner.pack(padx=1, pady=1)

        self._camera_label = tk.Label(cam_inner, bg=BG,
                                      width=CAMERA_W, height=CAMERA_H)
        self._camera_label.pack()

        self._make_holo_separator(outer)

        # ── Status display ─────────────────────────────────────────────
        self._make_section_header(outer, "SYSTEM STATUS")

        status_frame = tk.Frame(outer, bg=BG_PANEL)
        status_frame.pack(fill="x", padx=16, pady=(2, 4))

        # State row
        row0 = tk.Frame(status_frame, bg=BG_PANEL)
        row0.pack(fill="x", pady=2)
        tk.Label(row0, text="STATE:", bg=BG_PANEL, fg=WHITE_DIM, width=9,
                 anchor="w", font=self._fonts["small"]).pack(side="left")
        self._state_indicator = tk.Canvas(row0, width=18, height=18,
                                          bg=BG_PANEL, highlightthickness=0)
        self._state_indicator.pack(side="left", padx=(0, 6))
        self._state_indicator.create_oval(4, 4, 14, 14, fill=CYAN_DIM, outline="")
        self._state_label = tk.Label(row0, text="IDLE", bg=BG_PANEL, fg=CYAN,
                                     width=16, anchor="w",
                                     font=self._fonts["mono"])
        self._state_label.pack(side="left")

        # Action row
        row1 = tk.Frame(status_frame, bg=BG_PANEL)
        row1.pack(fill="x", pady=2)
        tk.Label(row1, text="ACTION:", bg=BG_PANEL, fg=WHITE_DIM, width=9,
                 anchor="w", font=self._fonts["small"]).pack(side="left")
        self._action_label = tk.Label(row1, text="---", bg=BG_PANEL, fg=WHITE,
                                      width=20, anchor="w",
                                      font=self._fonts["mono"])
        self._action_label.pack(side="left")

        # FPS row
        row2 = tk.Frame(status_frame, bg=BG_PANEL)
        row2.pack(fill="x", pady=2)
        tk.Label(row2, text="FPS:", bg=BG_PANEL, fg=WHITE_DIM, width=9,
                 anchor="w", font=self._fonts["small"]).pack(side="left")
        self._fps_label = tk.Label(row2, text="0", bg=BG_PANEL, fg=TEXT_GREEN,
                                   width=20, anchor="w",
                                   font=self._fonts["mono"])
        self._fps_label.pack(side="left")

        self._make_holo_separator(outer)

        # ── Gesture toggles ────────────────────────────────────────────
        self._make_section_header(outer, "GESTURE MODULES")

        toggle_container = tk.Frame(outer, bg=BG_PANEL)
        toggle_container.pack(fill="x", padx=12, pady=(2, 4))

        gestures = [
            ("Cursor Control",  "cursor"),
            ("Left Click",      "left_click"),
            ("Right Click",     "right_click"),
            ("Drag & Drop",     "drag"),
            ("Zoom In/Out",     "zoom"),
            ("Swipe",           "swipe"),
            ("Desktop Switch",  "desktop_switch"),
            ("Pause (Palm)",    "pause"),
        ]

        self._toggles = {}
        for label, key in gestures:
            cfg = self._gesture_cfg.setdefault(key, {})
            initial = cfg.get("enabled", True)
            toggle = HoloToggle(
                toggle_container, label, initial,
                callback=lambda on, k=key: self._on_gesture_toggle(k, on),
                fonts=self._fonts,
            )
            toggle.pack(fill="x", padx=4, pady=1)
            self._toggles[key] = toggle

        self._make_holo_separator(outer)

        # ── Settings sliders ───────────────────────────────────────────
        self._make_section_header(outer, "PARAMETERS")

        slider_container = tk.Frame(outer, bg=BG_PANEL)
        slider_container.pack(fill="x", padx=12, pady=(2, 4))

        self._sens_slider = HoloSlider(
            slider_container, "Sensitivity", 500, 4000,
            self._screen_cfg.get("sensitivity", 1800),
            callback=self._on_sensitivity_change,
            resolution=50, fonts=self._fonts,
        )
        self._sens_slider.pack(fill="x", padx=4, pady=3)

        self._smooth_slider = HoloSlider(
            slider_container, "Smoothing ", 0.0, 0.95,
            self._screen_cfg.get("smoothing_factor", 0.75),
            callback=self._on_smoothing_change,
            resolution=0.05, fonts=self._fonts,
        )
        self._smooth_slider.pack(fill="x", padx=4, pady=3)

        aim_cfg = self._screen_cfg.setdefault("aim_assist", {})
        self._aim_toggle = HoloToggle(
            slider_container, "Aim Assist", aim_cfg.get("enabled", True),
            callback=self._on_aim_toggle, fonts=self._fonts,
        )
        self._aim_toggle.pack(fill="x", padx=4, pady=3)

        self._aim_strength_slider = HoloSlider(
            slider_container, "Aim Power ", 0.80, 0.99,
            aim_cfg.get("max_smoothing", 0.95),
            callback=self._on_aim_strength_change,
            resolution=0.01, fonts=self._fonts,
        )
        self._aim_strength_slider.pack(fill="x", padx=4, pady=3)

        # ── Bottom bar ─────────────────────────────────────────────────
        bottom_sep = tk.Canvas(outer, height=1, bg=BG_PANEL, highlightthickness=0)
        bottom_sep.pack(fill="x", padx=8, pady=(6, 0))
        bottom_sep.bind("<Configure>", lambda e, c=bottom_sep: (
            c.delete("all"),
            c.create_line(0, 0, c.winfo_width(), 0, fill=BORDER, width=1)
        ))

        bottom = tk.Frame(outer, bg=BG_PANEL)
        bottom.pack(fill="x", padx=12, pady=(4, 8))

        tk.Label(bottom, text="◆ PRESS Q OR CLOSE WINDOW TO EXIT",
                 bg=BG_PANEL, fg=CYAN_DIM,
                 font=self._fonts["small"]).pack(side="left")

        # Position in top-right corner of screen
        self._root.update_idletasks()
        w = self._root.winfo_width()
        sw = self._root.winfo_screenwidth()
        self._root.geometry(f"+{sw - w - 20}+20")

    def _on_gesture_toggle(self, key: str, on: bool):
        self._gesture_cfg.setdefault(key, {})["enabled"] = on

    def _on_sensitivity_change(self, val: float):
        self._screen_cfg["sensitivity"] = val

    def _on_smoothing_change(self, val: float):
        self._screen_cfg["smoothing_factor"] = val

    def _on_aim_toggle(self, on: bool):
        self._screen_cfg.setdefault("aim_assist", {})["enabled"] = on

    def _on_aim_strength_change(self, val: float):
        self._screen_cfg.setdefault("aim_assist", {})["max_smoothing"] = val

    def update_window_bounds(self):
        """Update stored window bounds for cursor exclusion zone."""
        if self._root:
            try:
                x = self._root.winfo_rootx()
                y = self._root.winfo_rooty()
                w = self._root.winfo_width()
                h = self._root.winfo_height()
                self.window_bounds = (x, y, w, h)
            except Exception:
                pass

    def cursor_is_over_panel(self, cursor_x: int, cursor_y: int) -> bool:
        """Check if the cursor position is inside the panel window."""
        if self.window_bounds is None:
            return False
        x, y, w, h = self.window_bounds
        return x <= cursor_x <= x + w and y <= cursor_y <= y + h

    def _on_close(self):
        self._root.quit()

    def destroy(self):
        if self._root:
            try:
                self._root.quit()
            except Exception:
                pass
