import cv2
import numpy as np
import math
from collections import deque

EYE_GREEN    = (20, 255, 57)
EYE_GREEN_DK = (10, 180, 30)

STATE_IDLE       = "IDLE"
STATE_ACTIVATING = "ACTIVATING"
STATE_ACTIVE     = "ACTIVE"

ACTIVATE_FRAMES = 20


class FrameBuffer:
    def __init__(self, maxlen=150):
        self._buf = deque(maxlen=maxlen)
        self.maxlen = maxlen

    def append(self, frame):
        self._buf.append(frame)

    def get_frame(self, offset):
        offset = max(0, min(offset, len(self._buf) - 1))
        idx = len(self._buf) - 1 - offset
        return self._buf[idx]

    def length(self):
        return len(self._buf)


class _Ripple:
    def __init__(self, cx, cy, max_frames=30):
        self.cx = cx
        self.cy = cy
        self.radius = 10
        self.life = max_frames
        self.max_life = max_frames

    def update(self):
        self.radius += 4
        self.life -= 1

    @property
    def alive(self):
        return self.life > 0


class EyeOfAgamotto:
    def __init__(self, frame_buffer: FrameBuffer):
        self._buf = frame_buffer
        self.state = STATE_IDLE
        self._activate_counter = 0
        self._release_counter = 0
        self.scrub_offset = 0
        self._prev_wrist_x = None
        self._rune_angle = 0.0
        self._ripples: list[_Ripple] = []
        self._ripple_timer = 0
        self._green_particles = []  # lightweight list of (x,y,vx,vy,life,max_life)

    # --- state transitions ---

    def activate(self):
        if self.state == STATE_IDLE:
            self.state = STATE_ACTIVATING
            self._activate_counter = 0

    def release(self):
        if self.state in (STATE_ACTIVATING, STATE_ACTIVE):
            self.state = STATE_IDLE
            self._release_counter = 0
            self.scrub_offset = 0

    def force_active(self):
        self.state = STATE_ACTIVE
        self._activate_counter = ACTIVATE_FRAMES

    # --- scrubbing ---

    def _update_scrub(self, wrist_x):
        if self._prev_wrist_x is None:
            self._prev_wrist_x = wrist_x
            return 0
        dx = wrist_x - self._prev_wrist_x
        self._prev_wrist_x = wrist_x
        speed = float(np.clip(abs(dx) / 4.0, 0.5, 6.0))
        if dx > 4:
            self.scrub_offset += speed
        elif dx < -4:
            self.scrub_offset -= speed
        max_off = max(0, self._buf.length() - 1)
        self.scrub_offset = float(np.clip(self.scrub_offset, 0, max_off))
        return dx

    # --- Eye glyph drawing ---

    def _draw_eye_glyph(self, frame, alpha_scale, frame_count):
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2

        pulse = 1.0 + 0.04 * math.sin(frame_count * 0.08)
        ax = int(120 * pulse)
        ay = int(80 * pulse)

        overlay = np.zeros((h, w, 4), dtype=np.uint8)

        b, g, r = EYE_GREEN

        # Outer oval glow passes
        for thick, alpha_val in [(8, 60), (4, 120), (2, 255)]:
            a = int(alpha_val * alpha_scale)
            cv2.ellipse(overlay, (cx, cy), (ax, ay), 0, 0, 360,
                        (b, g, r, a), thick, lineType=cv2.LINE_AA)

        # Inner pupil slit
        px = int(20 * pulse)
        py = int(55 * pulse)
        a = int(220 * alpha_scale)
        cv2.ellipse(overlay, (cx, cy), (px, py), 0, 0, 360,
                    (b, g, r, a), 2, lineType=cv2.LINE_AA)

        # 8 lash lines
        for i in range(8):
            theta = 2 * math.pi * i / 8
            ox = int(ax * math.cos(theta))
            oy = int(ay * math.sin(theta))
            ex = int((ax + 25) * math.cos(theta))
            ey = int((ay + 25) * math.sin(theta))
            a = int(200 * alpha_scale)
            cv2.line(overlay, (cx + ox, cy + oy), (cx + ex, cy + ey),
                     (b, g, r, a), 2, lineType=cv2.LINE_AA)

        # 12 rune dots
        self._rune_angle += 0.025
        rune_r = int(145 * pulse)
        for i in range(12):
            theta = self._rune_angle + 2 * math.pi * i / 12
            rx = cx + int(rune_r * math.cos(theta))
            ry = cy + int(rune_r * math.sin(theta))
            a_dot = int(255 * alpha_scale)
            cv2.circle(overlay, (rx, ry), 4, (b, g, r, a_dot), -1, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (rx, ry), 7, (b, g, r, int(100 * alpha_scale)), 1, lineType=cv2.LINE_AA)

        # composite
        alpha_f = overlay[:, :, 3:4].astype(np.float32) / 255.0
        rgb_f = overlay[:, :, :3].astype(np.float32)
        bg_f = frame.astype(np.float32)
        frame[:] = np.clip(bg_f * (1 - alpha_f) + rgb_f * alpha_f, 0, 255).astype(np.uint8)

    # --- vignette ---

    def _draw_vignette(self, frame):
        h, w = frame.shape[:2]
        vig = np.zeros((h, w, 4), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 1.0, -1)
        border = np.ones((h, w), dtype=np.float32) - mask
        vig[:, :, 3] = (border * 128).astype(np.uint8)
        alpha_f = vig[:, :, 3:4].astype(np.float32) / 255.0
        frame[:] = np.clip(frame.astype(np.float32) * (1 - alpha_f), 0, 255).astype(np.uint8)

    # --- ripples ---

    def _update_ripples(self, frame, frame_count):
        self._ripple_timer += 1
        if self._ripple_timer >= 12:
            self._ripple_timer = 0
            h, w = frame.shape[:2]
            self._ripples.append(_Ripple(w // 2, h // 2))
        still_alive = []
        for rip in self._ripples:
            if rip.alive:
                alpha = int(180 * rip.life / rip.max_life)
                b, g, r = EYE_GREEN
                cv2.circle(frame, (rip.cx, rip.cy), rip.radius,
                           (b, g, r), 1, lineType=cv2.LINE_AA)
                rip.update()
            if rip.alive:
                still_alive.append(rip)
        self._ripples = still_alive

    # --- HUD ---

    def _draw_hud(self, frame, dx):
        h, w = frame.shape[:2]
        b, g, r = EYE_GREEN
        color = (b, g, r)

        if dx > 4:
            label = "<<  REWINDING"
        elif dx < -4:
            label = "FORWARDING  >>"
        else:
            label = "=  PAUSED"

        cv2.putText(frame, label, (w // 2 - 100, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        # Timeline bar
        bar_w = 300
        bar_h = 6
        bx = w // 2 - bar_w // 2
        by = h - 30
        max_off = max(1, self._buf.maxlen - 1)
        fill = int(bar_w * min(self.scrub_offset / max_off, 1.0))

        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 50), -1)
        if fill > 0:
            cv2.rectangle(frame, (bx, by), (bx + fill, by + bar_h), color, -1)

        secs = round(self.scrub_offset / 30.0, 1)
        cv2.putText(frame, f"- {secs}s", (bx + bar_w + 8, by + bar_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # --- main render ---

    def render(self, frame, frame_count, right_wrist_x=None):
        if self.state == STATE_IDLE:
            return frame

        if self.state == STATE_ACTIVATING:
            self._activate_counter += 1
            alpha_scale = self._activate_counter / ACTIVATE_FRAMES
            if self._activate_counter >= ACTIVATE_FRAMES:
                self.state = STATE_ACTIVE
            self._draw_eye_glyph(frame, alpha_scale, frame_count)
            return frame

        # --- ACTIVE ---
        dx = 0
        if right_wrist_x is not None:
            dx = self._update_scrub(right_wrist_x)

        displayed = self._buf.get_frame(int(self.scrub_offset))

        # Green time-energy overlay
        green_tint = np.full_like(displayed, (20, 255, 20), dtype=np.uint8)
        tinted = cv2.addWeighted(displayed, 0.75, green_tint, 0.25, 0)
        frame[:] = tinted

        # Vignette
        self._draw_vignette(frame)

        # Ripples
        self._update_ripples(frame, frame_count)

        # Eye glyph
        self._draw_eye_glyph(frame, 1.0, frame_count)

        # HUD
        self._draw_hud(frame, dx)

        return frame
