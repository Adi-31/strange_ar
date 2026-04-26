import cv2
import numpy as np
import math
from .base_spell import BaseSpell
from renderer import draw_circle_glow, draw_line_glow

BLUE_DIM    = (221, 139, 133)
PURPLE_MID  = (236, 169, 175)
WHITE_CORE  = (255, 255, 255)

SHATTER_FRAMES = 20
_HEX_RADII = [80, 140, 200]
_WEDGES = 6


class MirrorSpell(BaseSpell):
    def __init__(self):
        super().__init__()
        self._hex_angle = 0.0
        self._shattering = False
        self._shatter_count = 0
        self._remap_x = None
        self._remap_y = None
        self._last_shape = None

    def start(self):
        super().start()
        self._shattering = False
        self._shatter_count = 0
        self._hex_angle = 0.0

    def stop(self):
        if self.active and not self._shattering:
            self._shattering = True
            self._shatter_count = 0

    def _build_remap(self, h, w):
        cx, cy = w // 2, h // 2
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        dx = grid_x - cx
        dy = grid_y - cy
        angle = np.arctan2(dy, dx)

        sector = (angle / (2 * math.pi / _WEDGES)).astype(np.int32) % _WEDGES
        flip_mask = (sector % 2 == 1)

        wedge_angle = 2 * math.pi / _WEDGES
        base_angle = (sector * wedge_angle).astype(np.float32)
        local_angle = angle - base_angle
        reflected_angle = base_angle - local_angle
        r = np.hypot(dx, dy).astype(np.float32)

        map_x = cx + r * np.cos(np.where(flip_mask, reflected_angle, angle))
        map_y = cy + r * np.sin(np.where(flip_mask, reflected_angle, angle))

        self._remap_x = np.clip(map_x, 0, w - 1).astype(np.float32)
        self._remap_y = np.clip(map_y, 0, h - 1).astype(np.float32)

    def update(self, hand_data, tracker, overlay, particle_system):
        if not self.active and not self._shattering:
            return

        h, w = overlay.shape[:2]
        if self._last_shape != (h, w):
            self._last_shape = (h, w)
            self._build_remap(h, w)

        if self._shattering:
            self._shatter_count += 1
            if self._shatter_count >= SHATTER_FRAMES:
                self.active = False
                self._shattering = False
            alpha = int(255 * (1.0 - self._shatter_count / SHATTER_FRAMES))
        else:
            self.frame_count += 1
            alpha = 255

        # Draw mirror hexagons
        cx, cy = w // 2, h // 2
        self._hex_angle -= 0.015
        for rad in _HEX_RADII:
            pts = []
            for i in range(6):
                theta = self._hex_angle + 2 * math.pi * i / 6
                pts.append((cx + int(rad * math.cos(theta)),
                             cy + int(rad * math.sin(theta))))
            b, g, r = BLUE_DIM
            for i in range(6):
                p1 = pts[i]
                p2 = pts[(i + 1) % 6]
                cv2.line(overlay, p1, p2, (b, g, r, alpha), 2, lineType=cv2.LINE_AA)
                cv2.line(overlay, p1, p2, (b, g, r, alpha // 3), 6, lineType=cv2.LINE_AA)

        # 6 shard lines from center
        b, g, r = PURPLE_MID
        for i in range(6):
            theta = self._hex_angle * 0.5 + 2 * math.pi * i / 6
            ex = cx + int(200 * math.cos(theta))
            ey = cy + int(200 * math.sin(theta))
            cv2.line(overlay, (cx, cy), (ex, ey), (b, g, r, int(alpha * 0.35)), 1, lineType=cv2.LINE_AA)

    def apply_remap(self, frame):
        if self._remap_x is None:
            return frame
        return cv2.remap(frame, self._remap_x, self._remap_y,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
