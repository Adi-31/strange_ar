import cv2
import numpy as np
import math
import random
from .base_spell import BaseSpell
from renderer import draw_polygon, draw_circle_glow

GOLD_BRIGHT  = (39, 159, 239)
GOLD_MID     = (117, 199, 250)
GOLD_DEEP    = (23, 117, 186)
PURPLE_MID   = (236, 169, 175)
WHITE_CORE   = (255, 255, 255)
SPARK_ORANGE = (0, 100, 220)

MATERIALISE_FRAMES = 30
_RINGS = [
    (6,   45,  +0.020, GOLD_BRIGHT),
    (9,   82,  -0.016, GOLD_MID),
    (12, 118,  +0.013, GOLD_DEEP),
    (15, 152,  -0.010, PURPLE_MID),
    (18, 185,  +0.008, GOLD_BRIGHT),
]
_GEM_COUNT = 8
_GEM_RING_IDX = 3  # orbit ring 3 (152 px)


class MandalaSpell(BaseSpell):
    def __init__(self):
        super().__init__()
        self.cx = 320
        self.cy = 240
        self._ring_angles = [0.0] * len(_RINGS)
        self._gem_angle = 0.0

    def start(self):
        super().start()
        self._ring_angles = [0.0] * len(_RINGS)

    def update(self, hand_data, tracker, overlay, particle_system):
        if not self.active:
            return

        alpha_scale = min(1.0, self.frame_count / MATERIALISE_FRAMES)
        self.frame_count += 1
        alpha = int(255 * alpha_scale)

        if len(hand_data) >= 2:
            c0 = tracker.get_hand_center(hand_data[0])
            c1 = tracker.get_hand_center(hand_data[1])
            self.cx = (c0[0] + c1[0]) // 2
            self.cy = (c0[1] + c1[1]) // 2
            spread = tracker.get_hand_spread(hand_data[0])
            scale = float(np.clip(spread / 200.0, 0.6, 1.8))
        else:
            scale = 1.0

        cx, cy = self.cx, self.cy

        for i, (sides, base_r, speed, color) in enumerate(_RINGS):
            self._ring_angles[i] += speed
            r = int(base_r * scale)
            b, g, col_r = color
            c = (b, g, col_r, alpha)
            draw_polygon(overlay, cx, cy, r, sides, self._ring_angles[i], c, thickness=2)

        # 8 gem nodes on ring 3
        self._gem_angle += 0.02
        _, gem_base_r, _, gem_color = _RINGS[_GEM_RING_IDX]
        gem_r = int(gem_base_r * scale)
        for i in range(_GEM_COUNT):
            theta = self._gem_angle + 2 * math.pi * i / _GEM_COUNT
            gx = cx + int(gem_r * math.cos(theta))
            gy = cy + int(gem_r * math.sin(theta))
            b, g, col_r = gem_color
            cv2.circle(overlay, (gx, gy), 5, (b, g, col_r, alpha), -1, lineType=cv2.LINE_AA)
            if alpha_scale > 0.5:
                particle_system.spawn(gx, gy, 1, SPARK_ORANGE, 1.0, math.pi * 2, 18)

    def set_position(self, cx, cy):
        self.cx = cx
        self.cy = cy
