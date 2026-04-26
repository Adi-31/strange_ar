import cv2
import numpy as np
import math
import random
from collections import deque
from .base_spell import BaseSpell

GOLD_BRIGHT  = (39, 159, 239)
SPARK_ORANGE = (0, 100, 220)
WHITE_CORE   = (255, 255, 255)

TRAIL_LEN  = 12
THUMB_TIP  = 4
INDEX_TIP  = 8
MIDDLE_TIP = 12
RING_TIP   = 16
PINKY_TIP  = 20

_TIP_MAP = {
    "thumb":  THUMB_TIP,
    "index":  INDEX_TIP,
    "middle": MIDDLE_TIP,
    "ring":   RING_TIP,
    "pinky":  PINKY_TIP,
}


class SparksSpell(BaseSpell):
    def __init__(self):
        super().__init__()
        self._trail: deque = deque(maxlen=TRAIL_LEN)

    def start(self):
        super().start()
        self._trail.clear()

    def update(self, hand_data, tracker, overlay, particle_system):
        if not self.active:
            return

        self.frame_count += 1

        for hand in hand_data:
            vx, vy = tracker.get_wrist_velocity(hand["id"])
            speed = math.hypot(vx, vy)
            intensity = int(np.clip(speed / 3.0, 2, 12))

            wrist = hand["lm_px"][0]
            self._trail.append(wrist)
            particle_system.spawn(wrist[0], wrist[1], intensity, GOLD_BRIGHT, 3.0, math.pi, 18)

            states = tracker.get_finger_states(hand)
            for fname, tip_idx in _TIP_MAP.items():
                if states.get(fname):
                    tx, ty = hand["lm_px"][tip_idx]
                    particle_system.spawn(tx, ty, random.randint(1, 2),
                                          SPARK_ORANGE, 2.0, math.pi * 0.5, 14)

        # Draw wrist trail
        trail_list = list(self._trail)
        n = len(trail_list)
        b, g, r = GOLD_BRIGHT
        for i, pos in enumerate(trail_list):
            alpha = int(180 * i / max(n - 1, 1))
            cv2.circle(overlay, pos, 3, (b, g, r, alpha), -1, lineType=cv2.LINE_AA)
            if i > 0:
                cv2.line(overlay, trail_list[i - 1], pos, (b, g, r, alpha // 2),
                         2, lineType=cv2.LINE_AA)
