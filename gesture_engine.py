"""
Gesture Engine — Doctor Strange gestures, non-colliding by design.

PORTAL      2 hands · one fist STILL (anchor) · other fist draws a circle in air
            Portal appears at center of drawn circle at drawn radius.
MANDALA     2 hands · open palms facing cam · held still 35 frames
MIRROR      1 hand  · index-point (only index up) · fast sweeping arc
EYE         2 hands · full fist · wrists very close + still + upper frame
SPARKS      1 hand  · open (3+ fingers extended) · fast fling
"""

import math
import numpy as np
from collections import deque

GESTURE_IDLE    = "IDLE"
GESTURE_EYE     = "EYE"
GESTURE_PORTAL  = "PORTAL"
GESTURE_MANDALA = "MANDALA"
GESTURE_MIRROR  = "MIRROR"
GESTURE_SPARKS  = "SPARKS"
GESTURE_DISMISS = "DISMISS"

_CONFIRM = {
    GESTURE_EYE:     20,
    GESTURE_PORTAL:  1,
    GESTURE_MANDALA: 35,
    GESTURE_MIRROR:  5,
    GESTURE_SPARKS:  3,
    GESTURE_DISMISS: 3,
}

WRIST = 0
THUMB_TIP = 4;  THUMB_MCP = 2
INDEX_TIP = 8;  INDEX_PIP = 6;  INDEX_MCP = 5
MIDDLE_TIP = 12; MIDDLE_PIP = 10
RING_TIP = 16;  RING_PIP = 14
PINKY_TIP = 20; PINKY_PIP = 18


def _extended(lm, tip, pip):
    return lm[tip][1] < lm[pip][1]


def _open_count(lm):
    count = 0
    for tip, pip in [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]:
        if _extended(lm, tip, pip):
            count += 1
    return count


def _curl_count(lm):
    curled = 0
    for tip, mcp in [(THUMB_TIP, THUMB_MCP), (INDEX_TIP, INDEX_MCP),
                     (MIDDLE_TIP, 9), (RING_TIP, 13), (PINKY_TIP, 17)]:
        if lm[tip][1] > lm[mcp][1]:
            curled += 1
    return curled


def _fist_curl_count(lm):
    """Non-thumb fingers curled (tip_y > pip_y)."""
    count = 0
    for tip, pip in [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]:
        if lm[tip][1] > lm[pip][1]:
            count += 1
    return count


class PortalCircleTracker:
    """
    Tracks one hand drawing a circle in the air.
    Estimates center and radius from position history.
    Reports completion as a 0-1 fraction of 340 degrees.
    """
    HISTORY = 50
    TARGET_DEG = 340.0

    def __init__(self):
        self._positions: deque = deque(maxlen=self.HISTORY)
        self._cumulative_angle = 0.0
        self._prev_angle = None
        self.center = (320, 240)
        self.radius = 120
        self.completion = 0.0   # 0.0 → 1.0
        self.cast_pos = (320, 240)  # current tip of casting hand

    def update(self, px, py, vx, vy):
        self._positions.append((px, py))
        self.cast_pos = (px, py)

        if len(self._positions) >= 6:
            xs = [p[0] for p in self._positions]
            ys = [p[1] for p in self._positions]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            self.center = (int(cx), int(cy))
            dists = [math.hypot(p[0] - cx, p[1] - cy) for p in self._positions]
            self.radius = max(40, int(sum(dists) / len(dists)))

        speed = math.hypot(vx, vy)
        if speed > 4:
            cx, cy = self.center
            angle = math.atan2(py - cy, px - cx)
            if self._prev_angle is not None:
                delta = angle - self._prev_angle
                delta = (delta + math.pi) % (2 * math.pi) - math.pi
                self._cumulative_angle += abs(delta)
            self._prev_angle = angle
        else:
            self._prev_angle = None

        self.completion = min(1.0, math.degrees(self._cumulative_angle) / self.TARGET_DEG)
        return self.completion >= 1.0

    def reset(self):
        self._positions.clear()
        self._cumulative_angle = 0.0
        self._prev_angle = None
        self.completion = 0.0

    @property
    def trail(self):
        return list(self._positions)


class _ArcTracker:
    def __init__(self, window=14):
        self._positions: deque = deque(maxlen=window)

    def update(self, px, py):
        self._positions.append((px, py))

    def arc_degrees(self):
        pts = list(self._positions)
        if len(pts) < 4:
            return 0.0
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        angles = [math.atan2(p[1] - cy, p[0] - cx) for p in pts]
        total = 0.0
        for i in range(1, len(angles)):
            d = angles[i] - angles[i - 1]
            d = (d + math.pi) % (2 * math.pi) - math.pi
            total += abs(d)
        return math.degrees(total)

    def reset(self):
        self._positions.clear()


class GestureEngine:
    def __init__(self, frame_w=640, frame_h=480):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.current_gesture = GESTURE_IDLE
        self._candidate = GESTURE_IDLE
        self._candidate_count = 0

        self.portal_tracker = PortalCircleTracker()
        self._arc_tracker = _ArcTracker(window=14)

    def update(self, hand_data, tracker) -> str:
        detected = self._detect(hand_data, tracker)
        if detected == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = detected
            self._candidate_count = 1

        required = _CONFIRM.get(detected, 1)
        if self._candidate_count >= required:
            self.current_gesture = detected

        return self.current_gesture

    def _detect(self, hand_data, tracker) -> str:
        if not hand_data:
            self._arc_tracker.reset()
            return GESTURE_IDLE

        # ── DISMISS — both hands open, sweeping rapidly apart ────────────
        # Open palms (3+ fingers), both wrists moving away from each other
        # (wrist-to-wrist distance increasing fast), any height.
        if len(hand_data) >= 2:
            h0, h1 = hand_data[0], hand_data[1]
            open0 = _open_count(h0["lm_norm"]) >= 3
            open1 = _open_count(h1["lm_norm"]) >= 3
            if open0 and open1:
                w0 = h0["lm_px"][WRIST]
                w1 = h1["lm_px"][WRIST]
                vx0, vy0 = tracker.get_wrist_velocity(h0["id"])
                vx1, vy1 = tracker.get_wrist_velocity(h1["id"])
                # Dot product of velocity vectors with the wrist-separation direction
                sep_x = w1[0] - w0[0]
                sep_y = w1[1] - w0[1]
                sep_len = math.hypot(sep_x, sep_y) + 1e-6
                # h0 moving away from h1, h1 moving away from h0
                dot0 = -(vx0 * sep_x + vy0 * sep_y) / sep_len
                dot1 =  (vx1 * sep_x + vy1 * sep_y) / sep_len
                if dot0 > 14 and dot1 > 14:
                    return GESTURE_DISMISS

        # ── EYE OF AGAMOTTO ─────────────────────────────────────────────
        if len(hand_data) >= 2:
            h0, h1 = hand_data[0], hand_data[1]
            w0 = h0["lm_px"][WRIST]
            w1 = h1["lm_px"][WRIST]
            wrist_dist = math.hypot(w0[0] - w1[0], w0[1] - w1[1])
            upper = (w0[1] < self.frame_h * 0.65) and (w1[1] < self.frame_h * 0.65)
            curl0 = _curl_count(h0["lm_norm"])
            curl1 = _curl_count(h1["lm_norm"])
            v0 = math.hypot(*tracker.get_wrist_velocity(h0["id"]))
            v1 = math.hypot(*tracker.get_wrist_velocity(h1["id"]))
            both_still = v0 < 8 and v1 < 8
            if wrist_dist < 120 and curl0 >= 4 and curl1 >= 4 and upper and both_still:
                return GESTURE_EYE

        # ── SLING RING PORTAL ────────────────────────────────────────────
        # One hand still fist (anchor), other fist draws a circle.
        if len(hand_data) >= 2:
            h0, h1 = hand_data[0], hand_data[1]
            fist0 = _fist_curl_count(h0["lm_norm"]) >= 3
            fist1 = _fist_curl_count(h1["lm_norm"]) >= 3

            if fist0 and fist1:
                v0 = math.hypot(*tracker.get_wrist_velocity(h0["id"]))
                v1 = math.hypot(*tracker.get_wrist_velocity(h1["id"]))

                # Identify anchor (slower) and caster (faster)
                if v0 <= v1:
                    anchor, caster = h0, h1
                    caster_v = tracker.get_wrist_velocity(h1["id"])
                else:
                    anchor, caster = h1, h0
                    caster_v = tracker.get_wrist_velocity(h0["id"])

                anchor_speed = math.hypot(*tracker.get_wrist_velocity(anchor["id"]))
                caster_speed = math.hypot(*caster_v)

                # Anchor must be still, caster must be moving
                if anchor_speed < 12 and caster_speed > 6:
                    wx, wy = caster["lm_px"][WRIST]
                    fired = self.portal_tracker.update(wx, wy, *caster_v)
                    if fired:
                        self.portal_tracker.reset()
                        return GESTURE_PORTAL
                else:
                    self.portal_tracker.reset()
            else:
                self.portal_tracker.reset()
        else:
            self.portal_tracker.reset()

        # ── MANDALA SHIELD ───────────────────────────────────────────────
        if len(hand_data) >= 2:
            both_open = all(_open_count(h["lm_norm"]) >= 4 for h in hand_data)
            both_palm = all(tracker.get_palm_normal(h) for h in hand_data)
            v0 = math.hypot(*tracker.get_wrist_velocity(hand_data[0]["id"]))
            v1 = math.hypot(*tracker.get_wrist_velocity(hand_data[1]["id"]))
            if both_open and both_palm and v0 < 8 and v1 < 8:
                return GESTURE_MANDALA

        # ── MIRROR DIMENSION ─────────────────────────────────────────────
        for hand in hand_data:
            lm = hand["lm_norm"]
            if (_extended(lm, INDEX_TIP, INDEX_PIP) and
                    lm[MIDDLE_TIP][1] > lm[MIDDLE_PIP][1] and
                    lm[RING_TIP][1]   > lm[RING_PIP][1] and
                    lm[PINKY_TIP][1]  > lm[PINKY_PIP][1]):
                wx, wy = hand["lm_px"][WRIST]
                vx, vy = tracker.get_wrist_velocity(hand["id"])
                self._arc_tracker.update(wx, wy)
                if math.hypot(vx, vy) > 18 and self._arc_tracker.arc_degrees() > 60:
                    self._arc_tracker.reset()
                    return GESTURE_MIRROR
            else:
                self._arc_tracker.reset()

        # ── SPARKS ────────────────────────────────────────────────────────
        for hand in hand_data:
            if _open_count(hand["lm_norm"]) >= 3:
                vx, vy = tracker.get_wrist_velocity(hand["id"])
                if math.hypot(vx, vy) > 22:
                    return GESTURE_SPARKS

        return GESTURE_IDLE
