"""
Portal Spell — supports multiple simultaneous portals.

Each portal goes through:
    BURST   (22f) — white flash + shockwave + tear-open
    ACTIVE        — full rotating rings + lens distortion + spark nodes
    FADING  (60f) — rings shrink and dissolve, alpha fades

PortalSpell holds a list of _PortalInstance + an optional drawing-preview state.
"""

import cv2
import numpy as np
import math
import random
from .base_spell import BaseSpell

GOLD_BRIGHT  = (39, 159, 239)
GOLD_MID     = (117, 199, 250)
GOLD_DEEP    = (23, 117, 186)
WHITE_CORE   = (255, 255, 255)
SPARK_ORANGE = (0, 100, 220)

PHASE_BURST  = "BURST"
PHASE_ACTIVE = "ACTIVE"
PHASE_FADING = "FADING"

BURST_FRAMES = 22
LIFETIME     = 270
FADE_FRAMES  = 60
MAX_PORTALS  = 5

_RING_RATIOS = [1.0, 0.82, 0.65, 0.45]


def _make_swirl_maps(radius, swirl_strength=0.55, zoom=0.92):
    """Cached cv2.remap arrays for portal interior swirl."""
    size = 2 * radius
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xx - radius
    dy = yy - radius
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    inside = r <= radius
    swirl = np.where(inside, 1.0 - r / max(radius, 1), 0.0)
    theta_n = theta + swirl_strength * swirl
    r_n = r * np.where(inside, zoom, 1.0)
    map_x = (radius + r_n * np.cos(theta_n)).astype(np.float32)
    map_y = (radius + r_n * np.sin(theta_n)).astype(np.float32)
    map_x = np.where(inside, map_x, xx).astype(np.float32)
    map_y = np.where(inside, map_y, yy).astype(np.float32)
    return map_x, map_y


def _make_circle_mask(radius, fade_edge=0.10):
    """Soft-edged circular alpha mask."""
    size = 2 * radius
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2)
    inner = radius * (1 - fade_edge)
    mask = np.where(r <= inner, 1.0,
                    np.where(r >= radius, 0.0,
                             1.0 - (r - inner) / (radius - inner)))
    return mask.astype(np.float32)[:, :, None]


class _PortalInstance:
    def __init__(self, cx, cy, target_r):
        self.cx = int(cx)
        self.cy = int(cy)
        self.target_r = int(max(60, min(target_r, 200)))
        self.current_r = int(self.target_r * 0.15)
        self.phase = PHASE_BURST
        self.age = 0
        self.outer_angle = random.uniform(0, math.pi * 2)
        self.inner_angle = random.uniform(0, math.pi * 2)
        self.node_angles = [random.uniform(0, math.pi * 2) + i * 2 * math.pi / 3
                            for i in range(3)]
        self._swirl_maps = _make_swirl_maps(self.target_r)
        self._mask = _make_circle_mask(self.target_r)
        self._pulse_phase = random.uniform(0, math.pi * 2)

    def update_logic(self):
        self.age += 1
        if self.phase == PHASE_BURST:
            t = min(1.0, self.age / BURST_FRAMES)
            base = int(self.target_r * 0.15)
            self.current_r = int(base + (self.target_r - base) * (t ** 0.6))
            if self.age >= BURST_FRAMES:
                self.phase = PHASE_ACTIVE
                self.current_r = self.target_r
        if self.phase == PHASE_ACTIVE and self.age >= LIFETIME - FADE_FRAMES:
            self.phase = PHASE_FADING
        self.outer_angle += 0.018
        self.inner_angle -= 0.025
        for i in range(3):
            self.node_angles[i] += 0.055

    @property
    def alpha_scale(self):
        if self.phase == PHASE_BURST:
            return min(1.0, self.age / BURST_FRAMES)
        if self.phase == PHASE_FADING:
            t = (self.age - (LIFETIME - FADE_FRAMES)) / FADE_FRAMES
            return max(0.0, 1.0 - t)
        return 1.0

    @property
    def fade_t(self):
        if self.phase != PHASE_FADING:
            return 0.0
        return min(1.0, (self.age - (LIFETIME - FADE_FRAMES)) / FADE_FRAMES)

    @property
    def dead(self):
        return self.age >= LIFETIME

    def begin_close(self):
        if self.phase != PHASE_FADING:
            self.phase = PHASE_FADING
            self.age = max(self.age, LIFETIME - FADE_FRAMES)

    def render_lens(self, frame):
        """Apply swirl distortion to frame inside portal radius."""
        if self.phase == PHASE_BURST and self.age < BURST_FRAMES * 0.4:
            return
        a = self.alpha_scale
        if a < 0.1:
            return
        h, w = frame.shape[:2]
        r = self.target_r
        x0, y0 = self.cx - r, self.cy - r
        x1, y1 = self.cx + r, self.cy + r
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return  # off-screen — skip distortion this frame
        roi = frame[y0:y1, x0:x1]
        map_x, map_y = self._swirl_maps
        distorted = cv2.remap(roi, map_x, map_y,
                              cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
        distorted = (distorted.astype(np.float32) * 0.78).astype(np.uint8)
        m = self._mask * a
        out = roi.astype(np.float32) * (1 - m) + distorted.astype(np.float32) * m
        frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    def render_overlay(self, overlay, particle_system):
        a = self.alpha_scale
        if a < 0.05:
            return
        cx, cy = self.cx, self.cy
        R = int(self.current_r * (1 - 0.7 * self.fade_t))
        if R < 4:
            return
        pulse = 1.0 + 0.025 * math.sin(self._pulse_phase + self.age * 0.07)
        Rp = int(R * pulse)

        b, g, r = GOLD_BRIGHT

        # Burst shockwave
        if self.phase == PHASE_BURST:
            t = self.age / BURST_FRAMES
            shock_r = int(self.target_r * (0.4 + 1.4 * t))
            shock_a = int(220 * (1 - t) ** 1.6)
            if shock_a > 0:
                cv2.circle(overlay, (cx, cy), shock_r,
                           (b, g, r, shock_a), 3, lineType=cv2.LINE_AA)
                cv2.circle(overlay, (cx, cy), max(1, int(shock_r * 0.7)),
                           (255, 255, 255, shock_a // 2), 1, lineType=cv2.LINE_AA)

        # Faint radial spokes
        for i in range(12):
            theta = i * math.pi / 6 + self.outer_angle * 0.2
            ex = cx + int(Rp * math.cos(theta))
            ey = cy + int(Rp * math.sin(theta))
            cv2.line(overlay, (cx, cy), (ex, ey),
                     (*GOLD_DEEP, int(35 * a)), 1, lineType=cv2.LINE_AA)

        # 4 concentric rings
        ring_colors = [GOLD_BRIGHT, GOLD_MID, GOLD_DEEP, GOLD_MID]
        ring_thick  = [3, 2, 2, 1]
        for idx, ratio in enumerate(_RING_RATIOS):
            ring_r = max(2, int(Rp * ratio))
            color = ring_colors[idx]
            thick = ring_thick[idx]
            cv2.circle(overlay, (cx, cy), ring_r + 4,
                       (color[0], color[1], color[2], int(60 * a)),
                       thick + 4, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), ring_r,
                       (color[0], color[1], color[2], int(255 * a)),
                       thick, lineType=cv2.LINE_AA)

        # 3 orbiting spark nodes
        node_r = int(Rp * 0.92)
        for i in range(3):
            nx = cx + int(node_r * math.cos(self.node_angles[i]))
            ny = cy + int(node_r * math.sin(self.node_angles[i]))
            cv2.circle(overlay, (nx, ny), 6, (255, 255, 255, int(255 * a)),
                       -1, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (nx, ny), 11, (b, g, r, int(110 * a)),
                       1, lineType=cv2.LINE_AA)
            if self.phase == PHASE_ACTIVE and a > 0.5:
                particle_system.spawn(nx, ny, random.randint(1, 2),
                                      SPARK_ORANGE, 1.8, math.pi * 0.5, 18)
                particle_system.spawn(nx, ny, 1, GOLD_BRIGHT, 1.2, math.pi * 2, 12)

        # Energy streaks — random short spiral arcs from rim toward center
        if self.phase == PHASE_ACTIVE and random.random() < 0.55:
            theta = random.uniform(0, 2 * math.pi)
            r0 = Rp
            r1 = int(Rp * 0.55)
            x0 = cx + int(r0 * math.cos(theta))
            y0 = cy + int(r0 * math.sin(theta))
            x1 = cx + int(r1 * math.cos(theta + 0.35))
            y1 = cy + int(r1 * math.sin(theta + 0.35))
            cv2.line(overlay, (x0, y0), (x1, y1),
                     (*GOLD_BRIGHT, int(180 * a)), 1, lineType=cv2.LINE_AA)


class PortalSpell(BaseSpell):
    """Container managing multiple simultaneous portals + drawing preview."""

    def __init__(self):
        # Skip BaseSpell.__init__ — we manage our own state via _portals/_drawing
        self.frame_count = 0
        self._portals: list = []
        self._drawing = None

    def start(self):
        pass  # PortalSpell is fired via trigger_burst, not start()

    def stop(self):
        self.begin_close_all()

    # --- drawing preview ---

    def update_drawing(self, trail, completion, cx, cy, radius):
        self._drawing = {
            "trail": list(trail),
            "completion": completion,
            "cx": int(cx), "cy": int(cy),
            "radius": int(radius),
        }

    def cancel_drawing(self):
        self._drawing = None

    # --- portal lifecycle ---

    def trigger_burst(self, cx, cy, radius):
        if len(self._portals) >= MAX_PORTALS:
            for p in self._portals:
                if p.phase != PHASE_FADING:
                    p.begin_close()
                    break
        self._portals.append(_PortalInstance(cx, cy, radius))
        self._drawing = None

    def reset(self):
        # Hard wipe — used by dismiss/clear
        self._portals.clear()
        self._drawing = None

    def begin_close_all(self):
        for p in self._portals:
            p.begin_close()
        self._drawing = None

    # --- queries ---

    @property
    def active(self):
        return bool(self._portals) or self._drawing is not None

    @property
    def has_portals(self):
        return bool(self._portals)

    # --- render passes ---

    def pre_render(self, frame):
        """Apply lens distortion to frame BEFORE overlay drawing."""
        for p in self._portals:
            p.render_lens(frame)

    def update(self, hand_data, tracker, overlay, particle_system):
        if self._drawing:
            self._render_drawing(overlay, particle_system)
        for p in list(self._portals):
            p.update_logic()
            p.render_overlay(overlay, particle_system)
            if p.dead:
                self._portals.remove(p)

    def _render_drawing(self, overlay, particle_system):
        d = self._drawing
        trail = d["trail"]
        cx, cy = d["cx"], d["cy"]
        radius = d["radius"]
        comp = d["completion"]

        n = len(trail)
        if n >= 2:
            b, g, r = GOLD_BRIGHT
            for i, pos in enumerate(trail):
                alpha = int(220 * i / max(n - 1, 1))
                size = max(1, int(4 * i / max(n - 1, 1)))
                cv2.circle(overlay, pos, size, (b, g, r, alpha),
                           -1, lineType=cv2.LINE_AA)
                if i > 0:
                    cv2.line(overlay, trail[i - 1], pos, (b, g, r, alpha // 2),
                             2, lineType=cv2.LINE_AA)
            tip = trail[-1]
            particle_system.spawn(tip[0], tip[1], 4, GOLD_BRIGHT, 2.5, math.pi * 0.6, 18)
            particle_system.spawn(tip[0], tip[1], 2, SPARK_ORANGE, 1.5, math.pi * 0.4, 12)

        if comp > 0.05 and radius > 10:
            end_angle = int(comp * 360)
            b2, g2, r2 = GOLD_MID
            cv2.ellipse(overlay, (cx, cy), (radius, radius),
                        -90, 0, end_angle, (b2, g2, r2, 60),
                        8, lineType=cv2.LINE_AA)
            cv2.ellipse(overlay, (cx, cy), (radius, radius),
                        -90, 0, end_angle, (b2, g2, r2, 200),
                        2, lineType=cv2.LINE_AA)
        if radius > 20:
            cv2.circle(overlay, (cx, cy), 6, (39, 159, 239, 120),
                       -1, lineType=cv2.LINE_AA)
