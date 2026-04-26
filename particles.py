import numpy as np
import cv2
import math
import random

MAX_PARTICLES = 800


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "size")

    def __init__(self, x, y, vx, vy, color, lifetime):
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.color = color  # (B, G, R)
        self.life = lifetime
        self.max_life = lifetime
        self.size = 3


class ParticleSystem:
    def __init__(self):
        self._particles: list[Particle] = []

    def spawn(self, x, y, count, color, speed, spread_angle, lifetime_frames):
        space = MAX_PARTICLES - len(self._particles)
        count = min(count, space)
        for _ in range(count):
            angle = random.uniform(-spread_angle / 2, spread_angle / 2)
            base_angle = random.uniform(0, 2 * math.pi)
            vx = speed * math.cos(base_angle + angle) * random.uniform(0.5, 1.5)
            vy = speed * math.sin(base_angle + angle) * random.uniform(0.5, 1.5)
            life = int(lifetime_frames * random.uniform(0.6, 1.4))
            self._particles.append(Particle(x, y, vx, vy, color, max(1, life)))

    def spawn_directed(self, x, y, count, color, speed, direction_angle, spread_angle, lifetime_frames):
        space = MAX_PARTICLES - len(self._particles)
        count = min(count, space)
        for _ in range(count):
            angle = direction_angle + random.uniform(-spread_angle / 2, spread_angle / 2)
            spd = speed * random.uniform(0.7, 1.4)
            vx = spd * math.cos(angle)
            vy = spd * math.sin(angle)
            life = int(lifetime_frames * random.uniform(0.7, 1.3))
            self._particles.append(Particle(x, y, vx, vy, color, max(1, life)))

    def update(self):
        alive = []
        for p in self._particles:
            p.vy += 0.15
            p.vx *= 0.97
            p.vy *= 0.97
            p.x += p.vx
            p.y += p.vy
            p.life -= 1
            if p.life > 0:
                alive.append(p)
        self._particles = alive

    def render(self, overlay):
        for p in self._particles:
            ratio = p.life / p.max_life
            alpha = int(255 * ratio)
            size = max(1, int(3 * ratio))
            cx = int(p.x)
            cy = int(p.y)
            b, g, r = p.color
            cv2.circle(overlay, (cx, cy), size, (b, g, r, alpha), -1, lineType=cv2.LINE_AA)

    @property
    def count(self):
        return len(self._particles)

    def clear(self):
        self._particles.clear()
