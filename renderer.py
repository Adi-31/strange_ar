import cv2
import numpy as np
import math


def composite(frame, overlay):
    """Alpha-blend RGBA overlay onto BGR frame in-place."""
    if overlay.shape[2] != 4:
        return frame
    alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
    rgb = overlay[:, :, :3].astype(np.float32)
    bg = frame.astype(np.float32)
    blended = bg * (1.0 - alpha) + rgb * alpha
    np.clip(blended, 0, 255, out=blended)
    frame[:] = blended.astype(np.uint8)
    return frame


def draw_circle_glow(overlay, cx, cy, radius, color, thickness, glow_layers=3):
    b, g, r = color[:3]
    for i in range(glow_layers, 0, -1):
        alpha = int(60 + (255 - 60) * (glow_layers - i) / max(glow_layers - 1, 1))
        extra = i * 2
        cv2.circle(overlay, (cx, cy), radius + extra, (b, g, r, alpha),
                   thickness + extra, lineType=cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), radius, (b, g, r, 255), thickness, lineType=cv2.LINE_AA)


def draw_arc(overlay, cx, cy, radius, start_angle, end_angle, color, thickness):
    b, g, r = color[:3]
    axes = (radius, radius)
    cv2.ellipse(overlay, (cx, cy), axes, 0, start_angle, end_angle,
                (b, g, r, 220), thickness, lineType=cv2.LINE_AA)


def draw_line_glow(overlay, pt1, pt2, color, thickness, glow_layers=2):
    b, g, r = color[:3]
    for i in range(glow_layers, 0, -1):
        alpha = int(80 + (220 - 80) * (glow_layers - i) / max(glow_layers - 1, 1))
        extra = i * 2
        cv2.line(overlay, pt1, pt2, (b, g, r, alpha),
                 thickness + extra, lineType=cv2.LINE_AA)
    cv2.line(overlay, pt1, pt2, (b, g, r, 255), thickness, lineType=cv2.LINE_AA)


def draw_polygon(overlay, cx, cy, radius, sides, angle_offset, color, thickness=2):
    pts = []
    for i in range(sides):
        theta = angle_offset + 2 * math.pi * i / sides
        x = int(cx + radius * math.cos(theta))
        y = int(cy + radius * math.sin(theta))
        pts.append((x, y))
    b, g, r = color[:3]
    alpha = color[3] if len(color) > 3 else 255
    for i in range(sides):
        p1 = pts[i]
        p2 = pts[(i + 1) % sides]
        cv2.line(overlay, p1, p2, (b, g, r, alpha), thickness, lineType=cv2.LINE_AA)
