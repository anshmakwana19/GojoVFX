"""Synthetic webcam + synthetic hands.

`python run.py --demo` plays a scripted performance (RED -> BLUE -> fusion -> HOLLOW PURPLE ->
launch) with NO camera and NO MediaPipe.  It exercises exactly the same hand pipeline, state
machine and GPU renderer as the live mode, so it is the quickest way to tell "my GPU setup is
fine" apart from "my webcam / tracking setup needs work".
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .tracking import HandObs, TrackResult

# local hand model: (lateral x, forward y), wrist at the origin, middle-MCP at (0, 1)
_BASE = np.array([
    (0.00, 0.00),
    (-0.28, 0.20), (-0.45, 0.42), (-0.52, 0.62), (-0.50, 0.80),      # thumb (tucked)
    (-0.30, 0.95), (-0.31, 1.42), (-0.32, 1.70), (-0.32, 1.92),      # index (extended)
    (-0.02, 1.00), (-0.02, 1.38), (-0.06, 1.22), (-0.08, 1.05),      # middle (curled)
    (0.24, 0.95), (0.25, 1.30), (0.22, 1.15), (0.20, 1.00),          # ring (curled)
    (0.46, 0.82), (0.47, 1.10), (0.44, 1.00), (0.42, 0.88),          # pinky (curled)
])
_OPEN = _BASE.copy()
for (mcp, pip, dip, tip), (x, tl) in zip([(9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)],
                                          [(-0.02, 2.0), (0.24, 1.9), (0.46, 1.6)]):
    _OPEN[pip] = (x, 1.0 + (tl - 1.0) * 0.50)
    _OPEN[dip] = (x, 1.0 + (tl - 1.0) * 0.78)
    _OPEN[tip] = (x, tl)
_OPEN[1:5] = [(-0.28, 0.20), (-0.55, 0.45), (-0.78, 0.62), (-0.95, 0.75)]


def make_hand(pose: str, wrist, size, angle_deg, side, W, H):
    """Return (21,3) normalised landmarks.  side='Right' or 'Left' (user's hand, mirrored view)."""
    pts = (_BASE if pose == "point" else _OPEN).copy()
    if side == "Left":
        pts[:, 0] *= -1.0
    a = math.radians(angle_deg)                       # + = clockwise on screen
    ca, sa = math.cos(a), math.sin(a)
    out = np.zeros((21, 3))
    for i, (x, f) in enumerate(pts):
        # screen: fingers point up (-y); rotate clockwise by angle
        px = x * ca + f * sa
        py = -(f * ca - x * sa)
        out[i, 0] = (wrist[0] + px * size) / W
        out[i, 1] = (wrist[1] + py * size) / H
    return out


def _smooth(t, a, b):
    x = min(max((t - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


class SyntheticSource:
    """Scripted performance, period 20 s."""
    PERIOD = 20.0

    def __init__(self, W=1280, H=720, seed=3):
        self.W, self.H = W, H
        self.rng = np.random.default_rng(seed)
        self.bg = self._make_bg()
        self.size = 0.135 * H

    def _make_bg(self):
        W, H = self.W, self.H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        base = np.zeros((H, W, 3), np.float32)
        g = 38 + 30 * (1 - y / H)[..., None] * np.array([0.9, 0.95, 1.0], np.float32)
        base[:] = g
        # soft "wall panels" and some texture so refraction is visible
        for k in range(0, W, 160):
            cv2.line(base, (k, 0), (k, H), (52, 56, 60), 2)
        for k in range(0, H, 120):
            cv2.line(base, (0, k), (W, k), (52, 56, 60), 2)
        noise = self.rng.normal(0, 4, (H, W, 1)).astype(np.float32)
        vig = 1.0 - 0.45 * (((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)[..., None]
        img = np.clip((base + noise) * vig, 0, 255).astype(np.uint8)
        cv2.putText(img, "DEMO MODE - synthetic hands", (24, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (150, 150, 150), 2, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------- script
    def hands_at(self, t):
        """-> list of (side, pose, wrist(px), angle_deg) at script time t."""
        W, H, s = self.W, self.H, self.size
        t = t % self.PERIOD
        out = []
        cx, base_y = 0.5 * W, 0.88 * H
        # right hand
        if 1.0 <= t < 16.2:
            a = _smooth(t, 1.0, 1.5)
            pose = "open" if t < 1.45 else "point"
            sep = 0.20 * W
            appr = _smooth(t, 6.0, 8.0)
            hold_sep = _smooth(t, 12.6, 13.0)
            x = cx + sep * (1 - appr) + 0.05 * W * appr + hold_sep * 0.18 * W
            y = base_y - 0.18 * H * appr - hold_sep * 0.28 * H
            ang = (-6 * (1 - appr)) + (-24 * appr) + 40 * hold_sep
            if t > 15.4:
                pose = "open"
            out.append(("Right", pose, (x + 2 * math.sin(t * 3.1), y + 2 * math.cos(t * 2.3)), ang))
        if 3.5 <= t < 16.2:
            pose = "open" if t < 3.9 else "point"
            sep = 0.20 * W
            appr = _smooth(t, 6.0, 8.0)
            hold_sep = _smooth(t, 12.6, 13.0)
            x = cx - sep * (1 - appr) - 0.05 * W * appr - hold_sep * 0.02 * W
            y = base_y - 0.18 * H * appr - hold_sep * 0.28 * H
            ang = (6 * (1 - appr)) + (24 * appr) - 10 * hold_sep + 40 * hold_sep
            if t > 15.4:
                pose = "open"
            out.append(("Left", pose, (x + 2 * math.sin(t * 2.7), y + 2 * math.cos(t * 3.3)), ang))
        return out

    def at(self, t):
        """-> (frame_bgr, TrackResult) for script time t."""
        W, H = self.W, self.H
        img = self.bg.copy()
        obs = []
        for side, pose, wrist, ang in self.hands_at(t):
            lm = make_hand(pose, wrist, self.size, ang, side, W, H)
            lm[:, :2] += self.rng.normal(0, 0.0007, (21, 2))
            self._draw_hand(img, lm)
            obs.append(HandObs(side, 0.97, lm))
        img = cv2.flip(img, 1)        # a real webcam delivers the RAW (un-mirrored) image; the renderer mirrors it
        res = TrackResult(seq=int(t * 1000), frame_ts=t, done_ts=t + 0.012, hands=obs, track_ms=12.0)
        return img, res

    def _draw_hand(self, img, lm):
        W, H = self.W, self.H
        P = (lm[:, :2] * [W, H]).astype(np.int32)
        skin = (120, 150, 205)       # BGR
        shade = (95, 120, 170)
        palm = P[[0, 1, 5, 9, 13, 17]]
        cv2.fillConvexPoly(img, cv2.convexHull(palm), skin, cv2.LINE_AA)
        th = int(self.size * 0.22)
        for chain in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]):
            for a, b in zip(chain[:-1], chain[1:]):
                cv2.line(img, tuple(P[a]), tuple(P[b]), skin, th if chain[0] != 17 else int(th * 0.85), cv2.LINE_AA)
                cv2.line(img, tuple(P[a]), tuple(P[b]), shade, max(2, th // 6), cv2.LINE_AA)
            cv2.circle(img, tuple(P[chain[-1]]), th // 2, skin, -1, cv2.LINE_AA)
