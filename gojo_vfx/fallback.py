"""CPU fallback renderer (OpenCV + NumPy only).

Used automatically when OpenGL 3.3 is unavailable or a shader fails to compile (or with --cpu).
It consumes the SAME Scene as the GPU renderer, so tracking, gestures and the fusion state machine
are identical; only the look is simpler: layered radial plasma with rotating noise, branching
bolts, CPU particles, bloom pyramid, local lens/haze distortion.  Expect 20-40 FPS at 960 px wide.
All colours here are BGR.
"""
from __future__ import annotations

import cv2
import numpy as np

from .scene import Scene

FIRE = [(0, (0, 0, 0)), (.35, (.02, 0, .55)), (.8, (.035, .05, 1)), (1.5, (.09, .26, 1)), (2.7, (.58, .78, 1))]
ICE = [(0, (.12, .02, 0)), (.35, (.75, .12, .03)), (.8, (1, .45, .05)), (1.4, (1, .85, .2)), (2.6, (1, .97, .88))]
VIOLET = [(0, (.14, 0, .04)), (.35, (.75, .02, .3)), (.8, (1, .1, .62)), (1.4, (.95, .22, 1)), (2.7, (1, .86, 1))]
TINT = {"red": (.05, .08, 1.0), "blue": (1.0, .55, .15), "purple": (1.0, .25, .75)}


def _ramp(h, stops):
    xs = [s[0] for s in stops]
    out = np.stack([np.interp(h, xs, [s[1][c] for s in stops]) for c in range(3)], -1).astype(np.float32)
    return out * (0.3 + h)[..., None]


class CpuRenderer:
    name = "CPU fallback (OpenCV/NumPy)"

    def __init__(self, W, H, mirror=True, target_w=800):
        self.W, self.H, self.mirror = W, H, mirror
        self.s = min(1.0, target_w / W)
        self.w, self.h = int(W * self.s) // 2 * 2, int(H * self.s) // 2 * 2
        rng = np.random.default_rng(1)
        n = rng.random((256, 256)).astype(np.float32)
        acc = np.zeros_like(n)
        for k, a in enumerate((1, 2, 4, 8)):
            acc += cv2.resize(cv2.GaussianBlur(rng.random((256 // a * 1 + 8, 256 // a * 1 + 8)).astype(np.float32),
                                               (0, 0), 1.2), (256, 256)) / (k + 1)
        self.noise = (acc - acc.min()) / (acc.max() - acc.min())
        self.N = 2600
        self.pos = np.zeros((self.N, 2), np.float32)
        self.vel = np.zeros((self.N, 2), np.float32)
        self.life = np.zeros(self.N, np.float32)
        self.maxl = np.ones(self.N, np.float32)
        self.col = np.zeros((self.N, 3), np.float32)
        self.rng = rng
        self.ms = 0.0

    # ------------------------------------------------------------------ pieces
    def _turb(self, size, ang, scale):
        M = cv2.getRotationMatrix2D((128, 128), ang, scale)
        M[:, 2] += (size / 2 - 128, size / 2 - 128)
        return cv2.warpAffine(self.noise, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def _orb(self, E, c, R, amt, ch, kind, t, form=1.0):
        R = max(R * self.s, 3.0)
        half = int(R * 4)
        x0, y0 = int(c[0] * self.s) - half, int(c[1] * self.s) - half
        size = 2 * half
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + size, self.w), min(y0 + size, self.h)
        if xb <= xa or yb <= ya:
            return
        ys, xs = np.mgrid[y0:y0 + size, x0:x0 + size].astype(np.float32)
        px, py = (xs - c[0] * self.s) / R, (ys - c[1] * self.s) / R
        r = np.sqrt(px * px + py * py) + 1e-4
        n1 = self._turb(size, t * 55.0, size / (R * 5.0) * 1.0)
        n2 = self._turb(size, -t * 80.0 + 40, size / (R * 9.0))
        nc = np.clip((n1 - .5) * 2.4 + .5, 0, 1)
        bound = 1.0 + 0.3 * (n2 - .5) * 2
        dens = np.clip((bound - r) / (bound * .4), 0, 1)
        dens = dens * dens * (3 - 2 * dens)
        stops = {"red": FIRE, "blue": ICE, "purple": VIOLET}[kind]
        heat = dens * (.45 + 1.3 * nc) * (1 + .75 * ch) * (.7 + .5 * form)
        col = _ramp(heat, stops) * 1.5
        white = (5 + 5 * ch) * np.exp(-r * r * 14)
        col += white[..., None] * np.array([.7, .85, 1.0] if kind != "blue" else [1.0, .95, .8], np.float32)
        if kind == "blue":                       # spiral arms
            ang = np.arctan2(py, px)
            arm = (.5 + .5 * np.cos(ang * 3 - 3.0 * t + 2.4 * np.log(r))) ** 3
            col += (arm * np.clip((r - .6) / .4, 0, 1) * np.clip((3 - r) / 1.2, 0, 1) * (.5 + n1) * 1.6)[..., None] \
                * np.array([1.0, .6, .15], np.float32)
        corona = np.exp(-r * 1.7) * (.35 + .4 * n2) * (.9 + .6 * ch)
        col += corona[..., None] * np.array(TINT[kind], np.float32) * .8
        col *= amt * np.clip((4 - r) / 1.5, 0, 1)[..., None]
        sub = col[ya - y0:yb - y0, xa - x0:xb - x0]
        np.maximum(E[ya:yb, xa:xb], sub, out=E[ya:yb, xa:xb])
        # branching bolts
        rs = np.random.RandomState(int(t * (10 + 6 * ch)) * 7 + {"red": 1, "blue": 2, "purple": 3}[kind])
        cx, cy = c[0] * self.s, c[1] * self.s
        bcol = tuple(float(v) for v in (np.array(TINT[kind]) * .6 + .4) * 1.7 * amt)
        nb = 3 + int(ch * 2) + (2 if kind == "purple" else 0)
        for _ in range(nb):
            a = rs.uniform(0, 6.283)
            pts = [(cx, cy)]
            d = np.array([np.cos(a), np.sin(a)])
            L = R * rs.uniform(1.3, 2.5)
            for k in range(1, 9):
                d = d + rs.normal(0, .22, 2)
                d /= np.linalg.norm(d)
                pts.append((cx + d[0] * L * k / 8, cy + d[1] * L * k / 8))
                if k == 4 and rs.rand() < .7:     # fork
                    f = np.array([pts[-1], (pts[-1][0] + d[1] * L * .4 + rs.normal(0, 3), pts[-1][1] - d[0] * L * .4)])
                    cv2.polylines(E, [f.astype(np.int32)], False, bcol, 1, cv2.LINE_AA)
            cv2.polylines(E, [np.array(pts, np.int32)], False, bcol, 1, cv2.LINE_AA)

    def _emit(self, c, R, rate, tint, dt, speed, buoy=0.0):
        n = int(rate * dt + self.rng.random())
        idx = np.where(self.life <= 0)[0][:n]
        if len(idx) == 0:
            return
        a = self.rng.random(len(idx)) * 6.283
        r = R * self.s * (0.9 + .6 * self.rng.random(len(idx)))
        self.pos[idx, 0] = c[0] * self.s + np.cos(a) * r
        self.pos[idx, 1] = c[1] * self.s + np.sin(a) * r
        sp = speed * self.s * (.3 + self.rng.random(len(idx)) ** 2)
        self.vel[idx, 0] = np.cos(a) * sp
        self.vel[idx, 1] = np.sin(a) * sp - buoy * self.s
        self.maxl[idx] = self.life[idx] = .35 + self.rng.random(len(idx)) * 1.1
        self.col[idx] = np.array(tint, np.float32) * (1 + 2 * self.rng.random((len(idx), 1)))

    def _particles(self, E, dt):
        al = self.life > 0
        if not al.any():
            return
        self.life[al] -= dt
        self.vel[al] *= np.exp(-1.3 * dt)
        self.pos[al] += self.vel[al] * dt
        al = self.life > 0
        ix, iy = self.pos[al, 0].astype(int), self.pos[al, 1].astype(int)
        ok = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        f = (self.life[al] / self.maxl[al])[:, None]
        np.add.at(E, (iy[ok], ix[ok]), (self.col[al] * f)[ok] * 0.9)

    def _distort(self, img, c, R, kind, amt, t):
        R = R * self.s
        half = int(R * 5)
        x0, y0 = int(c[0] * self.s) - half, int(c[1] * self.s) - half
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + 2 * half, self.w), min(y0 + 2 * half, self.h)
        if xb - xa < 4 or yb - ya < 4:
            return
        ys, xs = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        vx, vy = xs - c[0] * self.s, ys - c[1] * self.s
        r = np.sqrt(vx * vx + vy * vy) / R + 1e-4
        if kind == "red":                          # heat shimmer
            f = amt * np.clip((5 - r) / 4, 0, 1) * np.clip(r - .3, 0, 1)
            dx = np.sin(ys * .35 - t * 14 + xs * .1) * R * .12 * f
            dy = np.cos(xs * .3 + t * 11) * R * .06 * f
        else:                                      # lens: sample from further out
            prof = (r / (r * r + .35)) * np.clip((7 - r) / 5, 0, 1) * R * (.5 if kind == "blue" else .75) * amt
            dx, dy = vx / (r * R) * prof, vy / (r * R) * prof
        roi = img[ya:yb, xa:xb]
        img[ya:yb, xa:xb] = cv2.remap(roi, xs - xa + dx, ys - ya + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # ------------------------------------------------------------------ frame
    def render(self, frame_bgr: np.ndarray, sc: Scene) -> np.ndarray:
        t, dt = sc.t, sc.dt
        base = cv2.resize(frame_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.mirror:
            base = cv2.flip(base, 1)
        img = base.astype(np.float32) / 255.0
        for orb, kind in ((sc.red, "red"), (sc.blue, "blue"), (sc.purple, "purple"), (sc.proj, "purple")):
            if orb.amt > .01:
                self._distort(img, orb.pos, orb.radius, "blue" if kind == "blue" else ("red" if kind == "red" else "purple"),
                              orb.amt, t)
        E = np.zeros((self.h, self.w, 3), np.float32)
        lights = []
        for orb, kind, rate, spd, bu in ((sc.red, "red", 260, 260, 90), (sc.blue, "blue", 240, 150, 0),
                                         (sc.purple, "purple", 420, 340, 0), (sc.proj, "purple", 500, 400, 0)):
            if orb.amt > .01:
                self._orb(E, orb.pos, orb.radius, orb.amt, orb.charge, kind, t, orb.form)
                self._emit(orb.pos, orb.radius, rate * orb.amt * (1 + sc.conv * 1.2), TINT[kind], dt, spd * orb.radius / 40, bu)
                lights.append((orb.pos, orb.radius * 3.2, orb.amt * .6, TINT[kind]))
        if len(sc.trail) > 1:
            pts = [(x * self.s, y * self.s, a) for x, y, a in sc.trail]
            for (x0, y0, a0), (x1, y1, a1) in zip(pts[:-1], pts[1:]):
                f = max(0.0, 1 - a0 / sc.trail_life)
                w = max(1, int(sc.proj.radius * self.s * 1.3 * f))
                cv2.line(E, (int(x0), int(y0)), (int(x1), int(y1)), tuple(float(v * f * 2.2) for v in TINT["purple"]), w,
                         cv2.LINE_AA)
        for b in sc.bursts:
            self.life[:] = 0
            n = int(self.N * min(b.prob, 1.0))
            a = self.rng.random(n) * 6.283
            sp = b.speed * self.s * (self.rng.random(n) ** 2 + .05)
            self.pos[:n] = np.array([b.pos[0] * self.s, b.pos[1] * self.s])
            self.vel[:n, 0], self.vel[:n, 1] = np.cos(a) * sp, np.sin(a) * sp
            self.maxl[:n] = self.life[:n] = .5 + self.rng.random(n) * 1.2
            self.col[:n] = np.array(b.color[::-1], np.float32) * 1.4
        self._particles(E, dt)
        for s in sc.shocks:
            r = int(max(s.radius * self.s, 1))
            cv2.circle(E, (int(s.pos[0] * self.s), int(s.pos[1] * self.s)), r,
                       tuple(float(v * s.amp * 2.5) for v in s.color[::-1]), max(1, int(s.thick * self.s)), cv2.LINE_AA)
        if sc.flash > .02:
            cx, cy = int(sc.flash_pos[0] * self.s), int(sc.flash_pos[1] * self.s)
            fl = np.zeros((self.h, self.w), np.float32)
            cv2.circle(fl, (cx, cy), int(.09 * self.h), 1.0, -1)
            fl = cv2.GaussianBlur(fl, (0, 0), .06 * self.h)
            E += (fl * sc.flash * 6)[..., None] * np.array([1, .8, 1], np.float32)
        E = cv2.GaussianBlur(E, (3, 3), 0)
        # bloom pyramid
        bloom, lvl = np.zeros_like(E), E
        for wgt in (.14, .16, .18, .16):
            lvl = cv2.pyrDown(lvl)
            bloom += cv2.resize(cv2.GaussianBlur(lvl, (0, 0), 2), (self.w, self.h)) * wgt
        # coloured light spill on the footage
        lit = img
        for pos, rad, inten, tint in lights:
            cx, cy, rr = pos[0] * self.s, pos[1] * self.s, rad * self.s
            x0, y0 = max(int(cx - rr * 2), 0), max(int(cy - rr * 2), 0)
            x1, y1 = min(int(cx + rr * 2), self.w), min(int(cy + rr * 2), self.h)
            if x1 > x0 and y1 > y0:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                fall = 1.0 / (1.0 + ((xx - cx) ** 2 + (yy - cy) ** 2) / rr ** 2)
                lit[y0:y1, x0:x1] *= 1 + (inten * 0.9 * fall ** 1.5)[..., None] * np.array(tint, np.float32)
        hdr = lit ** 2.2 + E + bloom * .55
        pk = hdr.max(-1, keepdims=True)
        a = .72
        m = np.where(pk < a, pk, a + (1 - a) * (pk - a) / ((pk - a) + (1 - a)))
        out = hdr * (m / np.maximum(pk, 1e-4))
        out = out + (np.clip((pk - 3) / 9, 0, 1) * .85) * (out.max(-1, keepdims=True) - out)
        out = np.clip(out, 0, 1) ** (1 / 2.2)
        return (out * 255).astype(np.uint8)
