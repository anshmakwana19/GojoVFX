"""Turns raw per-frame hand detections into stable, gesture-aware HandStates.

Responsibilities
  * decide which detection is the user's Right / Left hand (label + position + continuity)
  * One-Euro smoothing of the fingertip (low lag) and of the other landmarks
  * hand-size-adaptive "only the index finger is up" detection with hysteresis
  * short-gap tolerance (lost_grace) and lag compensation (extrapolation)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .filters import OneEuro
from .tracking import HandObs, TrackResult

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def _unit(v, fallback=(0.0, -1.0)):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array(fallback, dtype=np.float64)


def finger_extension(P: np.ndarray, finger: str) -> float:
    """0 = curled, 1 = fully extended.  P is (21,3) in pixels.  Rotation invariant."""
    mcp, pip, dip, tip = (P[i] for i in FINGERS[finger])
    wrist = P[0]
    ratio = np.linalg.norm(tip - wrist) / (np.linalg.norm(mcp - wrist) + 1e-6)
    s_ratio = float(np.clip((ratio - 1.30) / (1.80 - 1.30), 0.0, 1.0))
    a, b = _unit(mcp - pip, (0, 1)), _unit(tip - pip, (0, -1))
    s_ang = float(np.clip((-float(np.dot(a, b)) - 0.25) / (0.95 - 0.25), 0.0, 1.0))
    return 0.5 * s_ratio + 0.5 * s_ang


def index_only_score(P: np.ndarray):
    """Returns (score 0..1, index_ext, max_other_ext)."""
    idx = finger_extension(P, "index")
    oth = max(finger_extension(P, f) for f in ("middle", "ring", "pinky"))
    return min(idx, 1.0 - oth), idx, oth


@dataclass
class HandState:
    present: bool = False
    index_active: bool = False
    tip: np.ndarray = field(default_factory=lambda: np.zeros(2))      # lag-compensated fingertip (px, y down)
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))      # px / s
    dir: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0]))   # unit vector, finger direction
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(2))
    size: float = 100.0
    lm: np.ndarray = field(default_factory=lambda: np.zeros((21, 2)))
    score: float = 0.0
    lost_for: float = 0.0


class HandSlot:
    def __init__(self, name, gcfg, H):
        self.name, self.g = name, gcfg
        k = 1080.0 / max(H, 1)               # filter speed terms were tuned in 1080p px/s
        self.tip_f = OneEuro(gcfg.tip_min_cutoff, gcfg.tip_beta * k, 5.0)
        self.lm_f = OneEuro(gcfg.lm_min_cutoff, gcfg.lm_beta * k, 5.0)
        self.reset()

    def reset(self):
        self.tip_f.reset()
        self.lm_f.reset()
        self.seen_at = -1e9
        self.last_ts = 0.0
        self.active = False
        self.score = 0.0
        self.above = self.below = 0.0
        self.size = 0.0
        self.dir = np.array([0.0, -1.0])
        self.tip = np.zeros(2)
        self.vel = np.zeros(2)
        self.lm = np.zeros((21, 2))
        self.wrist = np.zeros(2)
        self.valid = False


class HandPipeline:
    def __init__(self, cfg, W: int, H: int):
        self.cfg, self.g, self.W, self.H = cfg, cfg.gesture, W, H
        self.slots = {"Right": HandSlot("Right", self.g, H), "Left": HandSlot("Left", self.g, H)}
        self.last_seq = -2
        self.sens = 1.0 * cfg.gesture.sensitivity

    # --------------------------------------------------------------- helpers
    def _px(self, obs: HandObs) -> np.ndarray:
        return obs.lm * np.array([self.W, self.H, self.W])

    def _assign(self, obs, now):
        """Return {slot_name: HandObs}."""
        if not obs:
            return {}
        diag = float(max(self.W, self.H))

        def cont_cost(o, slot_name):
            s = self.slots[slot_name]
            if not s.valid or now - s.seen_at > 0.7:
                return 0.0
            d = np.linalg.norm(self._px(o)[0, :2] - s.wrist) / diag
            return min(d * 3.0, 1.5)

        def lab_cost(o, slot_name):
            return 0.0 if o.label == slot_name else 0.8

        if len(obs) == 1:
            o = obs[0]
            cR = lab_cost(o, "Right") + cont_cost(o, "Right")
            cL = lab_cost(o, "Left") + cont_cost(o, "Left")
            return {"Right": o} if cR <= cL else {"Left": o}
        a, b = sorted(obs, key=lambda o: o.score, reverse=True)[:2]
        ax, bx = a.lm[0, 0], b.lm[0, 0]
        # mirrored view: the user's RIGHT hand is on the right side of the screen
        pos1 = 0.0 if ax >= bx else 0.9        # a=Right, b=Left
        pos2 = 0.0 if bx >= ax else 0.9        # a=Left,  b=Right
        c1 = lab_cost(a, "Right") + lab_cost(b, "Left") + pos1 + cont_cost(a, "Right") + cont_cost(b, "Left")
        c2 = lab_cost(a, "Left") + lab_cost(b, "Right") + pos2 + cont_cost(a, "Left") + cont_cost(b, "Right")
        return {"Right": a, "Left": b} if c1 <= c2 else {"Left": a, "Right": b}

    # ------------------------------------------------------------------ ingest
    def ingest(self, res: TrackResult):
        if res.seq == self.last_seq:
            return
        self.last_seq = res.seq
        assigned = self._assign(res.hands, res.done_ts)
        for name, s in self.slots.items():
            o = assigned.get(name)
            if o is None:
                continue
            P = self._px(o)
            t = res.frame_ts
            first = not s.valid
            if first or res.done_ts - s.seen_at > self.g.lost_grace * 2.0:
                s.tip_f.reset()
                s.lm_f.reset()
                s.active, s.above, s.below, s.score = False, 0.0, 0.0, 0.0
                first = True
            dt = 0.033 if first else max(min(t - s.last_ts, 0.2), 1e-3)
            P2 = P[:, :2]
            s.lm = s.lm_f(P2, t)
            s.tip = s.tip_f(P2[8], t)
            vel = s.tip_f.velocity
            s.vel = vel.copy() if first else 0.6 * s.vel + 0.4 * vel
            s.wrist = s.lm[0]
            raw_size = float(np.linalg.norm(P2[9] - P2[0]))
            s.size = raw_size if s.size <= 0 or first else s.size + (raw_size - s.size) * 0.25
            d = _unit(s.lm[8] - s.lm[6])
            s.dir = _unit(d if first else 0.7 * s.dir + 0.3 * d)
            # ---- gesture with hysteresis (time-based so it is frame-rate independent)
            raw, _, _ = index_only_score(P)
            s.score = raw if first else s.score + (raw - s.score) * 0.55
            enter = min(self.g.index_enter / max(self.sens, 0.2), 0.95)
            exit_ = min(self.g.index_exit / max(self.sens, 0.2), 0.9)
            conf_ok = o.score >= 0.55
            if not s.active:
                s.above = s.above + dt if (s.score > enter and conf_ok) else 0.0
                if s.above >= self.g.enter_time:
                    s.active, s.below = True, 0.0
            else:
                s.below = s.below + dt if s.score < exit_ else 0.0
                if s.below >= self.g.exit_time:
                    s.active, s.above = False, 0.0
            s.last_ts, s.seen_at, s.valid = t, res.done_ts, True

    # -------------------------------------------------------------------- tick
    def tick(self, now: float, display_ts: float):
        out = []
        for name in ("Right", "Left"):
            s = self.slots[name]
            lost = now - s.seen_at
            present = s.valid and lost < self.g.lost_grace
            if s.valid and not present and s.active:
                s.active = False
            st = HandState(present=present, lost_for=max(lost, 0.0))
            if s.valid:
                pred = 0.0
                if present:
                    pred = float(np.clip(display_ts - s.last_ts, 0.0, self.g.max_predict)) * self.g.prediction
                st.tip = s.tip + s.vel * pred
                st.vel, st.dir, st.wrist, st.size = s.vel.copy(), s.dir.copy(), s.wrist.copy(), max(s.size, 20.0)
                st.lm = s.lm + s.vel * pred           # same lag compensation as the fingertip
                st.score = s.score
                st.index_active = s.active and present
            out.append(st)
        return out[0], out[1]
