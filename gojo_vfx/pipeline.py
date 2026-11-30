"""Glue: tracker results -> hand states -> technique engine -> Scene."""
from __future__ import annotations

from .hands import HandPipeline, HandState
from .scene import HandPose, Scene
from .techniques import TechniqueEngine


class Pipeline:
    def __init__(self, cfg, W: int, H: int):
        self.cfg, self.W, self.H = cfg, W, H
        self.hands = HandPipeline(cfg, W, H)
        self.engine = TechniqueEngine(cfg, W, H)
        self.R = HandState()
        self.L = HandState()

    def step(self, now: float, dt: float, track_result=None, display_ts: float = 0.0) -> Scene:
        if track_result is not None:
            self.hands.ingest(track_result)
        self.R, self.L = self.hands.tick(now, display_ts or now)
        poses = [HandPose(h.present, h.lm.copy(), h.size) for h in (self.R, self.L)]
        return self.engine.update(dt, self.R, self.L, poses)

    def adjust_sensitivity(self, delta: float):
        self.hands.sens = float(min(2.5, max(0.3, self.hands.sens + delta)))
        return self.hands.sens
