"""Plain data handed from the logic layer to the renderers.

Coordinates: render-resolution pixels, origin TOP-left, y down (same as the
webcam image / MediaPipe).  The renderers convert to their own conventions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


def v2(x=0.0, y=0.0):
    return np.array([x, y], dtype=np.float64)


@dataclass
class Orb:
    amt: float = 0.0              # 0..1 visibility envelope
    pos: np.ndarray = field(default_factory=v2)
    radius: float = 40.0          # core radius in px
    charge: float = 0.0           # 0..1 "how long has it been held"
    vel: np.ndarray = field(default_factory=v2)   # px/s
    form: float = 1.0             # purple only: 0..1 formation progress


@dataclass
class Shock:
    pos: np.ndarray
    radius: float                 # current radius px
    thick: float                  # ring half-thickness px
    amp: float                    # 0..1 strength (already faded)
    color: tuple = (1.0, 0.7, 1.0)


@dataclass
class Burst:
    pos: np.ndarray
    prob: float                   # 0..1 fraction of the burst pool to ignite this frame
    speed: float                  # px/s
    color: tuple = (1.0, 0.6, 1.0)


@dataclass
class HandPose:
    present: bool = False
    lm: np.ndarray = field(default_factory=lambda: np.zeros((21, 2)))
    size: float = 100.0


@dataclass
class Scene:
    t: float = 0.0
    dt: float = 1 / 60
    W: int = 1280
    H: int = 720
    red: Orb = field(default_factory=Orb)
    blue: Orb = field(default_factory=Orb)
    purple: Orb = field(default_factory=Orb)
    proj: Orb = field(default_factory=Orb)
    proj_dir: np.ndarray = field(default_factory=lambda: v2(1, 0))
    trail: List[tuple] = field(default_factory=list)      # (x, y, age_seconds), newest first
    trail_life: float = 1.0
    conv: float = 0.0
    conv_target: np.ndarray = field(default_factory=v2)
    flash: float = 0.0
    flash_pos: np.ndarray = field(default_factory=v2)
    shocks: List[Shock] = field(default_factory=list)
    bursts: List[Burst] = field(default_factory=list)
    hands: List[HandPose] = field(default_factory=lambda: [HandPose(), HandPose()])  # [right, left]
    state: str = "IDLE"
