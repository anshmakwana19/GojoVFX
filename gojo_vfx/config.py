"""All tunable settings in one place.

Every field can be overridden from config.json (next to run.py) -- run
`python run.py --write-config` to create a fully commented-by-name copy -- and a
few of them from the command line.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field


@dataclass
class CameraCfg:
    index: int = 0
    width: int = 1920          # requested; the driver may give you something else
    height: int = 1080
    fps: int = 60              # requested; most laptop webcams deliver 30
    backend: str = "dshow"     # dshow | msmf | any
    fourcc: str = "MJPG"       # MJPG is what unlocks 720p60 / 1080p30 on most webcams
    mirror: bool = True        # selfie view.  Keep True unless you know why not.


@dataclass
class TrackCfg:
    width: int = 640                 # hand tracker runs on a downscaled copy of the frame
    model_complexity: int = 1        # 0 = lite (faster), 1 = full (more stable)
    min_detection: float = 0.55
    min_tracking: float = 0.50
    swap_handedness: bool = False    # set True if your Left/Right come out inverted


@dataclass
class GestureCfg:
    sensitivity: float = 1.0         # >1 = easier to trigger, <1 = stricter (runtime: + / -)
    index_enter: float = 0.58        # "index-only" score needed to switch ON
    index_exit: float = 0.36         # score below which it switches OFF
    enter_time: float = 0.10         # s the score must stay above enter before RED/BLUE ignite
    exit_time: float = 0.14          # s it must stay below exit before they extinguish
    lost_grace: float = 0.30         # s a hand may vanish before its effect is dropped
    tip_min_cutoff: float = 2.2      # One-Euro filter on the fingertip (Hz). Lower = smoother
    tip_beta: float = 0.022          # One-Euro speed coefficient. Higher = less lag when moving
    lm_min_cutoff: float = 1.2       # filter for the other 20 landmarks (hand mask, direction)
    lm_beta: float = 0.012
    prediction: float = 1.0          # lag compensation gain (0 = off)
    max_predict: float = 0.08        # s, hard clamp on extrapolation


@dataclass
class TechCfg:
    core_scale: float = 0.34         # core radius = core_scale * hand size
    anchor_forward: float = 0.40     # core centre sits this many radii beyond the fingertip
    attack: float = 0.16             # s, ignition time constant
    release: float = 0.22            # s, extinguish time constant
    charge_time: float = 3.2         # s of holding for RED/BLUE to reach full intensity
    # --- fusion (distances are in "hand sizes", so they adapt to your distance from the camera)
    d_start: float = 2.6             # convergence streams begin
    d_touch: float = 0.62            # fingertips this close => collision
    touch_hold: float = 0.10         # s they must stay that close
    armed_time: float = 0.35         # s both index fingers must have been up before fusion is possible
    collide_time: float = 0.50
    form_time: float = 0.90
    purple_charge_time: float = 2.6  # s to full charge
    d_release: float = 1.45          # separate hands further than this => launch
    release_hold: float = 0.08
    min_charge_launch: float = 0.12
    cancel_grace: float = 0.55       # s of lost hand tolerated during charge
    cooldown: float = 1.4
    launch_speed: float = 0.95       # screen widths per second
    projectile_life: float = 3.0


@dataclass
class RenderCfg:
    quality: str = "high"            # low | medium | high | ultra
    vsync: bool = True
    fps_cap: int = 0                 # 0 = off.  If >0 vsync is disabled and the loop is capped
    exposure: float = 1.0
    bloom: float = 1.0
    distortion: float = 1.0
    chroma: float = 1.0
    spill: float = 1.0               # light spilling onto skin / surroundings
    energy_gain: float = 1.0
    particle_gain: float = 1.0
    trail_tau: float = 0.055         # s, motion persistence of the energy layers
    show_hud: bool = True


@dataclass
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    track: TrackCfg = field(default_factory=TrackCfg)
    gesture: GestureCfg = field(default_factory=GestureCfg)
    tech: TechCfg = field(default_factory=TechCfg)
    render: RenderCfg = field(default_factory=RenderCfg)


def _merge(obj, data: dict):
    for k, v in data.items():
        if not hasattr(obj, k):
            print(f"[config] ignoring unknown key: {k}")
            continue
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            try:
                setattr(obj, k, type(cur)(v))
            except (TypeError, ValueError):
                print(f"[config] bad value for {k}: {v!r}")


def load_config(path: str | None) -> Config:
    cfg = Config()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            _merge(cfg, json.load(f))
    return cfg


def write_config(cfg: Config, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
