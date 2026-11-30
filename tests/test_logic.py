"""Logic tests (no GPU, no camera): gestures, hysteresis, fusion state machine."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from gojo_vfx.config import Config
from gojo_vfx.demo import SyntheticSource, make_hand
from gojo_vfx.hands import index_only_score
from gojo_vfx.pipeline import Pipeline


def run_script(t_end=20.0, W=1280, H=720, fps=60, cam_fps=30):
    cfg = Config()
    src = SyntheticSource(W, H)
    pipe = Pipeline(cfg, W, H)
    log, states, t, next_cam = [], [], 0.0, 0.0
    res = None
    while t < t_end:
        if t >= next_cam:
            _, res = src.at(t)
            res.frame_ts, res.done_ts = t, t + 0.012
            pipe.hands.ingest(res)
            next_cam += 1.0 / cam_fps
        pipe.R, pipe.L = pipe.hands.tick(t, t)
        from gojo_vfx.scene import HandPose
        poses = [HandPose(h.present, h.lm.copy(), h.size) for h in (pipe.R, pipe.L)]
        sc = pipe.engine.update(1.0 / fps, pipe.R, pipe.L, poses)
        if not states or states[-1][1] != sc.state:
            states.append((round(t, 2), sc.state))
        log.append((t, sc))
        t += 1.0 / fps
    return log, states


def test_pose_scores():
    W, H = 1280, 720
    p = make_hand("point", (600, 600), 100, 0, "Right", W, H) * [W, H, W]
    o = make_hand("open", (600, 600), 100, 0, "Right", W, H) * [W, H, W]
    assert index_only_score(p)[0] > 0.9
    assert index_only_score(o)[0] < 0.1          # open palm must NOT trigger
    # rotation invariance
    for ang in (-90, -45, 45, 90, 135):
        q = make_hand("point", (600, 400), 100, ang, "Left", W, H) * [W, H, W]
        assert index_only_score(q)[0] > 0.85, ang


def test_full_sequence():
    log, states = run_script()
    names = [s for _, s in states]
    print(states)
    for needed in ("CONVERGE", "COLLIDE", "FUSION", "CHARGE", "LAUNCH", "COOLDOWN"):
        assert needed in names, (needed, names)
    order = [n for n in names if n in ("CONVERGE", "COLLIDE", "FUSION", "CHARGE", "LAUNCH", "COOLDOWN")]
    assert order.index("COLLIDE") < order.index("FUSION") < order.index("CHARGE") < order.index("LAUNCH")
    # RED comes first, then BLUE
    t_red = next(t for t, sc in log if sc.red.amt > 0.5)
    t_blue = next(t for t, sc in log if sc.blue.amt > 0.5)
    assert 1.2 < t_red < 2.4 and t_red < t_blue and 3.6 < t_blue < 5.0, (t_red, t_blue)
    # fusion must trigger exactly once per performance (cool-down / re-arm works)
    assert names.count("COLLIDE") == 1, names
    # open-hand phases must not light RED/BLUE
    assert all(sc.red.amt < 0.05 for t, sc in log if 1.0 < t < 1.3)


def test_projectile_direction_and_exit():
    log, states = run_script()
    launch = [sc for _, sc in log if sc.state == "LAUNCH"]
    assert launch
    first = next(sc for sc in launch if sc.proj.amt > 0.5)
    d = first.proj_dir
    assert abs(np.linalg.norm(d) - 1.0) < 1e-6
    # it must leave the frame -> impact -> proj amt 0
    assert any(sc.proj.amt == 0.0 and sc.state == "LAUNCH" for sc in launch)
    assert any(len(sc.shocks) > 0 for sc in launch)


def test_no_false_fusion_without_arming():
    """Two index fingers appearing right next to each other must not fuse."""
    cfg = Config(); W, H = 1280, 720
    pipe = Pipeline(cfg, W, H)
    from gojo_vfx.tracking import HandObs, TrackResult
    from gojo_vfx.scene import HandPose
    t, states = 0.0, set()
    while t < 4:
        l1 = make_hand("point", (610, 600), 100, 8, "Right", W, H)
        l2 = make_hand("point", (670, 600), 100, -8, "Left", W, H)
        pipe.hands.ingest(TrackResult(int(t * 1000), t, t + 0.01, [HandObs("Right", .9, l1), HandObs("Left", .9, l2)]))
        pipe.R, pipe.L = pipe.hands.tick(t, t)
        sc = pipe.engine.update(1 / 30, pipe.R, pipe.L, [HandPose(), HandPose()])
        states.add(sc.state); t += 1 / 30
    assert "COLLIDE" not in states and "FUSION" not in states, states


def test_label_swap_resolved_by_position():
    """MediaPipe sometimes reports both hands as 'Right'; position must resolve it."""
    cfg = Config(); W, H = 1280, 720
    pipe = Pipeline(cfg, W, H)
    from gojo_vfx.tracking import HandObs, TrackResult
    r = make_hand("point", (900, 600), 100, 0, "Right", W, H)
    l = make_hand("point", (350, 600), 100, 0, "Left", W, H)
    for k in range(10):
        t = k / 30
        pipe.hands.ingest(TrackResult(k, t, t + 0.01, [HandObs("Right", .9, r), HandObs("Right", .9, l)]))
    R, L = pipe.hands.tick(0.31, 0.31)
    assert R.present and L.present
    assert R.tip[0] > L.tip[0]


def test_lost_hand_recovers():
    log, _ = run_script()
    # at t=16.5 hands have left; everything must be dark again
    late = [sc for t, sc in log if 19.0 < t < 19.9]
    assert all(sc.red.amt < 0.01 and sc.blue.amt < 0.01 and sc.proj.amt == 0 for sc in late)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-x", "-s", "-q"]))
