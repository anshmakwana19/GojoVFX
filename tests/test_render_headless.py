"""GPU pipeline tests on a headless OpenGL context (EGL / llvmpipe / any real GPU).

Run:  python -m pytest tests -q
Skipped automatically when no OpenGL 3.3 context can be created.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
from gojo_vfx.config import Config
from gojo_vfx.demo import SyntheticSource
from gojo_vfx.pipeline import Pipeline
from gojo_vfx.renderer import QUALITY, Renderer
from gojo_vfx.scene import Orb, Scene, Shock, Burst, v2


def _ctx():
    for kw in ({}, {"backend": "egl"}):
        try:
            return moderngl.create_standalone_context(require=330, **kw)
        except Exception:
            continue
    pytest.skip("no OpenGL 3.3 context available")


@pytest.fixture(scope="module")
def ctx():
    return _ctx()


def _f16(tex, w, h):
    return np.frombuffer(tex.read(), np.float16).reshape(h, w, 4).astype(np.float32)


def _black_cam(ren):
    ren.upload_camera(np.zeros((ren.H, ren.W, 3), np.uint8) + 30)


@pytest.mark.parametrize("q", list(QUALITY))
def test_every_quality_builds_and_renders(ctx, q):
    ren = Renderer(ctx, 320, 180, q, Config().render)
    _black_cam(ren)
    for i in range(4):
        sc = Scene(t=i / 30, dt=1 / 30, W=320, H=180)
        sc.red = Orb(1, v2(100, 90), 14, 0.5)
        sc.blue = Orb(1, v2(220, 90), 14, 0.5)
        ren.render(sc)
    assert ctx.error == "GL_NO_ERROR"
    assert ren.vram_mb() > 0
    ren.release()


def test_no_nan_or_inf_in_any_float_buffer(ctx):
    """NaN/Inf are invisible on software GL but black-square-of-death on some real drivers."""
    W, H = 480, 270
    cfg = Config()
    ren = Renderer(ctx, W, H, "high", cfg.render)
    src, pipe = SyntheticSource(W, H), Pipeline(cfg, W, H)
    t, dt = 0.0, 1 / 20
    checked = 0
    while t < 14.0:
        fr, res = src.at(t)
        res.frame_ts, res.done_ts = t, t
        sc = pipe.step(t, dt, res, t)
        ren.upload_camera(fr)
        ren.render(sc, cfg.render)
        if abs((t % 0.5)) < dt / 2 or sc.state in ("COLLIDE", "LAUNCH"):
            for name, tex, w, h in (("energy", ren.res["energy"], ren.fw, ren.fh),
                                    ("disp", ren.res["disp_t"], ren.mw, ren.mh),
                                    ("trail", ren.res["trail_t"][ren.hist], ren.fw, ren.fh),
                                    ("bloom0", ren.res["bu"][0], *ren.res["bsize"][0])):
                a = _f16(tex, w, h)
                assert np.isfinite(a).all(), f"non-finite values in {name} at t={t:.2f} state={sc.state}"
            checked += 1
        t += dt
    assert checked > 10
    assert ctx.error == "GL_NO_ERROR"


def _core_centroid(diff):
    """Centroid of the hottest pixels (the white-hot core), robust against embers / clipped glow."""
    g = diff.astype(np.float32).sum(-1)
    m = g >= 0.92 * g.max()
    ys, xs = np.nonzero(m)
    return xs.mean(), ys.mean()


@pytest.mark.parametrize("pos", [(120, 80), (330, 200), (60, 250)])
def test_effect_is_centred_on_requested_pixel(ctx, pos):
    """CPU coordinates (origin top-left, y down) must land on the same pixel in the final image."""
    W, H = 400, 300
    ren = Renderer(ctx, W, H, "medium", Config().render)
    _black_cam(ren)
    for i in range(10):
        sc = Scene(t=i / 30, dt=1 / 30, W=W, H=H)
        sc.red = Orb(1.0, v2(*pos), 18, 0.2)
        ren.render(sc)
    out = ren.read_output_bgr().astype(np.float32)
    ren2 = Renderer(ctx, W, H, "medium", Config().render)
    _black_cam(ren2)
    ren2.render(Scene(t=0, dt=1 / 30, W=W, H=H))
    diff = np.clip(out - ren2.read_output_bgr().astype(np.float32), 0, None)
    cx, cy = _core_centroid(diff)
    assert abs(cx - pos[0]) < 9 and abs(cy - pos[1]) < 9, (cx, cy, pos)
    # red channel (BGR index 2) must dominate overall
    assert diff[..., 2].sum() > 1.3 * diff[..., 0].sum()
    ren.release(); ren2.release()


def test_runtime_quality_switch_is_clean(ctx):
    """TAB at runtime rebuilds every GPU resource: no GL errors, rendering keeps working."""
    ren = Renderer(ctx, 320, 180, "low", Config().render)
    _black_cam(ren)
    for q in ["medium", "high", "ultra", "low", "high"]:
        ren.set_quality(q)
        assert ctx.error == "GL_NO_ERROR", q
        _black_cam(ren)
        for i in range(3):
            sc = Scene(t=i / 30, dt=1 / 30, W=320, H=180)
            sc.purple = Orb(1, v2(160, 90), 16, 0.5)
            ren.render(sc)
        assert ctx.error == "GL_NO_ERROR", q
    assert ren.quality == "high"
    ren.release()


def test_blue_is_blue_and_purple_is_between(ctx):
    W, H = 320, 200
    ren = Renderer(ctx, W, H, "medium", Config().render)
    sums = {}
    for kind in ("red", "blue", "purple"):
        _black_cam(ren)
        for f in ren.res["fbo_mrt"]:
            f.clear(0, 0, 0, 0)
        for i in range(10):
            sc = Scene(t=i / 30, dt=1 / 30, W=W, H=H)
            setattr(sc, kind, Orb(1.0, v2(160, 100), 16, 0.3, form=1.0))
            ren.render(sc)
        o = ren.read_output_bgr().astype(np.float32)
        sums[kind] = o[..., 0].sum() / o[..., 2].sum()          # blue / red
    assert sums["blue"] > 1.5 and sums["red"] < 0.7
    assert sums["red"] < sums["purple"] < sums["blue"] * 1.2


def test_video_is_mirrored_like_a_selfie(ctx):
    W, H = 320, 180
    ren = Renderer(ctx, W, H, "low", Config().render)
    cam = np.zeros((H, W, 3), np.uint8) + 20
    cam[:, :60] = (0, 0, 255)          # RAW camera: red bar on the LEFT edge
    ren.upload_camera(cam)
    ren.render(Scene(t=0, dt=1 / 30, W=W, H=H))
    out = ren.read_output_bgr()
    assert out[90, W - 20, 2] > 150 and out[90, 20, 2] < 60      # shows up on the RIGHT after mirroring
    ren.mirror = False
    ren.render(Scene(t=0, dt=1 / 30, W=W, H=H))
    out = ren.read_output_bgr()
    assert out[90, 20, 2] > 150
    # and the image is not upside-down / channel-swapped: top-left pixel of the bar frame
    cam[:] = 20
    cam[:30, :, :] = (255, 0, 0)       # BGR blue strip at the TOP of the raw image
    ren.mirror = True
    ren.upload_camera(cam)
    ren.render(Scene(t=0, dt=1 / 30, W=W, H=H))
    out = ren.read_output_bgr()
    assert out[10, 160, 0] > 150 and out[170, 160, 0] < 60


def test_projectile_shock_flash_burst_do_not_crash(ctx):
    W, H = 400, 225
    ren = Renderer(ctx, W, H, "high", Config().render)
    _black_cam(ren)
    for i in range(30):
        sc = Scene(t=i / 30, dt=1 / 30, W=W, H=H)
        sc.proj = Orb(1, v2(300 - i * 3, 100), 20, 1.0, vel=v2(1200, 0))
        sc.trail = [(300 - i * 3 - k * 12, 100 + k, k / 45.0) for k in range(40)]
        sc.shocks = [Shock(v2(200, 110), 30 + i * 6, 8, 0.8)]
        sc.flash, sc.flash_pos = 1.0, v2(200, 110)
        sc.bursts = [Burst(v2(200, 110), 0.5, 800)] if i == 5 else []
        sc.conv, sc.conv_target = 0.7, v2(200, 110)
        ren.render(sc)
    out = ren.read_output_bgr()
    assert out.max() > 200 and ctx.error == "GL_NO_ERROR"


def test_particles_actually_spawn_and_move(ctx):
    W, H = 320, 180
    ren = Renderer(ctx, W, H, "medium", Config().render)
    _black_cam(ren)
    for i in range(20):
        sc = Scene(t=i / 30, dt=1 / 30, W=W, H=H)
        sc.red = Orb(1.0, v2(160, 90), 14, 0.8)
        ren.render(sc)
    data = np.frombuffer(ren.res["pbuf"][ren.pcur].read(), np.float32).reshape(-1, 12)
    alive = data[:, 4] > 0
    assert alive.sum() > 100, alive.sum()
    assert np.isfinite(data).all()
    g0 = alive[:ren.bounds[0]].sum()
    assert g0 == alive.sum()           # only the RED group is emitting


def test_particle_brightness_never_compounds(ctx):
    """Regression: per-frame multiplication of stored brightness made BLUE dust blow up to white."""
    W, H = 320, 180
    ren = Renderer(ctx, W, H, "medium", Config().render)
    _black_cam(ren)
    for i in range(90):
        sc = Scene(t=i / 30, dt=1 / 30, W=W, H=H)
        sc.blue = Orb(1.0, v2(160, 90), 14, 1.0)
        sc.red = Orb(1.0, v2(60, 90), 14, 1.0)
        sc.purple = Orb(1.0, v2(260, 90), 14, 1.0, form=1.0)
        ren.render(sc)
    data = np.frombuffer(ren.res["pbuf"][ren.pcur].read(), np.float32).reshape(-1, 12)
    alive = data[:, 4] > 0
    assert alive.sum() > 300
    assert data[alive, 11].max() < 8.0, data[alive, 11].max()          # brightness set at spawn only
    ren.release()
