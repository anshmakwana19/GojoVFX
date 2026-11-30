"""Headless preview: runs the scripted demo through the real pipeline + GPU renderer and
saves PNG frames.  Used for development and as a driver-independent smoke test.

    python tools/render_preview.py --times 2.5 5 8 10 13.2 --size 960x540 --quality high
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, moderngl

from gojo_vfx.config import Config
from gojo_vfx.demo import SyntheticSource
from gojo_vfx.pipeline import Pipeline
from gojo_vfx.renderer import Renderer


def make_ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception:
        return moderngl.create_standalone_context(backend="egl", require=330)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", type=float, nargs="+", default=[2.5, 5.0, 8.0, 10.0, 13.1])
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--quality", default="high")
    ap.add_argument("--out", default="/home/claude/previews")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    W, H = (int(x) for x in a.size.lower().split("x"))
    os.makedirs(a.out, exist_ok=True)
    ctx = make_ctx()
    print("GL:", ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"])
    cfg = Config()
    src = SyntheticSource(W, H)
    pipe = Pipeline(cfg, W, H)
    t0 = time.time()
    ren = Renderer(ctx, W, H, a.quality, cfg.render)
    print("renderer built in %.2fs  particles=%d fx=%dx%d" % (time.time() - t0, ren.nP, ren.fw, ren.fh))
    targets = sorted(a.times)
    t, dt, ti, frames = 0.0, 1.0 / a.fps, 0, 0
    t_render = 0.0
    while ti < len(targets):
        frame, res = src.at(t)
        res.frame_ts, res.done_ts = t, t + 0.012
        sc = pipe.step(t, dt, res, t)
        ren.upload_camera(frame)
        t1 = time.time()
        ren.render(sc, cfg.render)
        ctx.finish()
        t_render += time.time() - t1
        frames += 1
        if t >= targets[ti] - 1e-6:
            img = ren.read_output_bgr()
            fn = os.path.join(a.out, f"t{targets[ti]:05.2f}_{sc.state}.png")
            cv2.imwrite(fn, img)
            print("saved", fn, "state", sc.state)
            ti += 1
        t += dt
    print("avg render %.1f ms/frame (software GL, 1 core -- NOT representative of an RTX 4060)" % (t_render / frames * 1000))


if __name__ == "__main__":
    main()
