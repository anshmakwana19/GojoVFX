"""Render one effect in isolation (developer tool for tuning visuals).

    python tools/orb_lab.py red blue purple --charge 0.3 --size 1280x720
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, moderngl
from gojo_vfx.config import Config
from gojo_vfx.demo import SyntheticSource, make_hand
from gojo_vfx.renderer import Renderer
from gojo_vfx.scene import Scene, HandPose, Orb, Shock, v2
from tools.render_preview import make_ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="+")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--charge", type=float, default=0.3)
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--quality", default="high")
    ap.add_argument("--crop", type=int, default=420)
    ap.add_argument("--out", default="/home/claude/previews/lab.png")
    a = ap.parse_args()
    W, H = (int(x) for x in a.size.lower().split("x"))
    ctx = make_ctx(); cfg = Config()
    ren = Renderer(ctx, W, H, a.quality, cfg.render)
    src = SyntheticSource(W, H)
    size = 0.135 * H
    R = 0.3 * size * (1 + 0.3 * a.charge)
    tiles = []
    for kind in a.kinds:
        ren.hist = 0
        for f in ren.res["fbo_mrt"]: f.clear(0, 0, 0, 0)
        img = src.bg.copy()
        tip = np.array([0.5 * W, 0.42 * H])
        side = "Left" if kind == "blue" else "Right"
        lm = make_hand("point", (tip[0] - 0.32 * size * (-1 if side == "Right" else 1) * 0, tip[1] + 1.92 * size), size, 0, side, W, H)
        wrist = np.array([tip[0] + 0.32 * size * (1 if side == "Right" else -1) * -1 * -1, tip[1] + 1.92 * size])
        # place wrist so that landmark 8 is at tip
        lm = make_hand("point", wrist, size, 0, side, W, H)
        off = tip - lm[8, :2] * [W, H]
        lm[:, 0] += off[0] / W; lm[:, 1] += off[1] / H
        src._draw_hand(img, lm)
        frame = cv2.flip(img, 1)
        ren.upload_camera(frame)
        lmpx = lm[:, :2] * [W, H]
        for i in range(a.frames):
            sc = Scene(t=i / 30.0, dt=1 / 30.0, W=W, H=H)
            sc.hands = [HandPose(True, lmpx, size), HandPose()]
            pos = lmpx[8] + np.array([0, -R * 0.4])
            ch = a.charge
            if kind == "red": sc.red = Orb(1.0, pos, R, ch)
            elif kind == "blue": sc.blue = Orb(1.0, pos, R, ch)
            elif kind == "purple": sc.purple = Orb(1.0, pos, R * 1.4, ch, form=1.0)
            elif kind == "proj":
                sc.proj = Orb(1.0, pos + [250, 0], R * 1.2, 1.0, vel=v2(1500, 0))
                sc.trail = [(pos[0] + 250 - k * 30, pos[1], k / 45.0) for k in range(0, 40)]
            ren.render(sc, cfg.render)
        out = ren.read_output_bgr()
        cx, cy = int(pos[0]), int(pos[1]); h = a.crop // 2
        if kind == "proj": cx -= 120
        x0, y0 = max(0, cx - h), max(0, cy - h)
        tiles.append(out[y0:y0 + a.crop, x0:x0 + a.crop].copy())
        print(kind, "done")
    cv2.imwrite(a.out, np.hstack(tiles))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
