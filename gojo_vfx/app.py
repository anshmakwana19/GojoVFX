"""Application: argument parsing, window + main loop (GPU), fallback loop (CPU), self-test."""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

import numpy as np

from .config import Config, load_config, write_config
from .pipeline import Pipeline

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(HERE, "config.json")


# ===================================================================================== args
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="run.py", description="Gojo-style RED / BLUE / HOLLOW PURPLE real-time webcam VFX",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python run.py                         live webcam, defaults (1080p request, quality high)
  python run.py --performance           720p, quality medium, lite hand model
  python run.py --camera 1 --res 1280x720 --fps 60
  python run.py --demo                  scripted demo, no webcam needed (tests the GPU path)
  python run.py --selftest              headless GPU benchmark + shader check
  python run.py --diagnose              what runs on CPU / GPU on this machine
  python run.py --list-cameras
""")
    ap.add_argument("--camera", type=int, help="webcam index (default 0)")
    ap.add_argument("--res", help="requested camera resolution, e.g. 1280x720 or 1920x1080")
    ap.add_argument("--fps", type=int, help="requested camera fps")
    ap.add_argument("--quality", choices=["low", "medium", "high", "ultra"])
    ap.add_argument("--performance", action="store_true", help="720p + medium quality + lite hand model")
    ap.add_argument("--window", help="initial window size, e.g. 1600x900")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--fps-cap", type=int, help="cap the render loop (disables vsync), e.g. 60")
    ap.add_argument("--no-vsync", action="store_true")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--demo", action="store_true", help="synthetic hands + background, no webcam / MediaPipe")
    ap.add_argument("--cpu", action="store_true", help="force the CPU fallback renderer")
    ap.add_argument("--selftest", action="store_true", help="headless shader check + GPU benchmark")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--config", default=CONFIG_PATH, help="path to config.json")
    ap.add_argument("--write-config", action="store_true", help="write the default config.json and exit")
    ap.add_argument("--swap-hands", action="store_true", help="swap Left/Right if they come out inverted")
    ap.add_argument("--sensitivity", type=float, help="gesture sensitivity (default 1.0)")
    ap.add_argument("--skeleton", action="store_true", help="start with the hand skeleton overlay on (K toggles)")
    ap.add_argument("--max-seconds", type=float, help="quit automatically after N seconds (for automated tests)")
    return ap.parse_args(argv)


def apply_args(cfg: Config, a):
    if a.camera is not None:
        cfg.camera.index = a.camera
    if a.res:
        w, h = a.res.lower().split("x")
        cfg.camera.width, cfg.camera.height = int(w), int(h)
    if a.fps:
        cfg.camera.fps = a.fps
    if a.performance:
        cfg.camera.width, cfg.camera.height = 1280, 720
        cfg.render.quality = "medium"
        cfg.track.model_complexity = 0
    if a.quality:
        cfg.render.quality = a.quality
    if a.fps_cap:
        cfg.render.fps_cap = a.fps_cap
    if a.no_vsync:
        cfg.render.vsync = False
    if a.no_hud:
        cfg.render.show_hud = False
    if a.swap_hands:
        cfg.track.swap_handedness = not cfg.track.swap_handedness
    if a.sensitivity:
        cfg.gesture.sensitivity = a.sensitivity
    return cfg


# ===================================================================================== sources
class LiveSource:
    """Webcam + MediaPipe tracker thread."""
    mode = "LIVE"

    def __init__(self, cfg):
        from .camera import Camera
        from .tracking import TrackerThread
        c = cfg.camera
        self.cfg = cfg
        self.cam = Camera(c.index, c.width, c.height, c.fps, c.backend, c.fourcc)
        self.tracker = None
        self._TT = TrackerThread
        self.last_seq = -1
        self.W = self.H = 0

    def open(self):
        if not self.cam.open():
            return False
        self.W, self.H = self.cam.width, self.cam.height
        self.cam.start()
        self.tracker = self._TT(self.cam, self.cfg.track, self.cfg.camera.mirror)
        self.tracker.start()
        return True

    def poll(self, now):
        frame, seq, ts = self.cam.latest()
        new = seq != self.last_seq
        self.last_seq = seq
        return (frame if new else None), ts, self.tracker.latest()

    def error(self):
        return self.cam.error or (self.tracker.error if self.tracker else "")

    def stats(self):
        return dict(cam_fps=self.cam.measured_fps, track_ms=self.tracker.avg_ms if self.tracker else 0.0)

    def stop(self):
        if self.tracker:
            self.tracker.stop()
        self.cam.stop()


class DemoSource:
    mode = "DEMO"

    def __init__(self, W=1280, H=720, fixed_dt=None):
        from .demo import SyntheticSource
        self.W, self.H = W, H
        self.src = SyntheticSource(W, H)
        self.t0 = None
        self.next = 0.0
        self.last_res = None
        self.fixed = fixed_dt
        self.sim_t = 0.0

    def open(self):
        return True

    def poll(self, now):
        if self.t0 is None:
            self.t0 = now
        t = (now - self.t0) if self.fixed is None else self.sim_t
        if t >= self.next:
            self.next = t + 1.0 / 30.0
            frame, res = self.src.at(t)
            res.frame_ts, res.done_ts = now, now
            self.last_res = res
            return frame, now, res
        return None, now, self.last_res

    def error(self):
        return ""

    def stats(self):
        return dict(cam_fps=30.0, track_ms=0.0)

    def stop(self):
        pass


# ===================================================================================== GL helpers
def make_window(glfw, cfg, a, W, H, visible=True):
    if not glfw.init():
        raise RuntimeError("glfw.init() failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.VISIBLE, visible)
    glfw.window_hint(glfw.SRGB_CAPABLE, False)
    if a.window:
        ww, wh = (int(x) for x in a.window.lower().split("x"))
    else:
        s = min(1.0, 1280.0 / W, 720.0 / H)
        ww, wh = int(W * s), int(H * s)
    win = glfw.create_window(ww, wh, "Gojo VFX", None, None)
    if not win:
        raise RuntimeError("could not create an OpenGL 3.3 core window (update the GPU driver)")
    glfw.make_context_current(win)
    vsync = cfg.render.vsync and not cfg.render.fps_cap
    glfw.swap_interval(1 if vsync else 0)
    glfw.set_window_aspect_ratio(win, W, H)
    return win


class Stats:
    def __init__(self):
        self.t_last = time.perf_counter()
        self.n = 0
        self.fps = 0.0
        self.ms = 0.0
        self.acc = 0.0

    def tick(self, loop_dt):
        self.n += 1
        self.acc += loop_dt
        now = time.perf_counter()
        if now - self.t_last >= 0.5:
            self.fps = self.n / (now - self.t_last)
            self.ms = self.acc / max(self.n, 1) * 1000.0
            self.n, self.acc, self.t_last = 0, 0.0, now
            return True
        return False


def hud_lines(renderer_name, gl_info, st, src, pipe, quality, mode, W, H, vram, rec, extra=""):
    s = src.stats()
    lat = st.get("lat", 0.0)
    R, L = pipe.R, pipe.L
    def h(x):
        return ("IDX" if x.index_active else ("hand" if x.present else "--"))
    return [
        f"GOJO VFX  [{mode}]  {renderer_name}",
        f"{gl_info}",
        f"FPS {st['fps']:.0f} ({st['ms']:.1f} ms)  cam {s['cam_fps']:.0f}fps {W}x{H}  Q:{quality.upper()}",
        f"track {s['track_ms']:.1f} ms  cam->screen ~{lat:.0f} ms  VRAM ~{vram:.0f} MB",
        f"STATE {pipe.engine.state:<9} R:{h(R)} L:{h(L)} sens {pipe.hands.sens:.1f}",
        extra or "ESC quit  F full  R rec  TAB quality  H hud  K skel  M matte  +/- sens",
    ]


# ===================================================================================== GPU loop
def run_gl(cfg, a, src) -> int:
    import glfw
    import moderngl
    from .hud import make_hud
    from .recorder import Recorder
    from .renderer import QUALITY_ORDER, Renderer, ShaderError

    W, H = src.W, src.H
    win = make_window(glfw, cfg, a, W, H)
    ctx = moderngl.create_context(require=330)
    renderer_name = ctx.info["GL_RENDERER"]
    gl_info = f"{renderer_name}  GL {ctx.info['GL_VERSION'].split()[0]}"
    print("OpenGL:", gl_info)
    if "nvidia" not in renderer_name.lower():
        print("WARNING: OpenGL is NOT running on the NVIDIA GPU (%s)." % renderer_name)
        print("  Windows Settings > System > Display > Graphics > add python.exe > Options > High performance.")
    try:
        ren = Renderer(ctx, W, H, cfg.render.quality, cfg.render)
    except ShaderError as e:
        print(e)
        glfw.destroy_window(win)
        glfw.terminate()
        raise
    ren.mirror = cfg.camera.mirror
    pipe = Pipeline(cfg, W, H)
    keys = deque()
    glfw.set_key_callback(win, lambda w, k, sc, act, m: keys.append(k) if act == glfw.PRESS else None)
    if a.fullscreen:
        _toggle_fullscreen(glfw, win, True)
    rec = Recorder(W, H, fps=30) if a.record else None
    show_hud, show_skel = cfg.render.show_hud, a.skeleton
    t_start = time.perf_counter()
    st_obj, hud_t, last = Stats(), 0.0, time.perf_counter()
    stt = dict(fps=0.0, ms=0.0, lat=0.0)
    display_ts = last
    fs_state = {"on": a.fullscreen, "pos": (100, 100), "size": (1280, 720)}
    print("Running.  ESC / Q quits.  F fullscreen, R record, TAB quality, K skeleton, M matte view, +/- sensitivity.")
    try:
        while not glfw.window_should_close(win):
            glfw.poll_events()
            while keys:
                k = keys.popleft()
                if k in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                    glfw.set_window_should_close(win, True)
                elif k == glfw.KEY_F:
                    fs_state["on"] = _toggle_fullscreen(glfw, win, not fs_state["on"], fs_state)
                elif k == glfw.KEY_H:
                    show_hud = not show_hud
                elif k == glfw.KEY_K:
                    show_skel = not show_skel
                elif k == glfw.KEY_M:
                    ren.dbg = (ren.dbg + 1) % 3
                elif k == glfw.KEY_TAB:
                    nq = QUALITY_ORDER[(QUALITY_ORDER.index(ren.quality) + 1) % len(QUALITY_ORDER)]
                    try:
                        ren.set_quality(nq)
                        cfg.render.quality = nq
                    except ShaderError as e:
                        print(e)
                elif k in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                    pipe.adjust_sensitivity(+0.1)
                elif k in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                    pipe.adjust_sensitivity(-0.1)
                elif k == glfw.KEY_P:
                    os.makedirs("screenshots", exist_ok=True)
                    import cv2
                    fn = time.strftime("screenshots/gojo_%Y%m%d_%H%M%S.png")
                    cv2.imwrite(fn, ren.read_output_bgr())
                    print("saved", fn)
                elif k == glfw.KEY_R:
                    if rec:
                        print("recording saved:", rec.stop())
                        rec = None
                    else:
                        rec = Recorder(W, H, fps=30)
                        print("recording to", rec.path)

            now = time.perf_counter()
            if a.max_seconds and now - t_start > a.max_seconds:
                break
            dt = min(max(now - last, 1e-4), 0.1)
            last = now
            frame, f_ts, tres = src.poll(now)
            if src.error():
                print("ERROR:", src.error())
                break
            if frame is not None:
                ren.upload_camera(frame)
                display_ts = f_ts
            scene = pipe.step(now, dt, tres, display_ts)
            ren.render(scene, cfg.render)
            if rec:
                n = rec.due(now)
                if n > 0:
                    rec.push(ren.read_output_bgr(), n)
            fbw, fbh = glfw.get_framebuffer_size(win)
            if fbw > 0 and fbh > 0:
                if show_hud and now - hud_t > 0.4:
                    hud_t = now
                    stt["lat"] = (time.perf_counter() - display_ts) * 1000.0
                    ren.set_hud_image(make_hud(hud_lines(renderer_name, gl_info, {**stt}, src, pipe, ren.quality,
                                                         src.mode, W, H, ren.vram_mb(), rec is not None),
                                               rec=rec is not None))
                ren.blit_to_screen(fbw, fbh, hud_alpha=0.92 if show_hud else 0.0,
                                   debug_lines=ren.debug_geometry(scene) if show_skel else None)
            glfw.swap_buffers(win)
            if st_obj.tick(dt):
                stt["fps"], stt["ms"] = st_obj.fps, st_obj.ms
                glfw.set_window_title(win, f"Gojo VFX  {st_obj.fps:.0f} fps  [{pipe.engine.state}]")
            cap = cfg.render.fps_cap
            if cap:
                slack = 1.0 / cap - (time.perf_counter() - now)
                if slack > 0.0015:
                    time.sleep(slack - 0.001)
                while time.perf_counter() - now < 1.0 / cap:
                    pass
    finally:
        if rec:
            print("recording saved:", rec.stop())
        src.stop()
        ren.release()
        glfw.terminate()
    return 0


def _toggle_fullscreen(glfw, win, on, state=None):
    mon = glfw.get_primary_monitor()
    mode = glfw.get_video_mode(mon)
    if on:
        if state is not None:
            state["pos"], state["size"] = glfw.get_window_pos(win), glfw.get_window_size(win)
        glfw.set_window_monitor(win, mon, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)
    else:
        p, s = (state or {}).get("pos", (100, 100)), (state or {}).get("size", (1280, 720))
        glfw.set_window_monitor(win, None, p[0], p[1], s[0], s[1], 0)
    return on


# ===================================================================================== CPU loop
def run_cpu(cfg, a, src) -> int:
    import cv2
    from .fallback import CpuRenderer
    from .hud import make_hud
    W, H = src.W, src.H
    ren = CpuRenderer(W, H, cfg.camera.mirror)
    pipe = Pipeline(cfg, W, H)
    print("CPU fallback renderer active (reduced quality).  ESC / Q quits.")
    last, display_ts, st, stt = time.perf_counter(), time.perf_counter(), Stats(), dict(fps=0, ms=0, lat=0)
    frame_keep = None
    try:
        while True:
            now = time.perf_counter()
            dt = min(max(now - last, 1e-4), 0.1)
            last = now
            frame, f_ts, tres = src.poll(now)
            if src.error():
                print("ERROR:", src.error())
                break
            if frame is not None:
                frame_keep, display_ts = frame, f_ts
            if frame_keep is None:
                time.sleep(0.005)
                continue
            scene = pipe.step(now, dt, tres, display_ts)
            out = ren.render(frame_keep, scene)
            if cfg.render.show_hud:
                cv2.putText(out, f"CPU FALLBACK  {stt['fps']:.0f} fps  state {scene.state}  (ESC quits)", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Gojo VFX (CPU fallback)", out)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k in (ord("+"), ord("=")):
                pipe.adjust_sensitivity(0.1)
            if k == ord("-"):
                pipe.adjust_sensitivity(-0.1)
            if st.tick(dt):
                stt["fps"] = st.fps
    finally:
        src.stop()
        cv2.destroyAllWindows()
    return 0


# ===================================================================================== self-test
def run_selftest(cfg, a) -> int:
    """Headless: compile every shader, render the scripted demo, time every frame with glFinish."""
    import cv2
    import glfw
    import moderngl
    from .renderer import Renderer
    W, H = (1920, 1080) if not a.res else tuple(int(x) for x in a.res.lower().split("x"))
    print(f"[selftest] {W}x{H}  quality={cfg.render.quality}")
    win = make_window(glfw, cfg, a, W, H, visible=False)
    ctx = moderngl.create_context(require=330)
    print("[selftest] GL renderer:", ctx.info["GL_RENDERER"])
    t0 = time.perf_counter()
    ren = Renderer(ctx, W, H, cfg.render.quality, cfg.render)
    print(f"[selftest] shaders compiled + GPU buffers allocated in {time.perf_counter() - t0:.2f}s "
          f"(~{ren.vram_mb():.0f} MB VRAM, {ren.nP} particles)")
    from .demo import SyntheticSource
    src = SyntheticSource(W, H)
    pipe = Pipeline(cfg, W, H)
    dt, t, times, snaps = 1 / 30.0, 0.0, [], {}
    n_frames = int(20.0 / dt)                    # one full scripted performance
    for i in range(n_frames):
        frame, res = src.at(t)
        res.frame_ts, res.done_ts = t, t
        ren.upload_camera(frame)
        sc = pipe.step(t, dt, res, t)
        c0 = time.perf_counter()
        ren.render(sc, cfg.render)
        ctx.finish()
        times.append((time.perf_counter() - c0) * 1000.0)
        if sc.state in ("CHARGE",) and "charge" not in snaps and sc.purple.charge > 0.8:
            snaps["charge"] = ren.read_output_bgr()
        if sc.state == "IDLE" and "red_blue" not in snaps and sc.red.amt > .9 and sc.blue.amt > .9:
            snaps["red_blue"] = ren.read_output_bgr()
        t += dt
    arr = np.array(times[30:])
    err = ctx.error
    print(f"[selftest] GPU+submit per frame: avg {arr.mean():.2f} ms  p95 {np.percentile(arr, 95):.2f} ms  "
          f"max {arr.max():.2f} ms   -> {1000 / arr.mean():.0f} fps equivalent (render only, webcam excluded)")
    print(f"[selftest] GL error flag: {err}")
    os.makedirs("screenshots", exist_ok=True)
    for k, v in snaps.items():
        cv2.imwrite(f"screenshots/selftest_{k}.png", v)
    print("[selftest] saved", ", ".join(f"screenshots/selftest_{k}.png" for k in snaps) or "(no snapshots)")
    ren.release()
    glfw.terminate()
    ok = err == "GL_NO_ERROR"
    print("[selftest]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ===================================================================================== main
def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = apply_args(load_config(a.config), a)
    if a.write_config:
        write_config(Config(), a.config)
        print("wrote", a.config)
        return 0
    if a.diagnose:
        from .diagnostics import run_diagnostics
        run_diagnostics(cfg)
        return 0
    if a.list_cameras:
        from .camera import list_cameras
        cams = list_cameras(8, cfg.camera.backend)
        print("index  width x height")
        for i, w, h in cams:
            print(f"{i:>5}  {w} x {h}")
        if not cams:
            print("no cameras found")
        return 0
    if a.selftest:
        try:
            return run_selftest(cfg, a)
        except Exception as e:
            print("[selftest] FAIL:", e)
            return 1
    # ------------------------------------------------------------------ source
    if a.demo:
        w, h = (int(x) for x in (a.res or "1280x720").lower().split("x"))
        src = DemoSource(w, h)
    else:
        src = LiveSource(cfg)
        if not src.open():
            print("\nCould not start the webcam:", src.cam.error)
            print("  * close other apps using the camera (Teams, Zoom, browser tabs)")
            print("  * try another index:  python run.py --list-cameras   then   python run.py --camera 1")
            print("  * try:  python run.py --res 1280x720      (some cameras reject 1080p)")
            print("  * Windows Settings > Privacy & security > Camera > allow desktop apps")
            print("  * no camera at all?  python run.py --demo")
            return 2
        print(f"Camera {cfg.camera.index}: {src.W}x{src.H}  (requested {cfg.camera.width}x{cfg.camera.height})")
    # ------------------------------------------------------------------ renderer
    if a.cpu:
        return run_cpu(cfg, a, src)
    try:
        return run_gl(cfg, a, src)
    except Exception as e:  # shader failure, no GL 3.3, driver problem ...
        from .renderer import ShaderError
        print("\n" + "=" * 70)
        print("GPU renderer unavailable -> falling back to the CPU renderer")
        print("reason:", e if not isinstance(e, ShaderError) else str(e)[:1500])
        print("=" * 70)
        if not a.demo:
            pass
        return run_cpu(cfg, a, src)
