"""GPU renderer (ModernGL / OpenGL 3.3 core).

Pass order per frame
  1  particle simulation          transform feedback, ping-pong buffers          (GPU)
  2  hand matte                   capsule SDF from the 21 landmarks, half-res     (GPU)
  3  distortion map               lens / heat haze / shock refraction, half-res   (GPU)
  4  trail history decay          energy(t) = max(energy(t-1)*decay, fresh)       (GPU)
  5  procedural energy fields     RED / BLUE / PURPLE / projectile / rings        (GPU, MRT, MAX blend)
  6  particles                    instanced velocity-stretched sprites, additive  (GPU)
  7  multi-scale bloom            Karis 13-tap down chain + tent-filter up chain  (GPU)
  8  composite                    refracted footage + light spill + bloom + tone  (GPU)
The only CPU->GPU transfer per frame is the webcam image (one glTexSubImage2D).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import moderngl

from . import shaders as SH
from .scene import Scene

QUALITY = {
    #           particles  fbm  bloom  fx_scale  disp_div
    "low":    dict(particles=24000,  fbm=3, bloom=4, fx=0.50, div=3),
    "medium": dict(particles=48000,  fbm=4, bloom=5, fx=0.75, div=2),
    "high":   dict(particles=96000,  fbm=5, bloom=6, fx=1.00, div=2),
    "ultra":  dict(particles=180000, fbm=5, bloom=6, fx=1.00, div=2),
}
QUALITY_ORDER = ["low", "medium", "high", "ultra"]
PSTRIDE = 48                                    # 3 x vec4
GROUP_FRAC = (0.24, 0.26, 0.24, 0.20)           # red, blue, purple, projectile; burst = rest


def _set(prog, **kw):
    """Set uniforms, silently skipping ones the GLSL compiler optimised away."""
    for k, v in kw.items():
        try:
            u = prog[k]
        except KeyError:
            continue
        if isinstance(v, np.ndarray):
            flat = np.ascontiguousarray(v, dtype="f4").ravel()
            need = u.array_length * u.dimension
            u.write(flat[:need].tobytes())
        elif isinstance(v, (tuple, list)):
            u.value = tuple(v)
        elif isinstance(v, bool):
            u.value = int(v)
        elif isinstance(v, int):
            u.value = v
        else:
            u.value = float(v)


class ShaderError(RuntimeError):
    pass


class Renderer:
    def __init__(self, ctx: moderngl.Context, W: int, H: int, quality="high", rcfg=None):
        self.ctx, self.W, self.H = ctx, int(W), int(H)
        self.rc = rcfg
        self.quality = quality
        self.res = {}
        self.dbg = 0
        self.mirror = True
        self.burst_queue = []
        self._prev = {}
        self.frame_no = 0
        self.gpu_ms = 0.0
        # tiny permanent FBO: bound before any release so moderngl never re-binds a deleted framebuffer
        self._safe_tex = ctx.texture((4, 4), 4)
        self._safe_fbo = ctx.framebuffer(color_attachments=[self._safe_tex])
        self._build(quality)

    # ===================================================================== resources
    def _compile(self, name, vs, fs, **kw):
        fbm = QUALITY[self.quality]["fbm"]
        fs = fs.replace(SH.HEADER, SH.HEADER + f"#define FBM_OCT {fbm}\n", 1)
        try:
            return self.ctx.program(vertex_shader=vs, fragment_shader=fs, **kw)
        except Exception as e:
            dump = f"shader_error_{name}.txt"
            try:
                with open(dump, "w", encoding="utf-8") as f:
                    f.write(f"{e}\n\n---- fragment source (line numbers match the driver message) ----\n")
                    for i, ln in enumerate(fs.splitlines(), 1):
                        f.write(f"{i:4d}: {ln}\n")
            except OSError:
                dump = "(could not write dump)"
            raise ShaderError(f"shader '{name}' failed to compile/link (source dumped to {dump}):\n{e}") from e

    def _tex(self, w, h, comps=4, dtype="f2", linear=True):
        t = self.ctx.texture((max(1, int(w)), max(1, int(h))), comps, dtype=dtype)
        t.filter = (moderngl.LINEAR, moderngl.LINEAR) if linear else (moderngl.NEAREST, moderngl.NEAREST)
        t.repeat_x = t.repeat_y = False
        return t

    def _build(self, quality):
        ctx = self.ctx
        self._release()
        self.quality = quality
        q = QUALITY[quality]
        self.S = q["fx"]
        self.fw = max(16, int(round(self.W * self.S / 2)) * 2)
        self.fh = max(16, int(round(self.H * self.S / 2)) * 2)
        self.mw, self.mh = max(8, self.fw // q["div"]), max(8, self.fh // q["div"])
        R = self.res

        R["quad"] = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        # ---- programs
        P = {}
        P["red"] = self._compile("field_red", SH.VS_QUAD, SH.FIELD_RED)
        P["blue"] = self._compile("field_blue", SH.VS_QUAD, SH.FIELD_BLUE)
        P["purple"] = self._compile("field_purple", SH.VS_QUAD, SH.FIELD_PURPLE)
        P["ring"] = self._compile("field_ring", SH.VS_QUAD, SH.FIELD_RING)
        P["trail"] = self._compile("field_trail", SH.VS_QUAD, SH.FIELD_TRAIL)
        P["decay"] = self._compile("decay", SH.FS_FULL_VS, SH.FS_DECAY)
        P["mask"] = self._compile("hand_mask", SH.FS_FULL_VS, SH.HAND_MASK)
        P["disp"] = self._compile("distort", SH.FS_FULL_VS, SH.DISTORT)
        P["down"] = self._compile("bloom_down", SH.FS_FULL_VS, SH.BLOOM_DOWN)
        P["up"] = self._compile("bloom_up", SH.FS_FULL_VS, SH.BLOOM_UP)
        P["comp"] = self._compile("composite", SH.FS_FULL_VS, SH.COMPOSITE)
        P["blit"] = self._compile("blit", SH.BLIT, SH.BLIT_FS)
        P["lines"] = self._compile("lines", SH.LINES_VS, SH.LINES_FS)
        try:
            P["pupd"] = ctx.program(vertex_shader=SH.PARTICLE_UPDATE.replace(
                SH.HEADER, SH.HEADER + f"#define FBM_OCT {q['fbm']}\n", 1), varyings=["out_a", "out_b", "out_c"])
            P["pdraw"] = ctx.program(vertex_shader=SH.PARTICLE_VS, fragment_shader=SH.PARTICLE_FS)
        except Exception as e:
            raise ShaderError(f"particle shaders failed:\n{e}") from e
        R["prog"] = P
        qv = R["quad"]
        R["vao"] = {k: ctx.vertex_array(P[k], [(qv, "2f", "in_pos")])
                    for k in ("red", "blue", "purple", "ring", "trail", "decay", "mask", "disp", "down", "up",
                              "comp", "blit")}
        # ---- textures / framebuffers
        R["cam"] = ctx.texture((self.W, self.H), 3, dtype="f1")
        R["cam"].swizzle = "BGR1"
        R["cam"].filter = (moderngl.LINEAR, moderngl.LINEAR)
        R["cam"].repeat_x = R["cam"].repeat_y = False
        R["cam"].write(np.zeros((self.H, self.W, 3), np.uint8).tobytes())
        R["trail_t"] = [self._tex(self.fw, self.fh), self._tex(self.fw, self.fh)]
        R["energy"] = self._tex(self.fw, self.fh)
        R["fbo_mrt"] = [ctx.framebuffer(color_attachments=[R["trail_t"][i], R["energy"]]) for i in range(2)]
        R["fbo_energy"] = ctx.framebuffer(color_attachments=[R["energy"]])
        for f in R["fbo_mrt"]:
            f.clear(0, 0, 0, 0)
        self.hist = 0
        self._prev = {}
        R["disp_t"] = self._tex(self.mw, self.mh, 4, "f2")
        R["disp_f"] = ctx.framebuffer(color_attachments=[R["disp_t"]])
        R["mask_t"] = self._tex(self.mw, self.mh, 4, "f2")
        R["mask_f"] = ctx.framebuffer(color_attachments=[R["mask_t"]])
        # bloom chain
        L = q["bloom"]
        R["bd"], R["bu"], R["bd_f"], R["bu_f"], R["bsize"] = [], [], [], [], []
        w, h = self.fw, self.fh
        for i in range(L):
            w, h = max(2, w // 2), max(2, h // 2)
            R["bsize"].append((w, h))
            td, tu = self._tex(w, h), self._tex(w, h)
            R["bd"].append(td)
            R["bu"].append(tu)
            R["bd_f"].append(ctx.framebuffer(color_attachments=[td]))
            R["bu_f"].append(ctx.framebuffer(color_attachments=[tu]))
        R["out"] = self._tex(self.W, self.H, 4, "f1")
        R["out_f"] = ctx.framebuffer(color_attachments=[R["out"]])
        # ---- particles
        n = int(q["particles"] // 4) * 4
        self.nP = n
        e = [int(n * sum(GROUP_FRAC[:i + 1])) for i in range(4)]
        self.bounds = tuple(e)
        self.gsize = [e[0], e[1] - e[0], e[2] - e[1], e[3] - e[2], n - e[3]]
        init = np.zeros((n, 12), dtype="f4")
        init[:, 5] = 1.0
        R["pbuf"] = [ctx.buffer(init.tobytes()), ctx.buffer(init.tobytes())]
        R["pupd_vao"] = [ctx.vertex_array(P["pupd"], [(R["pbuf"][i], "4f 4f 4f", "in_a", "in_b", "in_c")])
                         for i in range(2)]
        R["pdraw_vao"] = [ctx.vertex_array(P["pdraw"], [(qv, "2f", "in_corner"),
                                                         (R["pbuf"][i], "4f 4f 4f /i", "in_a", "in_b", "in_c")])
                          for i in range(2)]
        self.pcur = 0
        # ---- hud + debug
        R["hud"] = ctx.texture((640, 180), 4, dtype="f1")
        R["hud"].filter = (moderngl.LINEAR, moderngl.LINEAR)
        R["hud"].write(np.zeros((180, 640, 4), np.uint8).tobytes())
        R["dbg_vbo"] = ctx.buffer(reserve=8192 * 8, dynamic=True)
        R["dbg_vao"] = ctx.vertex_array(P["lines"], [(R["dbg_vbo"], "2f", "in_pos")])
        R["blit_vao_hud"] = R["vao"]["blit"]
        # scratch arrays
        self._Epos = np.zeros((5, 4), "f4")
        self._Epar = np.zeros((5, 4), "f4")
        self._Ecol = np.zeros((5, 4), "f4")
        self._tr = np.zeros((40, 4), "f4")

    def vram_mb(self) -> float:
        total = 0

        def walk(o):
            nonlocal total
            if isinstance(o, (list, tuple)):
                for x in o:
                    walk(x)
            elif isinstance(o, dict):
                for x in o.values():
                    walk(x)
            elif isinstance(o, moderngl.Texture):
                total += o.width * o.height * o.components * (2 if o.dtype == "f2" else 1)
            elif isinstance(o, moderngl.Buffer):
                total += o.size
        walk(self.res)
        return total / (1024.0 * 1024.0)

    def set_quality(self, quality):
        if quality != self.quality:
            self._build(quality)

    def _release(self):
        # moderngl remembers the bound framebuffer; never leave it pointing at one we are about to delete
        if getattr(self, "_safe_fbo", None) is not None:
            self._safe_fbo.use()

        def rel(o):
            if isinstance(o, (list, tuple)):
                for x in o:
                    rel(x)
            elif isinstance(o, dict):
                for x in o.values():
                    rel(x)
            elif hasattr(o, "release"):
                try:
                    o.release()
                except Exception:
                    pass
        rel(self.res)
        self.res = {}

    def release(self):
        self._release()
        for o in (getattr(self, "_safe_fbo", None), getattr(self, "_safe_tex", None)):
            if o is not None:
                try:
                    o.release()
                except Exception:
                    pass
        self._safe_fbo = self._safe_tex = None
        # leave the context bound to the default framebuffer, not to something we just deleted
        try:
            fb = self.ctx.screen or self.ctx.detect_framebuffer(0)
            fb.use()
        except Exception:
            pass

    # ===================================================================== helpers
    def fxp(self, p):
        return (float(p[0]) * self.S, (self.H - float(p[1])) * self.S)

    def fxv(self, v):
        return (float(v[0]) * self.S, -float(v[1]) * self.S)

    def upload_camera(self, frame: np.ndarray):
        if frame.shape[0] != self.H or frame.shape[1] != self.W:
            import cv2
            frame = cv2.resize(frame, (self.W, self.H))
        self.res["cam"].write(np.ascontiguousarray(frame))

    def _draw_quad(self, key, center, half, fbo_size):
        P, V = self.res["prog"][key], self.res["vao"][key]
        _set(P, res=fbo_size, q_center=center, q_half=half)
        V.render(moderngl.TRIANGLE_STRIP)

    def _full(self, key, **uni):
        P, V = self.res["prog"][key], self.res["vao"][key]
        _set(P, **uni)
        V.render(moderngl.TRIANGLE_STRIP)

    # ===================================================================== frame
    def render(self, sc: Scene, rc=None):
        rc = rc or self.rc
        ctx, R, P = self.ctx, self.res, self.res["prog"]
        S, fw, fh = self.S, self.fw, self.fh
        t = sc.t % 997.0
        dt = sc.dt
        self.frame_no += 1
        gain = float(rc.energy_gain) if rc else 1.0

        # ------------------------------------------------------------- 1. particles
        # bind a complete FBO first: on headless / surfaceless contexts the default framebuffer is incomplete
        R["fbo_energy"].use()
        self._sim_particles(sc, rc)

        # ------------------------------------------------------------- 2. hand matte
        lm = np.zeros((42, 2), "f4")
        hsz, hon = [1.0, 1.0], [0.0, 0.0]
        for i, hp in enumerate(sc.hands[:2]):
            if hp.present:
                hon[i] = 1.0
                hsz[i] = hp.size * S
                lm[i * 21:(i + 1) * 21, 0] = hp.lm[:, 0] * S
                lm[i * 21:(i + 1) * 21, 1] = (self.H - hp.lm[:, 1]) * S
        R["mask_f"].use()
        R["mask_f"].clear(0, 0, 0, 0)
        if hon[0] + hon[1] > 0:
            ctx.disable(moderngl.BLEND)
            self._full("mask", res=(self.mw, self.mh), full=(fw, fh), lm=lm, hsz=tuple(hsz), hon=tuple(hon))

        # ------------------------------------------------------------- 3. distortion
        trn, tr_w = self._build_trail(sc)
        d_a = np.zeros((4, 4), "f4")
        d_b = np.zeros((4, 4), "f4")
        for i, orb in enumerate((sc.red, sc.blue, sc.purple, sc.proj)):
            if orb.amt > 0.004:
                x, y = self.fxp(orb.pos)
                d_a[i] = (x, y, orb.radius * S, orb.amt)
                d_b[i] = (orb.charge, orb.form, 0, 0)
        d_w = np.zeros((8, 4), "f4")
        d_w2 = np.zeros((8, 4), "f4")
        nw = 0
        for s in sc.shocks[:8]:
            x, y = self.fxp(s.pos)
            d_w[nw] = (x, y, s.radius * S, 26.0 * S * s.amp)
            d_w2[nw] = (max(4.0, s.thick * S * 2.2), 0, 0, 0)
            nw += 1
        active = (d_a[:, 3].max() > 0.004) or nw > 0 or (trn > 1 and sc.proj.amt > 0.01) or (trn > 1)
        R["disp_f"].use()
        R["disp_f"].clear(0, 0, 0, 0)
        if active:
            ctx.disable(moderngl.BLEND)
            tr_amt = 1.0 if trn > 1 else 0.0
            self._full("disp", res=(self.mw, self.mh), full=(fw, fh), time=t,
                       strength=float(rc.distortion if rc else 1.0), d_a=d_a, d_b=d_b, d_w=d_w, d_w2=d_w2, n_w=nw,
                       tr=self._tr, tr_n=trn, tr_w=tr_w, tr_life=sc.trail_life, tr_amt=tr_amt)

        # ------------------------------------------------------------- 4. history decay
        prev = self.hist
        cur = 1 - prev
        tau = float(rc.trail_tau) if rc else 0.055
        decay = math.exp(-dt / max(tau, 1e-3))
        R["fbo_mrt"][cur].use()
        ctx.viewport = (0, 0, fw, fh)
        ctx.disable(moderngl.BLEND)
        R["trail_t"][prev].use(0)
        self._full("decay", prev=0, decay=decay)

        # ------------------------------------------------------------- 5. fields (MAX blend, MRT)
        ctx.enable(moderngl.BLEND)
        ctx.blend_equation = moderngl.MAX
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        common = dict(time=t, gain=gain)
        for key, orb, seed in (("red", sc.red, 0.31), ("blue", sc.blue, 1.7)):
            if orb.amt > 0.004:
                cpos = np.array(self.fxp(orb.pos))
                rad = max(orb.radius * S, 2.0)
                prev = self._prev.get(key)
                n = 1
                if prev is not None:                       # sub-frame stamping => continuous motion smear
                    n = int(min(8, max(1, math.ceil(float(np.linalg.norm(cpos - prev)) / max(rad * 0.35, 2.0)))))
                else:
                    prev = cpos
                self._prev[key] = cpos
                for k in range(1, n + 1):
                    c = prev + (cpos - prev) * (k / n)
                    _set(P[key], f_radius=rad, f_amt=orb.amt, f_charge=orb.charge, f_form=1.0, f_seed=seed,
                         f_detail=1.0 if k == n else 0.0, **common)
                    self._draw_quad(key, tuple(c), (rad * 4.5, rad * 4.5), (fw, fh))
            else:
                self._prev.pop(key, None)
        if sc.purple.amt > 0.004:
            o = sc.purple
            c = self.fxp(o.pos)
            rad = max(o.radius * S, 2.0)
            _set(P["purple"], f_radius=rad, f_amt=o.amt, f_charge=o.charge, f_form=o.form, f_seed=4.2, f_detail=1.0,
                 **common)
            self._draw_quad("purple", c, (rad * 4.8, rad * 4.8), (fw, fh))
        if sc.proj.amt > 0.004:
            o = sc.proj
            c = self.fxp(o.pos)
            rad = max(o.radius * S, 2.0)
            _set(P["purple"], f_radius=rad, f_amt=o.amt, f_charge=1.0, f_form=1.0, f_seed=7.7, f_detail=1.0, **common)
            self._draw_quad("purple", c, (rad * 4.8, rad * 4.8), (fw, fh))
        if trn > 1:
            xs, ys = self._tr[:trn, 0], self._tr[:trn, 1]
            m = tr_w * 8.0
            x0, x1 = max(0.0, xs.min() - m), min(float(fw), xs.max() + m)
            y0, y1 = max(0.0, ys.min() - m), min(float(fh), ys.max() + m)
            if x1 > x0 and y1 > y0:
                _set(P["trail"], tr=self._tr, tr_n=trn, tr_w=tr_w, tr_life=sc.trail_life, tr_amt=1.0, **common)
                self._draw_quad("trail", ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2), (fw, fh))
        for s in sc.shocks[:8]:
            if s.amp < 0.01:
                continue
            c = self.fxp(s.pos)
            rr, th = s.radius * S, max(2.0, s.thick * S)
            _set(P["ring"], sh_r=rr, sh_th=th, sh_amp=s.amp, sh_col=s.color, sh_mode=0, **common)
            h = min(rr + th * 7.0, 2.0 * max(fw, fh))
            self._draw_quad("ring", c, (h, h), (fw, fh))
        if sc.flash > 0.01:
            c = self.fxp(sc.flash_pos)
            rr = 0.10 * fh
            _set(P["ring"], sh_r=rr, sh_th=1.0, sh_amp=min(sc.flash, 2.0) * 0.8, sh_col=(1.0, 0.72, 1.0), sh_mode=1, **common)
            self._draw_quad("ring", c, (rr * 4.0, rr * 4.0), (fw, fh))

        # ------------------------------------------------------------- 6. particles (additive)
        R["fbo_energy"].use()
        ctx.viewport = (0, 0, fw, fh)
        ctx.blend_equation = moderngl.FUNC_ADD
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        _set(P["pdraw"], res=(fw, fh), stretch=0.006 * S, pgain=float(rc.particle_gain if rc else 1.0),
             pscale=(self.H / 1080.0) * S)
        R["pdraw_vao"][self.pcur].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.nP)
        ctx.disable(moderngl.BLEND)
        self.hist = cur

        # ------------------------------------------------------------- 7. bloom
        nb = len(R["bd"])
        src = R["energy"]
        for i in range(nb):
            R["bd_f"][i].use()
            w, h = R["bsize"][i]
            ctx.viewport = (0, 0, w, h)
            src.use(0)
            sw, sh = (fw, fh) if i == 0 else R["bsize"][i - 1]
            self._full("down", src=0, texel=(1.0 / sw, 1.0 / sh), first=1 if i == 0 else 0)
            src = R["bd"][i]
        wts = [0.10, 0.12, 0.14, 0.14, 0.12, 0.10]
        for i in range(nb - 1, -1, -1):
            R["bu_f"][i].use()
            w, h = R["bsize"][i]
            ctx.viewport = (0, 0, w, h)
            R["bd"][i].use(0)
            if i < nb - 1:
                R["bu"][i + 1].use(1)
                lw, lh = R["bsize"][i + 1]
                self._full("up", hi=0, lo=1, texel_lo=(1.0 / lw, 1.0 / lh), w_hi=wts[i], has_lo=1)
            else:
                self._full("up", hi=0, lo=1, texel_lo=(1.0, 1.0), w_hi=wts[i], has_lo=0)

        # ------------------------------------------------------------- 8. composite
        R["out_f"].use()
        ctx.viewport = (0, 0, self.W, self.H)
        L_pos = np.zeros((5, 4), "f4")
        L_col = np.zeros((5, 4), "f4")
        sp = float(rc.spill) if rc else 1.0

        def light(i, orb, col, mult, rad_mul=3.2):
            if orb.amt > 0.004:
                L_pos[i] = (orb.pos[0], self.H - orb.pos[1], max(orb.radius, 8.0) * rad_mul,
                            orb.amt * mult * (0.7 + 0.9 * orb.charge))
                L_col[i] = (*col, 0)
        light(0, sc.red, (1.0, 0.10, 0.05), 0.55)
        light(1, sc.blue, (0.15, 0.45, 1.0), 0.55)
        light(2, sc.purple, (0.75, 0.22, 1.0), 0.75, 4.0)
        light(3, sc.proj, (0.75, 0.22, 1.0), 0.7, 4.0)
        if sc.flash > 0.01:
            L_pos[4] = (sc.flash_pos[0], self.H - sc.flash_pos[1], 0.30 * self.H, min(sc.flash, 2.0) * 0.5)
            L_col[4] = (1.0, 0.75, 1.0, 0)
        nb_ = len(R["bd"])
        R["cam"].use(0)
        R["disp_t"].use(1)
        R["energy"].use(2)
        R["bu"][0].use(3)
        R["bd"][min(3, nb_ - 1)].use(4)
        R["mask_t"].use(5)
        _set(P["comp"], cam=0, disp=1, energy=2, bloom=3, wide=4, hmask=5, res=(self.W, self.H), time=t,
             exposure=float(rc.exposure if rc else 1.0), bloom_gain=0.55 * float(rc.bloom if rc else 1.0),
             spill_gain=sp, chroma_gain=float(rc.chroma if rc else 1.0), mirror=1.0 if self.mirror else 0.0,
             dbg=float(self.dbg), L_pos=L_pos, L_col=L_col, flash=float(sc.flash),
             flash_pos=(sc.flash_pos[0], self.H - sc.flash_pos[1]))
        R["vao"]["comp"].render(moderngl.TRIANGLE_STRIP)

    # ===================================================================== particles
    def _sim_particles(self, sc: Scene, rc):
        ctx, R, P = self.ctx, self.res, self.res["prog"]
        S = self.S
        E_pos, E_par, E_col = self._Epos, self._Epar, self._Ecol
        E_pos[:] = 0
        E_par[:] = 0
        E_col[:] = 0
        conv = sc.conv
        pscale = (self.H / 1080.0) * S
        pg = float(rc.particle_gain) if rc else 1.0

        def setE(i, orb, rate, col, br, power):
            x, y = self.fxp(orb.pos)
            vx, vy = self.fxv(orb.vel)
            E_pos[i] = (x, y, vx, vy)
            lam = rate / max(self.gsize[i], 1) if orb.amt > 0.01 else 0.0
            E_par[i] = (lam, max(orb.radius * S, 2.0), power, 0.0)
            E_col[i] = (*col, br)

        setE(0, sc.red, 700 * sc.red.amt * (0.6 + 0.8 * sc.red.charge) * (1 + 1.4 * conv), (1.0, 0.08, 0.03), 0.9,
             0.5 + 0.7 * sc.red.charge)
        setE(1, sc.blue, 700 * sc.blue.amt * (0.6 + 0.8 * sc.blue.charge) * (1 + 1.4 * conv), (0.15, 0.55, 1.0), 0.9,
             0.5 + 0.7 * sc.blue.charge)
        setE(2, sc.purple, 1300 * sc.purple.amt * (0.5 + sc.purple.charge), (0.62, 0.18, 1.0), 1.2,
             0.4 + 1.0 * sc.purple.charge)
        setE(3, sc.proj, 1800 * sc.proj.amt, (0.7, 0.2, 1.0), 1.3, 1.0)
        # burst pool
        b_pos, b_prob, b_speed, b_col = (0.0, 0.0), 0.0, 0.0, (1.0, 0.6, 1.0)
        self.burst_queue.extend(sc.bursts)
        if self.burst_queue:
            b = self.burst_queue.pop(0)
            b_pos, b_prob, b_speed, b_col = self.fxp(b.pos), b.prob, b.speed * S, b.color
        tx, ty = self.fxp(sc.conv_target)
        _set(P["pupd"], dt=float(sc.dt), time=float(sc.t % 997.0), pscale=pscale, frame=int(self.frame_no & 0x7FFFFFFF),
             bounds=self.bounds,
             E_pos=E_pos, E_par=E_par, E_col=E_col, tgt=(tx, ty, conv, 0.0),
             burst=(b_pos[0], b_pos[1], b_prob, b_speed), burst_col=(*b_col, 1.0))
        src, dst = self.pcur, 1 - self.pcur
        R["pupd_vao"][src].transform(R["pbuf"][dst], mode=moderngl.POINTS, vertices=self.nP)
        self.pcur = dst

    # ===================================================================== trail buffer
    def _build_trail(self, sc: Scene):
        pts = sc.trail[:40]
        n = len(pts)
        tr_w = max(2.0, sc.proj.radius * self.S * 0.80)
        if n < 2:
            self._tr[:] = 0
            return 0, tr_w
        arc = 0.0
        px, py = None, None
        for i, (x, y, age) in enumerate(pts):
            fx, fy = self.fxp((x, y))
            if px is not None:
                arc += math.hypot(fx - px, fy - py)
            self._tr[i] = (fx, fy, age, arc)
            px, py = fx, fy
        return n, tr_w

    # ===================================================================== output
    def blit_to_screen(self, win_w, win_h, hud_alpha=0.0, debug_lines=None):
        ctx, R, P = self.ctx, self.res, self.res["prog"]
        scr = ctx.screen
        scr.use()
        ctx.disable(moderngl.BLEND)
        ctx.viewport = (0, 0, win_w, win_h)
        scr.clear(0.0, 0.0, 0.0, 1.0)
        ar = self.W / self.H
        vw = min(win_w, int(win_h * ar))
        vh = min(win_h, int(win_w / ar))
        vx, vy = (win_w - vw) // 2, (win_h - vh) // 2
        ctx.viewport = (vx, vy, vw, vh)
        R["out"].use(0)
        _set(P["blit"], tex=0, alpha=1.0, rect=(-1.0, -1.0, 1.0, 1.0))
        R["vao"]["blit"].render(moderngl.TRIANGLE_STRIP)
        if debug_lines is not None and len(debug_lines[0]) > 0:
            ctx.enable(moderngl.BLEND)
            ctx.blend_equation = moderngl.FUNC_ADD
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            lines, pts = debug_lines
            _set(P["lines"], res=(self.W, self.H))
            for arr, mode, colr in ((lines, moderngl.LINES, (0.2, 1.0, 0.4, 0.9)),
                                    (pts, moderngl.POINTS, (1.0, 0.9, 0.2, 1.0))):
                if len(arr):
                    data = np.asarray(arr, "f4").ravel()[:8192 * 2]
                    R["dbg_vbo"].write(data.tobytes())
                    _set(P["lines"], color=colr)
                    ctx.enable(moderngl.PROGRAM_POINT_SIZE)
                    R["dbg_vao"].render(mode, vertices=len(data) // 2)
            ctx.disable(moderngl.BLEND)
        if hud_alpha > 0.0:
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.enable(moderngl.BLEND)
            ctx.blend_equation = moderngl.FUNC_ADD
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            hw, hh = 640 * 0.9, 180 * 0.9
            x0, y1 = -1.0 + 24.0 / win_w * 2, 1.0 - 24.0 / win_h * 2
            R["hud"].use(0)
            _set(P["blit"], tex=0, alpha=hud_alpha,
                 rect=(x0, y1 - hh / win_h * 2, x0 + hw / win_w * 2, y1))
            R["vao"]["blit"].render(moderngl.TRIANGLE_STRIP)
            ctx.disable(moderngl.BLEND)

    def set_hud_image(self, rgba: np.ndarray):
        """rgba: (180, 640, 4) uint8, row 0 = top."""
        self.res["hud"].write(np.ascontiguousarray(rgba[::-1]).tobytes())

    def read_output_bgr(self) -> np.ndarray:
        data = self.res["out_f"].read(components=3, alignment=1)
        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.H, self.W, 3)
        return np.ascontiguousarray(arr[::-1, :, ::-1])   # flip rows (GL origin) and RGB->BGR

    def debug_geometry(self, sc: Scene):
        """Hand skeleton + fingertip anchors, in output pixels (GL y-up)."""
        chains = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20),
                  (5, 9, 13, 17, 0)]
        lines, pts = [], []
        for hp in sc.hands:
            if not hp.present:
                continue
            P = hp.lm.copy()
            P[:, 1] = self.H - P[:, 1]
            for ch in chains:
                for a, b in zip(ch[:-1], ch[1:]):
                    lines += [P[a], P[b]]
            pts.append(P[8])
        return lines, pts
