"""Technique state machine: RED, BLUE and the HOLLOW PURPLE fusion sequence.

Fusion states (the five phases of the spec map 1:1 onto these):
    IDLE      RED / BLUE live independently.  Both index fingers up + approaching => convergence streams
    CONVERGE  (phase 1) fingertip distance < d_start; streams intensify toward the midpoint
    COLLIDE   (phase 2) fingertips touched: orbs slide together, flash, shockwave, branching bolts
    FUSION    (phase 3) violet / magenta mass forms, centre goes white
    CHARGE    (phase 4) purple keeps growing while the hands stay together
    LAUNCH    (phase 5) hands separated: projectile flies along the inferred direction
    IMPACT    projectile reached the frame edge: flash, shockwaves, lingering particles
    FIZZLE    fusion aborted (hand lost / separated too early)
    COOLDOWN  fusion disabled until the cool-down elapsed AND the hands were separated again
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .filters import approach, smoothstep
from .hands import HandState
from .scene import Burst, Orb, Scene, Shock, v2

PURPLE_COL = (0.85, 0.35, 1.0)


class Emitter:
    """RED or BLUE orb attached to one fingertip."""

    def __init__(self):
        self.amt = 0.0
        self.charge = 0.0
        self.pos = v2()
        self.vel = v2()
        self.radius = 30.0

    def update(self, dt, want, hand: HandState, tc, H, force_off=False):
        on = want and hand.present and not force_off
        tau_up = tc.attack
        tau_dn = tc.release if not force_off else 0.07
        self.amt = approach(self.amt, 1.0 if on else 0.0, dt, tau_up, tau_dn)
        if self.amt < 0.002:
            self.amt = 0.0
        if on:
            self.charge = min(1.0, self.charge + dt / tc.charge_time)
        else:
            self.charge = max(0.0, self.charge - dt / 0.6)
        if hand.present:
            hs = hand.size
            base = float(np.clip(tc.core_scale * hs, 12.0 * H / 1080.0, 110.0 * H / 1080.0))
            grow = 0.30 + 0.70 * smoothstep(0.0, 1.0, self.amt)
            self.radius = base * grow * (1.0 + 0.30 * self.charge)
            self.pos = hand.tip + hand.dir * self.radius * tc.anchor_forward
            self.vel = hand.vel.copy()

    def orb(self):
        return Orb(amt=self.amt, pos=self.pos.copy(), radius=self.radius, charge=self.charge, vel=self.vel.copy())


class TechniqueEngine:
    def __init__(self, cfg, W, H):
        self.tc, self.W, self.H = cfg.tech, W, H
        self.S = H / 1080.0
        self.red, self.blue = Emitter(), Emitter()
        self.state = "IDLE"
        self.t_state = 0.0
        self.both_time = 0.0
        self.armed = False
        self.touch_t = 0.0
        self.release_t = 0.0
        self.conv = 0.0
        self.cooldown_t = 0.0
        self.need_separate = False
        # purple
        self.p_amt = 0.0
        self.p_form = 0.0
        self.p_charge = 0.0
        self.p_pos = v2()
        self.p_radius = 40.0
        self.lost_t = 0.0
        self.fired_flash = False
        # projectile
        self.proj_amt = 0.0
        self.proj_pos = v2()
        self.proj_vel = v2()
        self.proj_dir = v2(1, 0)
        self.proj_t = 0.0
        self.proj_radius = 40.0
        self.trail = deque()              # (x, y, t_born)
        self.trail_acc = 0.0
        # effects
        self.shocks = []                  # dicts
        self.bursts = []
        self.flash = 0.0
        self.flash_pos = v2()
        self.mid_hist = deque()           # (t, midpoint)
        self.clock = 0.0
        self.last_aim = v2(0, -1)
        self.inactive_t = 0.0
        self.p_base = 40.0 * self.S
        self.launch_done_t = None

    # ------------------------------------------------------------- utilities
    def _set(self, state):
        self.state, self.t_state = state, 0.0

    def add_shock(self, pos, speed, life, thick, amp, color=(1.0, 0.7, 1.0)):
        self.shocks.append(dict(pos=np.array(pos, float), t0=self.clock, speed=speed * self.S, life=life,
                                thick=thick * self.S, amp=amp, color=color))

    def add_burst(self, pos, prob, speed, color=(1.0, 0.6, 1.0)):
        self.bursts.append(Burst(np.array(pos, float), prob, speed * self.S, color))

    def add_flash(self, pos, amount):
        self.flash = max(self.flash, amount)
        self.flash_pos = np.array(pos, float)

    def _pair_distance(self, R: HandState, L: HandState):
        ms = 0.5 * (R.size + L.size)
        return float(np.linalg.norm(R.tip - L.tip)) / max(ms, 1.0)

    # ---------------------------------------------------------------- update
    def update(self, dt: float, R: HandState, L: HandState, hands_pose) -> Scene:
        tc = self.tc
        dt = float(min(max(dt, 1e-4), 0.05))
        self.clock += dt
        self.t_state += dt
        self.flash = max(0.0, self.flash - dt * 3.2)

        both_present = R.present and L.present
        both_active = R.index_active and L.index_active and both_present
        d = self._pair_distance(R, L) if both_present else 99.0
        mid = 0.5 * (R.tip + L.tip) if both_present else self.p_pos.copy()
        if both_present:
            self.mid_hist.append((self.clock, mid.copy()))
        while self.mid_hist and self.clock - self.mid_hist[0][0] > 0.35:
            self.mid_hist.popleft()

        # "armed": both index fingers have been up for a while AND were seen clearly apart.
        if both_active:
            self.inactive_t = 0.0
            self.both_time += dt
            if d > tc.d_start * 0.85:
                self.armed = True
        else:
            self.inactive_t += dt
            self.both_time = max(0.0, self.both_time - dt * 2.0)
            if self.inactive_t > 0.4:
                self.armed = False

        force_off_rb = False
        conv_target_val = 0.0
        conv_pos = mid

        st = self.state
        if st in ("IDLE", "CONVERGE"):
            can = both_active and self.armed and self.both_time >= tc.armed_time and not self.need_separate
            if can:
                conv_target_val = 1.0 - smoothstep(tc.d_touch * 1.15, tc.d_start, d)
                self.touch_t = self.touch_t + dt if d < tc.d_touch else 0.0
                if self.touch_t >= tc.touch_hold:
                    self.touch_t = 0.0
                    self.p_pos = mid.copy()
                    self.fired_flash = False
                    self._set("COLLIDE")
            else:
                self.touch_t = 0.0
            # the fusion may only re-arm after the cool-down AND after the hands were separated again
            if self.need_separate and self.cooldown_t <= 0.0 and (not both_present or d > tc.d_start * 0.9):
                self.need_separate = False
        elif st == "COLLIDE":
            conv_target_val = 1.0
            if not both_present and self.lost_t > tc.cancel_grace:
                self._fizzle()
            k = smoothstep(0.0, tc.collide_time, self.t_state)
            ease = k * k
            if both_present:
                self.p_pos = mid.copy()
            # orbs glide to the midpoint
            for e in (self.red, self.blue):
                e.pos = e.pos + (self.p_pos - e.pos) * min(1.0, ease * 0.5 + dt * 8.0 * ease)
            if k > 0.62 and not self.fired_flash:
                self.fired_flash = True
                self.add_flash(self.p_pos, 1.5)
                self.add_shock(self.p_pos, 1500, 0.55, 14, 1.0, (1.0, 0.75, 1.0))
                self.add_shock(self.p_pos, 900, 0.75, 22, 0.7, (0.7, 0.5, 1.0))
                self.add_burst(self.p_pos, 0.45, 900, (1.0, 0.45, 1.0))
            if self.t_state >= tc.collide_time:
                self._set("FUSION")
                self.p_charge = 0.0
                self.p_form = 0.0
            force_off_rb = k > 0.7
        elif st == "FUSION":
            force_off_rb = True
            conv_target_val = 0.0
            if both_present:
                self.p_pos = self.p_pos + (mid - self.p_pos) * min(1.0, dt * 14.0)
            self.p_form = min(1.0, self.t_state / tc.form_time)
            self.p_charge = min(1.0, self.p_charge + dt / tc.purple_charge_time)
            if not both_present and self.lost_t > tc.cancel_grace:
                self._fizzle()
            elif self.t_state >= tc.form_time:
                self._set("CHARGE")
        elif st == "CHARGE":
            force_off_rb = True
            if both_present:
                self.p_pos = self.p_pos + (mid - self.p_pos) * min(1.0, dt * 14.0)
            self.p_charge = min(1.0, self.p_charge + dt / tc.purple_charge_time)
            self.p_form = 1.0
            if not both_present:
                if self.lost_t > tc.cancel_grace:
                    self._fizzle()
            else:
                if d > tc.d_release:
                    self.release_t += dt
                    if self.release_t >= tc.release_hold:
                        if self.p_charge >= tc.min_charge_launch:
                            self._launch(R, L, mid)
                        else:
                            self._fizzle()
                else:
                    self.release_t = max(0.0, self.release_t - dt)
        elif st == "LAUNCH":
            self._fly(dt)
            force_off_rb = self.t_state < 0.35
        elif st == "FIZZLE":
            force_off_rb = True
            self.p_amt = approach(self.p_amt, 0.0, dt, 0.1, 0.12)
            if self.t_state > 0.5:
                self.p_amt = 0.0
                self._start_cooldown()
        elif st == "COOLDOWN":
            self.cooldown_t -= dt
            force_off_rb = False
            if self.cooldown_t <= 0.0:
                self._set("IDLE")

        self.lost_t = 0.0 if both_present else self.lost_t + dt

        # ---- continuous quantities
        self.conv = approach(self.conv, conv_target_val if st in ("IDLE", "CONVERGE", "COLLIDE") else 0.0, dt, 0.12, 0.2)
        if self.conv < 0.002:
            self.conv = 0.0
        if self.state in ("IDLE", "CONVERGE"):
            self.state = "CONVERGE" if self.conv > 0.03 else "IDLE"

        # purple envelope
        if st in ("FUSION", "CHARGE"):
            self.p_amt = approach(self.p_amt, 1.0, dt, 0.10, 0.2)
        elif st == "COLLIDE":
            k = smoothstep(0.55, 1.0, self.t_state / tc.collide_time)
            self.p_amt = max(self.p_amt, 0.55 * k)
        elif st == "LAUNCH":
            self.p_amt = approach(self.p_amt, 0.0, dt, 0.1, 0.08)
        elif st in ("IDLE", "CONVERGE", "COOLDOWN"):
            self.p_amt = approach(self.p_amt, 0.0, dt, 0.1, 0.10)
        if both_present:
            self.p_base = float(np.clip(0.5 * (R.size + L.size) * 0.50, 18 * self.S, 170 * self.S))
        grow = 0.55 + 0.45 * self.p_form
        self.p_radius = self.p_base * grow * (1.0 + 0.8 * self.p_charge)

        # RED / BLUE
        self.red.update(dt, R.index_active, R, tc, self.H, force_off_rb)
        self.blue.update(dt, L.index_active, L, tc, self.H, force_off_rb)

        self._step_effects(dt)
        return self._build_scene(dt, R, L, hands_pose, conv_pos)

    # -------------------------------------------------------------- sequences
    def _fizzle(self):
        self.add_shock(self.p_pos, 500, 0.5, 10, 0.5, (0.7, 0.4, 1.0))
        self.add_burst(self.p_pos, 0.25, 500, (0.8, 0.4, 1.0))
        self._set("FIZZLE")

    def _start_cooldown(self):
        self.cooldown_t = self.tc.cooldown
        self.need_separate = True
        self.armed = False
        self.release_t = 0.0
        self.conv = 0.0
        self._set("COOLDOWN")

    def _aim(self, R: HandState, L: HandState, mid):
        aim = np.zeros(2)
        for h in (R, L):
            v = h.tip - h.wrist
            n = np.linalg.norm(v)
            if n > 1e-3:
                aim += v / n
        n = np.linalg.norm(aim)
        aim = aim / n if n > 1e-3 else self.last_aim
        v_net = np.zeros(2)
        if len(self.mid_hist) >= 2:
            t0, p0 = self.mid_hist[0]
            t1, p1 = self.mid_hist[-1]
            if t1 - t0 > 0.05:
                v_net = (p1 - p0) / (t1 - t0)
        hs = 0.5 * (R.size + L.size)
        sp = float(np.linalg.norm(v_net)) / max(hs, 1.0)
        w = float(np.clip((sp - 0.7) / (2.5 - 0.7), 0.0, 1.0))
        d = (1.0 - 0.6 * w) * aim + (w * v_net / max(np.linalg.norm(v_net), 1e-6) if w > 0 else 0.0)
        n = np.linalg.norm(d)
        return d / n if n > 1e-3 else np.array([0.0, -1.0])

    def _launch(self, R, L, mid):
        tc = self.tc
        self.proj_dir = self._aim(R, L, mid)
        self.last_aim = self.proj_dir.copy()
        self.proj_pos = self.p_pos.copy()
        self.proj_radius = self.p_radius * 0.85
        self.proj_vel = self.proj_dir * tc.launch_speed * self.W * 0.30
        self.proj_amt = 1.0
        self.proj_t = 0.0
        self.trail.clear()
        self.trail_acc = 0.0
        self.launch_done_t = None
        self.add_flash(self.p_pos, 1.2)
        self.add_shock(self.p_pos, 1300, 0.5, 14, 0.9, (1.0, 0.7, 1.0))
        self.add_burst(self.p_pos, 0.30, 800, PURPLE_COL)
        self._set("LAUNCH")

    def _fly(self, dt):
        tc = self.tc
        self.proj_t += dt
        target = tc.launch_speed * self.W
        sp = float(np.linalg.norm(self.proj_vel))
        sp = approach(sp, target, dt, 0.18, 0.18)
        self.proj_vel = self.proj_dir * sp
        self.proj_pos = self.proj_pos + self.proj_vel * dt
        self.trail_acc += dt
        step = 1.0 / 45.0
        while self.trail_acc >= step:
            self.trail_acc -= step
            self.trail.appendleft((self.proj_pos[0], self.proj_pos[1], self.clock - self.trail_acc))
        x, y = self.proj_pos
        out = x < 0 or x > self.W or y < 0 or y > self.H
        if self.proj_amt > 0.0 and (out or self.proj_t > tc.projectile_life):
            ip = np.array([np.clip(x, 8, self.W - 8), np.clip(y, 8, self.H - 8)])
            self.proj_pos = ip
            self.add_flash(ip, 1.6)
            self.add_shock(ip, 1700, 0.6, 18, 1.0, (1.0, 0.75, 1.0))
            self.add_shock(ip, 950, 0.9, 30, 0.6, (0.7, 0.5, 1.0))
            self.add_burst(ip, 0.9, 1400, (1.0, 0.6, 1.0))
            self.proj_amt = 0.0
            self.proj_vel = v2()
            self.launch_done_t = self.clock
        if self.proj_amt == 0.0 and self.launch_done_t is not None and self.clock - self.launch_done_t > 0.1:
            self.launch_done_t = None
            self._start_cooldown()

    def _step_effects(self, dt):
        alive = []
        for s in self.shocks:
            if self.clock - s["t0"] < s["life"]:
                alive.append(s)
        self.shocks = alive

    # ------------------------------------------------------------------ scene
    def _build_scene(self, dt, R, L, hands_pose, conv_pos) -> Scene:
        sc = Scene(t=self.clock, dt=dt, W=self.W, H=self.H)
        sc.state = self.state
        sc.red, sc.blue = self.red.orb(), self.blue.orb()
        sc.purple = Orb(amt=self.p_amt, pos=self.p_pos.copy(), radius=self.p_radius, charge=self.p_charge,
                        form=self.p_form)
        sc.proj = Orb(amt=self.proj_amt, pos=self.proj_pos.copy(), radius=self.proj_radius,
                      charge=1.0, vel=self.proj_vel.copy())
        sc.proj_dir = self.proj_dir.copy()
        life = 1.1
        sc.trail_life = life
        sc.trail = [(x, y, self.clock - tb) for (x, y, tb) in self.trail if self.clock - tb < life]
        while self.trail and self.clock - self.trail[-1][2] > life:
            self.trail.pop()
        if self.proj_amt > 0.0:
            sc.trail.insert(0, (self.proj_pos[0], self.proj_pos[1], 0.0))
        sc.conv = self.conv
        sc.conv_target = conv_pos.copy()
        sc.flash, sc.flash_pos = self.flash, self.flash_pos.copy()
        for s in self.shocks:
            age = (self.clock - s["t0"]) / s["life"]
            r = s["speed"] * s["life"] * (1.0 - (1.0 - age) ** 2) * 0.5
            sc.shocks.append(Shock(s["pos"].copy(), r, s["thick"] * (1.0 + 1.5 * age), s["amp"] * (1.0 - age) ** 1.5,
                                   s["color"]))
        sc.bursts = self.bursts
        self.bursts = []
        sc.hands = hands_pose
        return sc
