# Gojo VFX — RED · BLUE · HOLLOW PURPLE, real-time on your webcam

Local, offline, GPU-shader based VFX that follows your real hands.
Right index finger → **RED**. Left index finger → **BLUE**. Bring the two fingertips together →
**fusion → HOLLOW PURPLE → charge → launch**.

![preview](docs/preview_red_blue_purple.png)

> These stills were rendered by the real shader pipeline on a *software* OpenGL driver using the built-in
> synthetic hands (`--demo`). They show the look; they are **not** footage of the app running on your laptop.

---------------------------------------------------------------------------------------------------

## 0. Read this first: what is verified and what is not

| Verified in my sandbox (Linux, software OpenGL 4.5, no GPU, no webcam) | NOT verified (I had no way to) |
|---|---|
| Every shader compiles; all 4 quality presets build and render; runtime quality switching | Anything on **Windows 11** or on the **RTX 4060** |
| No NaN/Inf in any HDR buffer across the full scripted performance | **Real FPS / latency** on your GPU (the self-test measures it for you) |
| Effect is centred on the requested pixel; video mirroring, orientation, colour order | **MediaPipe on real hands**: gesture thresholds were tuned on synthetic hand geometry |
| Gesture scoring (rotation invariant), hysteresis, handedness resolution, fusion state machine, cool-down / re-arm | Your webcam's driver, exposure, real-world lighting |
| Full app loop incl. window, HUD, skeleton overlay, MP4 recording (12 s → 360 frames @30 fps), CPU fallback, auto-fallback on a broken shader | |

So: the code is **reviewed and tested as far as a sandbox allows**; the first run on your machine is the real test.
`python run.py --diagnose` and `python run.py --selftest` exist so you can find out in two minutes.

I deliberately do **not** quote an FPS figure for your laptop: it would be a guess. What I can state from
allocation maths: the app's own GPU memory is **89 MB at 1080p/high, 56 MB at 1080p/medium, 45 MB at 720p/high**
(of your 8 GB). Camera → screen latency is shown live in the HUD.

---------------------------------------------------------------------------------------------------

## 1. Architecture (and why)

| Stage | Where it runs | Notes |
|---|---|---|
| Webcam capture, resize, flip, colour convert | **CPU** (OpenCV, own thread) | pip OpenCV has **no CUDA**; keeps only the newest frame → no lag build-up |
| Hand landmarks (2 hands) | **CPU** (MediaPipe, XNNPACK, own thread) | the Windows pip wheel has **no GPU delegate**; runs on a 640-px copy of the frame |
| Smoothing, gestures, state machine | CPU (NumPy, microseconds) | One-Euro filter, hysteresis, lag compensation |
| Webcam upload | CPU→GPU, **one `glTexSubImage2D` per camera frame** | the only per-frame transfer |
| Everything visual (below) | **GPU**, OpenGL 3.3 core via ModernGL + GLFW | no CUDA/PyTorch: they would add latency/VRAM for no visual gain |

GPU passes per frame: ① particle simulation (transform feedback, up to 180 k particles, ping-pong buffers) →
② hand matte (capsule SDF from the 21 landmarks) → ③ distortion map (gravitational lens, heat haze, shock
refraction, projectile wake) → ④ trail-history decay (`energy = max(history·decay, fresh)` = motion persistence) →
⑤ procedural plasma fields in bounding quads, MRT + MAX blending (domain-warped turbulence, counter-rotating
layers, log-spiral orbital streams, branching bolts that re-seed ~10×/s, pressure rings) →
⑥ instanced velocity-stretched particles, additive → ⑦ multi-scale bloom (Karis 13-tap down chain + tent up chain) →
⑧ composite: refracted footage + multiplicative **light spill on skin/surroundings** + bloom + local chromatic
aberration + hue-preserving tone-mapping + dither.

**Honest approximations:** depth is 2-D (landmark z is used only for tracking); the hand "matte" is a capsule
approximation from landmarks, not a segmentation, and is used to keep hand detail readable under the glow and to
concentrate light spill on skin; gravity/lensing is a screen-space displacement, as you specified. This is a
cinematic composite, not photorealism.

**Fallback:** if OpenGL 3.3 or any shader fails, the app prints the compiler message, writes the failing shader
with line numbers to `shader_error_<name>.txt`, and continues with a CPU renderer (`fallback.py`, reduced look,
same gestures/state machine). Force it with `--cpu`.

---------------------------------------------------------------------------------------------------

## 2. Install (Windows 11) — exact commands

Requirements: **Python 3.10, 3.11 or 3.12 (64-bit)** — `mediapipe 0.10.14` has no wheels for 3.13.
Check: `py -0p` lists installed Pythons. Latest NVIDIA Game Ready/Studio driver. No internet needed after install.

Open the folder in VS Code (`File → Open Folder… → GojoVFX`), then open the terminal (`Ctrl+` `` ` ``), PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and retry.
In VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`. (`.vscode/launch.json` gives you F5 run configs.)

Check the install, in this order:

```powershell
python run.py --diagnose        # what runs on CPU vs GPU on THIS machine; must say "NVIDIA" for GL renderer
python run.py --selftest        # compiles all shaders, benchmarks 1080p on your GPU, writes screenshots\selftest_*.png
python run.py --demo            # scripted performance with synthetic hands - no webcam
python run.py                   # the real thing
```

### GPU setup (important on a LOQ: it has Intel + NVIDIA graphics)
OpenGL may silently run on the **Intel iGPU**. `--diagnose` and the start-up log print the GL renderer name.
If it does not say NVIDIA: *Windows Settings → System → Display → Graphics → Add desktop app →*
browse to `…\GojoVFX\.venv\Scripts\python.exe` *→ Options → High performance → Save*, then restart the app.
(Also: plug in power, Windows power mode = *Best performance*, NVIDIA Control Panel → Manage 3D settings →
Power management = *Prefer maximum performance*.)

---------------------------------------------------------------------------------------------------

## 3. Launch / exit / controls

`python run.py` — **exit with `Esc` or `Q`** (or close the window).

| Key | Action | Key | Action |
|---|---|---|---|
| `F` | fullscreen | `R` | start / stop recording |
| `H` | HUD on/off | `TAB` | cycle quality low→medium→high→ultra (live) |
| `K` | hand skeleton + fingertip overlay | `M` | debug views: hand matte → distortion map → off |
| `+` / `-` | gesture sensitivity | `P` | screenshot → `screenshots\` |

HUD shows: FPS + frame ms, camera FPS/resolution, **tracker ms**, **camera→screen latency** (frame age at
presentation; excludes sensor/driver time), VRAM estimate, renderer + GL version, fusion state, per-hand gesture.

Useful flags: `--performance` (720p, medium, lite hand model) · `--quality low|medium|high|ultra` ·
`--fps-cap 60` · `--no-vsync` · `--fullscreen` · `--window 1600x900` · `--record` · `--no-hud` · `--swap-hands`.

### Webcam & resolution
```powershell
python run.py --list-cameras                 # index + resolution of every camera found
python run.py --camera 1                     # pick one (0 = default, usually the built-in)
python run.py --res 1280x720 --fps 60        # request mode (the driver may refuse; actual size shown at start)
```
Built-in laptop webcams are usually 720p30 or 1080p30; 60 fps needs MJPG (already requested) and good light
(auto-exposure drops fps in dim rooms). Effects render at your display rate regardless of camera fps; only the
background/tracking update at camera rate (fingertip is extrapolated to hide that lag).

---------------------------------------------------------------------------------------------------

## 4. How to perform the techniques

* **RED** — *right* hand, only the index finger extended, other fingers folded (thumb is ignored). Hold it: intensity grows over ~3 s.
* **BLUE** — same with the *left* hand. Both at once is fine.
* **Fusion** — with both index fingers up and **clearly apart** (> ~2.6 hand-widths) for a moment, bring the
  fingertips together. Streams converge → *collision flash* → violet/magenta mass → keep holding to **charge**
  (grows for ~3 s, more lightning, pressure waves).
* **Launch** — pull the hands apart (> ~1.5 hand-widths). Direction = your hands' net motion if you push/flick, otherwise the way your fingers point.
  The projectile flies, leaves a trail, and bursts when it reaches the frame edge.
* A cool-down plus "hands must separate again" prevents re-triggering while fingers stay close. Losing a hand
  for >0.3 s drops its effect; losing both during fusion fizzles it after 0.55 s.
* Distances are measured in **hand sizes**, so behaviour is the same near or far from the camera.

### Gesture sensitivity
Live: `+` / `-`. Start-up: `--sensitivity 1.2`. Permanent: `python run.py --write-config`, edit `config.json`:

| Setting (`config.json`) | Default | Effect |
|---|---|---|
| `gesture.sensitivity` | 1.0 | >1 triggers more easily, <1 stricter |
| `gesture.index_enter` / `index_exit` | 0.58 / 0.36 | score thresholds (hysteresis gap prevents flicker) |
| `gesture.enter_time` / `exit_time` | 0.10 / 0.14 s | debounce |
| `gesture.tip_min_cutoff` / `tip_beta` | 2.2 / 0.022 | One-Euro: lower cutoff = steadier at rest, higher beta = less lag in motion |
| `gesture.prediction`, `max_predict` | 1.0, 0.08 s | lag compensation (set 0 if the effect *leads* your finger) |
| `tech.d_start`, `d_touch`, `d_release` | 2.6, 0.62, 1.45 | fusion distances (hand sizes) |
| `tech.core_scale`, `anchor_forward` | 0.34, 0.40 | orb size; how far past the fingertip the core sits (0 = exactly on the tip) |
| `tech.launch_speed` | 0.95 | screen-widths per second |
| `render.exposure/bloom/spill/chroma/distortion/energy_gain/particle_gain` | 1.0 | look controls |
| `render.trail_tau` | 0.055 s | motion persistence |
| `track.model_complexity` | 1 | 0 = lite hand model (faster, a bit less stable) |

### Quality presets (`TAB` or `--quality`)
| | particles | effect-buffer scale | bloom levels | noise octaves | VRAM @1080p |
|---|---|---|---|---|---|
| low | 24 k | 0.5× | 4 | 3 | 32 MB |
| medium | 48 k | 0.75× | 5 | 4 | 56 MB |
| high | 96 k | 1.0× | 6 | 5 | 89 MB |
| ultra | 180 k | 1.0× | 6 | 5 | 97 MB |

If 1080p/high is not smooth, the bottleneck will be fill-rate of the noise-heavy plasma quads and the 1080p
float buffers, **or** the camera (30 fps) / tracker, not VRAM. Try `--performance`, then `--quality medium`.
`--selftest` tells you the render-only time; the HUD tells you the rest.

---------------------------------------------------------------------------------------------------

## 5. Recording
`R` (or `--record`) records the **final composite** (no HUD) to `recordings\gojo_YYYYMMDD_HHMMSS.mp4`
(MPEG-4 `mp4v` codec, 30 fps, real-time pacing). Written in a background thread; the readback costs a few ms per
recorded frame at 1080p. Play with VLC or Windows Media Player.

---------------------------------------------------------------------------------------------------

## 6. Test checklist
Run `python -m pytest tests -q` (20 automated tests: logic + headless GPU), then by hand:

- [ ] `--diagnose`: GL renderer is NVIDIA; MediaPipe/OpenCV lines as described in §1
- [ ] `--selftest`: PASS, note the ms/frame
- [ ] `--demo`: RED → BLUE → converge → flash → purple charge → launch → impact, repeating every 20 s
- [ ] Live, press `K`: green skeleton sits on your hands, yellow dots on your index fingertips
- [ ] **RED**: right index only → red core at the fingertip within ~0.2 s; open palm / fist / peace sign do **not** ignite it; fingers 3 s later → visibly stronger
- [ ] **BLUE**: left index only → blue; background grid/objects visibly pulled/swirled toward it
- [ ] Both hands: both effects independent, no flicker when you wiggle
- [ ] Hide one hand: its effect fades; show it: it returns without a jump
- [ ] **Fusion**: fingertips from far → streams → flash → purple; hold 3 s → bigger, more lightning
- [ ] Accidental: put two index fingers next to each other from the start → **no** fusion until you separate and re-approach
- [ ] **Launch**: separate with a flick up-right → projectile goes up-right, trail, edge burst; cool-down, then can repeat
- [ ] `TAB` cycles quality without crashing; `R` produces a playable mp4

---------------------------------------------------------------------------------------------------

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` / pip fails on mediapipe | Python must be **3.10–3.12 64-bit**; recreate the venv with `py -3.11 -m venv .venv`. NumPy must be `<2` (pinned). |
| "Could not start the webcam" | Close Teams/Zoom/browser tabs using it; `--list-cameras`; `--camera 1`; `--res 1280x720`; Settings → Privacy & security → Camera → allow desktop apps. |
| Camera opens slowly (30 s) | Already mitigated (MSMF hardware transforms off). Try `camera.backend` = `"msmf"` or `"any"` in config.json. |
| Image upside-down / wrong colours | Should not happen; if it does, send me `--selftest` output. |
| **Left and right hands swapped** | `--swap-hands` (or `track.swap_handedness: true`). Also check `camera.mirror` is true. |
| Effect lags behind the fingertip | raise `gesture.tip_beta` (0.04), raise `tip_min_cutoff`, keep `prediction` 1.0; use `--performance` to cut tracker time. |
| Effect jitters at rest | lower `tip_min_cutoff` (1.5). |
| Gestures fire by accident / never fire | `-` / `+` keys; or `index_enter`; make sure the other three fingers are *folded*, hand not tiny in frame (move closer), good light. |
| Low FPS | Check GL renderer is NVIDIA (§2); `--performance`; `TAB` to lower quality; `--fps-cap 60`; close the HUD (`H`); plug in power. |
| "GPU renderer unavailable → CPU fallback" | Read the message and `shader_error_*.txt`. Update the NVIDIA driver; ensure OpenGL 3.3+ (`--diagnose`). If a driver rejects a shader, the dump has line numbers — send it to me. |
| Black / garbage image on the GPU path | Run `--selftest` and `--demo`. If `--demo` is fine but live is not, it is the camera. If `--demo` is also broken, it is the GPU/driver → `--cpu` and report the GL renderer string. |
| Recording not playable | Use VLC. Resolution = camera resolution. |

---------------------------------------------------------------------------------------------------

## 8. Project layout

```
GojoVFX/
├─ run.py                      entry point
├─ requirements.txt            pinned, tested versions
├─ README.md
├─ gojo_vfx/
│  ├─ app.py                   args, window, main loop, HUD, keys, self-test, fallback switching
│  ├─ config.py                all tunables (config.json overrides)
│  ├─ camera.py                threaded capture (DirectShow/MJPG), newest-frame-only
│  ├─ tracking.py              MediaPipe thread; mirrored-input handedness handling
│  ├─ hands.py                 L/R assignment, One-Euro filtering, gesture scoring + hysteresis, lag compensation
│  ├─ techniques.py            RED/BLUE envelopes + fusion state machine, projectile, shockwaves, aim inference
│  ├─ pipeline.py  scene.py    glue + the data handed to renderers
│  ├─ renderer.py              GPU pipeline (ModernGL)
│  ├─ shaders.py               all GLSL
│  ├─ fallback.py              CPU renderer
│  ├─ recorder.py  hud.py  diagnostics.py  demo.py
├─ tests/                      test_logic.py, test_render_headless.py
├─ tools/                      render_preview.py, orb_lab.py (developer tools for tuning the look)
└─ docs/                       preview stills (software-rendered, synthetic hands)
```

Developer tools: `python tools/orb_lab.py red blue purple --charge 0.5` renders each effect in isolation;
`python tools/render_preview.py --times 7.5 10.5 13.1` renders frames of the scripted performance.
