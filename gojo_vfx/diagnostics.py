"""`python run.py --diagnose` : prints what actually accelerates what on THIS machine."""
from __future__ import annotations

import platform
import subprocess
import sys


def _nvidia_smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or out.stderr.strip()
    except Exception as e:
        return f"nvidia-smi not available ({e.__class__.__name__})"


def run_diagnostics(cfg):
    print("=" * 72)
    print("GOJO VFX DIAGNOSTICS")
    print("=" * 72)
    print(f"Python      : {sys.version.split()[0]}  ({platform.platform()})")
    if not ((3, 10) <= sys.version_info[:2] <= (3, 12)):
        print("  !! mediapipe 0.10.14 has wheels for Python 3.10-3.12 only.")
    try:
        import numpy as np
        print(f"NumPy       : {np.__version__}" + ("   !! need numpy<2" if int(np.__version__.split('.')[0]) >= 2 else ""))
    except Exception as e:
        print("NumPy       : MISSING", e)
    try:
        import cv2
        cuda = 0
        try:
            cuda = cv2.cuda.getCudaEnabledDeviceCount()
        except Exception:
            pass
        print(f"OpenCV      : {cv2.__version__}   CUDA devices visible to OpenCV: {cuda}")
        print("              -> pip OpenCV is a CPU build: capture, resize, flip, colour-convert, recording = CPU")
    except Exception as e:
        print("OpenCV      : MISSING", e)
    try:
        import mediapipe as mp
        print(f"MediaPipe   : {mp.__version__}  -> hand landmarks run on the CPU (TFLite XNNPACK); "
              f"the Windows pip wheel has no GPU delegate")
    except Exception as e:
        print("MediaPipe   : MISSING", e)
    print(f"nvidia-smi  : {_nvidia_smi()}")
    try:
        import glfw
        import moderngl
        if not glfw.init():
            print("GLFW        : init failed")
            return
        glfw.window_hint(glfw.VISIBLE, False)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        w = glfw.create_window(64, 64, "probe", None, None)
        if not w:
            print("OpenGL      : could not create a 3.3 core context")
        else:
            glfw.make_context_current(w)
            ctx = moderngl.create_context(require=330)
            i = ctx.info
            print(f"OpenGL      : {i['GL_VERSION']}")
            print(f"GL renderer : {i['GL_RENDERER']}   (vendor: {i['GL_VENDOR']})")
            r = i["GL_RENDERER"].lower()
            if "nvidia" in r:
                print("              -> shaders run on the NVIDIA GPU: GOOD")
            else:
                print("              !! NOT running on the NVIDIA GPU.  Windows Settings > System > Display > Graphics >")
                print("                 add python.exe (the one in your .venv\\Scripts) > Options > High performance.")
            print(f"Max texture : {ctx.info['GL_MAX_TEXTURE_SIZE']} px   float color buffers: OK")
            glfw.destroy_window(w)
        glfw.terminate()
    except Exception as e:
        print("OpenGL      : probe failed:", e)
    try:
        from .camera import list_cameras
        cams = list_cameras(6, cfg.camera.backend)
        print("Cameras     :", cams if cams else "none found (index, width, height)")
    except Exception as e:
        print("Cameras     : probe failed:", e)
    print("=" * 72)
