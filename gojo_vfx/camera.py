"""Threaded webcam capture.  Always keeps only the NEWEST frame (no queue => no lag build-up)."""
from __future__ import annotations

import os
import sys
import threading
import time

# MSMF hardware transforms make camera start-up take 30+ s on many laptops.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2  # noqa: E402


def _backend(name: str) -> int:
    if sys.platform != "win32":
        return cv2.CAP_ANY
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(name.lower(), cv2.CAP_ANY)


class Camera(threading.Thread):
    def __init__(self, index=0, width=1920, height=1080, fps=60, backend="dshow", fourcc="MJPG"):
        super().__init__(daemon=True, name="camera")
        self.index, self.req_w, self.req_h, self.req_fps = index, width, height, fps
        self.backend, self.fourcc = backend, fourcc
        self.cap = None
        self.width = self.height = 0
        self.fps = 0.0
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._ts = 0.0
        self._running = False
        self.error = ""
        self.measured_fps = 0.0

    # ------------------------------------------------------------------ open
    def open(self) -> bool:
        cap = cv2.VideoCapture(self.index, _backend(self.backend))
        if not cap.isOpened():
            cap.release()
            self.error = f"cannot open camera index {self.index} (backend {self.backend})"
            return False
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
        cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        for _ in range(10):                      # some drivers return empty frames while warming up
            if ok and frame is not None:
                break
            time.sleep(0.05)
            ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            self.error = "camera opened but delivers no frames (is another app using it?)"
            return False
        self.cap = cap
        self.height, self.width = frame.shape[:2]
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self._publish(frame, time.perf_counter())
        return True

    # ---------------------------------------------------------------- thread
    def _publish(self, frame, ts):
        with self._cond:
            self._frame, self._ts = frame, ts
            self._seq += 1
            self._cond.notify_all()

    def run(self):
        self._running = True
        fails, n, t0 = 0, 0, time.perf_counter()
        while self._running:
            ok, frame = self.cap.read()
            ts = time.perf_counter()
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    self.error = "camera stopped delivering frames"
                    break
                time.sleep(0.01)
                continue
            fails = 0
            self._publish(frame, ts)
            n += 1
            if ts - t0 >= 1.0:
                self.measured_fps = n / (ts - t0)
                n, t0 = 0, ts

    def stop(self):
        self._running = False
        self.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

    # ----------------------------------------------------------------- reads
    def latest(self):
        with self._cond:
            return self._frame, self._seq, self._ts

    def wait_new(self, last_seq: int, timeout=0.2):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._frame, self._seq, self._ts


def list_cameras(max_index=6, backend="dshow"):
    out = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend(backend))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            ok, fr = cap.read()
            if ok and fr is not None:
                out.append((i, fr.shape[1], fr.shape[0]))
        cap.release()
    return out
