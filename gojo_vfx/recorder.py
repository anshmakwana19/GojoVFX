"""Records the final composited output (not the HUD) to an MP4 with a background writer thread."""
from __future__ import annotations

import os
import queue
import threading
import time
from datetime import datetime

import cv2


class Recorder:
    def __init__(self, W, H, fps=30, folder="recordings"):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, datetime.now().strftime("gojo_%Y%m%d_%H%M%S.mp4"))
        self.W, self.H, self.fps = W, H, float(fps)
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (W, H))
        self.ok = self.writer.isOpened()
        self.q = queue.Queue(maxsize=12)
        self.t0 = None
        self.written = 0
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name="recorder")
        if self.ok:
            self.thread.start()

    def due(self, now) -> int:
        """How many frames must be written so the video keeps real-time speed."""
        if self.t0 is None:
            self.t0 = now
        return int((now - self.t0) * self.fps) + 1 - self.written - self.q.qsize()

    def push(self, frame_bgr, count=1):
        for _ in range(max(1, min(count, 4))):
            try:
                self.q.put_nowait(frame_bgr)
                self.written += 1
            except queue.Full:
                self.dropped += 1

    def _run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            self.writer.write(f)

    def stop(self):
        if self.ok:
            self.q.put(None)
            self.thread.join(timeout=10)
        self.writer.release()
        return self.path
