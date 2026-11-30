"""MediaPipe hand tracking in its own thread.

Acceleration path (verified, not assumed):
  * MediaPipe Python on Windows runs the hand models on the CPU through the
    TensorFlow-Lite XNNPACK delegate.  The pip wheel has no GPU delegate.
  * OpenCV from pip has no CUDA; resize / colour conversion run on the CPU.
  That is fine: the tracker works on a 640-px-wide copy of the frame and costs
  a few ms per frame on the i7-13650HX.  Everything visual runs on the GPU.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np


@dataclass
class HandObs:
    label: str                 # "Left" / "Right" = the USER's hand (already corrected for mirroring)
    score: float
    lm: np.ndarray             # (21, 3) normalised x, y in [0,1] of the displayed (mirrored) image, z


@dataclass
class TrackResult:
    seq: int = -1
    frame_ts: float = 0.0      # when the frame was captured
    done_ts: float = 0.0       # when tracking finished
    hands: List[HandObs] = field(default_factory=list)
    track_ms: float = 0.0


class TrackerThread(threading.Thread):
    def __init__(self, camera, cfg_track, mirror=True):
        super().__init__(daemon=True, name="tracker")
        self.camera, self.cfg, self.mirror = camera, cfg_track, mirror
        self._lock = threading.Lock()
        self._result = TrackResult()
        self._running = False
        self.error = ""
        self.avg_ms = 0.0

    def latest(self) -> TrackResult:
        with self._lock:
            return self._result

    def stop(self):
        self._running = False
        self.join(timeout=1.0)

    def run(self):
        try:
            import mediapipe as mp
        except Exception as e:  # pragma: no cover
            self.error = f"mediapipe import failed: {e}"
            return
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=self.cfg.model_complexity,
            min_detection_confidence=self.cfg.min_detection,
            min_tracking_confidence=self.cfg.min_tracking,
        )
        self._running = True
        last = -1
        while self._running:
            frame, seq, ts = self.camera.wait_new(last, timeout=0.25)
            if frame is None or seq == last:
                continue
            last = seq
            t0 = time.perf_counter()
            h, w = frame.shape[:2]
            tw = min(self.cfg.width, w)
            th = int(round(h * tw / w))
            small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA) if tw != w else frame
            if self.mirror:
                small = cv2.flip(small, 1)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = hands.process(rgb)
            obs = []
            if res.multi_hand_landmarks:
                for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    c = hd.classification[0]
                    label = c.label
                    # MediaPipe assumes a mirrored (selfie) input.  If we feed an un-mirrored
                    # image the labels are inverted, so swap them.
                    if (not self.mirror) ^ self.cfg.swap_handedness:
                        label = "Left" if label == "Right" else "Right"
                    arr = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float64)
                    obs.append(HandObs(label, float(c.score), arr))
            done = time.perf_counter()
            ms = (done - t0) * 1000.0
            self.avg_ms = ms if self.avg_ms == 0 else self.avg_ms * 0.9 + ms * 0.1
            with self._lock:
                self._result = TrackResult(seq, ts, done, obs, ms)
        hands.close()
