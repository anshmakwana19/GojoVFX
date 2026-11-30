"""Tiny on-screen display, rendered with OpenCV text into a small RGBA texture a few times per second."""
import cv2
import numpy as np


def make_hud(lines, rec=False):
    img = np.zeros((180, 640, 4), np.uint8)
    cv2.rectangle(img, (0, 0), (639, 179), (12, 10, 18, 170), -1)
    cv2.rectangle(img, (0, 0), (639, 179), (200, 120, 255, 200), 1)
    y = 26
    for i, ln in enumerate(lines[:6]):
        col = (255, 235, 255, 255) if i == 0 else (225, 225, 235, 255)
        cv2.putText(img, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        y += 26
    if rec:
        cv2.circle(img, (610, 22), 8, (40, 40, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "REC", (566, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)      # drawn as BGRA, uploaded as RGBA
