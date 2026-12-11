"""Locate an unobscured preview in an explicitly supplied screen recording.

This helper never opens a camera. Ambiguous or clipped layouts are excluded,
instead of accidentally treating a moving GUI as a missing person.
"""
import cv2
import numpy as np


def camera_roi(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    mask = cv2.inRange(frame, np.array([42, 23, 8], np.uint8),
                       np.array([62, 40, 25], np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    bands = [tuple(map(int, s)) for s in stats[1:]
             if s[2] > 450 and s[3] > 25 and s[4] > 20000]
    pairs = [(a, b) for a in bands for b in bands
             if a[0] == b[0] and a[2] == b[2] and 300 <= b[1]-a[1] <= 700
             and abs((b[1]-a[1]-a[3])/a[2]-9/16) < .02]
    if len(pairs) != 1:
        return None
    a, b = pairs[0]
    return a[0], a[1]+a[3], a[2], b[1]-a[1]-a[3]
