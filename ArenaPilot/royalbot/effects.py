"""Look for a persistent magenta spell circle, not just pink hit effects."""

import cv2
import numpy as np
from .geometry import CX, CY, DX, DY

_PHI = np.linspace(0, 2 * np.pi, 60, endpoint=False)
_ANGLES = np.stack([np.cos(_PHI), np.sin(_PHI)])


def rage_circle(view):
    # A 12-pixel grid makes the foreshortened ring circular.
    step = 12
    a, b = step / DX, step / DY
    matrix = np.float32([[a, 0, 9 * step - CX * a], [0, b, 16 * step - CY * b]])
    crop = cv2.warpAffine(view, matrix, (18 * step, 32 * step))
    blue, green, red = cv2.split(crop.astype(np.int16))
    pink = ((blue > 146) & (red > 161) & (green + 34 < blue) & (green + 27 < red)).astype(np.uint8)
    if np.count_nonzero(pink) < 162:
        return None
    ys, xs = np.where(pink)
    if np.ptp(xs) < 43 or np.ptp(ys) < 42:
        return None
    small = cv2.dilate(pink, np.ones((4, 4), np.uint8)).astype(np.float32)
    best = None
    for radius in (35, 37, 39):
        model = np.zeros((85, 85), np.float32)
        cv2.circle(model, (42, 42), radius, 1, 1)
        cv2.circle(model, (42, 42), radius + 6, -0.54, 1)
        scores = cv2.filter2D(small, -1, model, borderType=cv2.BORDER_CONSTANT)
        _, score, _, (x, y) = cv2.minMaxLoc(scores[18:-16])
        y += 18
        if score < 86:
            continue

        def coverage(r):
            xx, yy = np.rint(_ANGLES * r).astype(int)
            xx += x
            yy += y
            active = (xx >= 0) & (xx < small.shape[1]) & (yy >= 0) & (yy < small.shape[0])
            return float(small[yy[active], xx[active]].mean())

        ring = coverage(radius)
        contrast = ring - coverage(radius + 7)
        if ring < 0.59 or contrast < 0.39:
            continue
        if best is None or score > best[0]:
            best = (score, x / step, y / step, ring)
    return best[1:] if best else None
