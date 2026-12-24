"""Read optional English troop captions on the arena in annotated replays.

The templates are 12-pixel-high monochrome text strips from the supplied
clip. The colour model only sees chroma near each strip, never its position,
the guessed name or the rest of the replay. Plain game screens can have no
such captions at all.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Name, entity override, multiplicity printed on the strip, approximate
# distance to the level badge. The order corresponds to labels.npz.
_LABELS = (
    ("heal-spirit", "", 1, 29),
    ("mother-witch", "", 1, 55),
    ("three-musketeers", "", 1, 49),
    ("archers", "archer", 2, 39),
    ("archers", "archer", 1, 39),
    ("skeleton-dragons", "skeleton-dragon", 2, 51),
    ("skeleton-dragons", "skeleton-dragon", 1, 51),
    ("knight", "", 1, 55),
    ("elite-barbarians", "elite-barbarian", 1, 54),
    ("elite-barbarians", "elite-barbarian", 2, 49),
    ("furnace", "", 1, 66),
    ("ice-wizard", "", 1, 54),
    ("goblin-hut", "", 1, 71),
    ("barbarian-barrel", "", 1, 47),
    ("fire-spirit", "", 1, 38),
    ("spear-goblins", "spear-goblin", 1, 38),
    ("skeletons", "skeleton", 1, 29),
    ("skeletons", "skeleton", 2, 25),
)

# Approximate light digits against a dark ring. Check colour separately.
_H = np.array([0, 0, 0.1, 0.4, 0.7, 1, 1, 0.97, 0.95, 0.8, 0.42, 0.13, 0])
_W = np.array([0, 0, 0.2, 0.6, 1, 1, 0.79, 0.64, 0.8, 1, 1, 0.6, 0.2, 0, 0])
_BADGE = np.rint(_H[::-1, None] * _W * 180).astype(np.uint8)
_CLOSE = np.ones((2, 12), np.uint8)
_PEAK = np.ones((9, 9), np.uint8)


def _strips(gray):
    """Propose thin dark bands with a brighter, textured middle."""
    smoothed = cv2.blur(gray[70:706], (17, 2))
    top, mid, bottom = smoothed[:-10], smoothed[5:-5], smoothed[10:]
    mask = (
        cv2.inRange(top, 0, 85)
        & cv2.inRange(mid, 81, 184)
        & cv2.inRange(bottom, 0, 122)
        & cv2.inRange(cv2.subtract(mid, top), 48, 255)
        & cv2.inRange(cv2.subtract(mid, bottom), 15, 255)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if h > 9 or w < 16 or area < 21:
            continue
        y += 74 + h // 2
        if cv2.meanStdDev(gray[y - 2 : y + 2, x : x + w])[1][0, 0] >= 16:
            yield x, y, w


def _read(gray, templates):
    # Emphasise individual letter strokes over the common dark background.
    strokes = cv2.addWeighted(gray, 1.9, cv2.blur(gray, (13, 1)), -0.9, 0)
    matches = []
    for x, y, w in _strips(gray):
        x0 = max(0, x - 19)
        patch = strokes[y - 10 : y + 10, x0 : x + w + 19]
        for key, temp in enumerate(templates):
            tw = temp.shape[1]
            if not w - 14 <= tw <= w + 33 or tw > patch.shape[1]:
                continue
            scores = cv2.matchTemplate(patch, temp, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score >= 0.824:
                matches.append((score, key, u + x0, v + y - 4, tw))
    # "Skeleton" also matches the start of "Skeleton Dragons". Re-check
    # the complete word when the narrow strip has a bright continuation.
    for score, key, x, y, w in tuple(matches):
        if _LABELS[key][0] != "skeletons" or _LABELS[key][2] != 1:
            continue
        tail = gray[y - 6 : y + 6, x + w + 3 : x + w + 22]
        if tail.shape[1] < 10 or tail[4:8].mean() - (tail[:2].mean() + tail[-2:].mean()) * 0.5 < 32:
            continue
        matches.remove((score, key, x, y, w))
        for long_key, temp in enumerate(templates):
            if _LABELS[long_key][0] != "skeleton-dragons":
                continue
            left = max(x - 4, 0)
            tw = temp.shape[1]
            region = strokes[y - 8 : y + 8, left : x + tw + 4]
            if region.shape[1] >= tw:
                scores = cv2.matchTemplate(region, temp, cv2.TM_CCOEFF_NORMED)
                _, quality, _, (u, v) = cv2.minMaxLoc(scores)
                if quality >= 0.824:
                    matches.append((quality, long_key, left + u, y + v - 2, tw))
    kept = []
    for score, key, x, y, w in sorted(matches, reverse=True):
        if any(abs(oy - y) <= 7 and ox < x + w - 6 and x < ox + ow - 6 for ox, oy, ow in kept):
            continue
        kept.append((x, y, w))
        yield score, key, x, y, w


def _badge(view, gray, mid, y, distance, count):
    # A health bar moves its level badge about 17 px to the left. Captions
    # are sometimes repositioned above the unit when other text is nearby.
    radius = 35 if count > 1 else 17
    left = max(mid - radius - 26, 0)
    right = mid + radius + 9
    best = None
    for center in (y - distance, y + 22):
        if not 60 <= center <= 687:
            continue
        start = center - 18
        q = cv2.matchTemplate(gray[start : center + 19, left:right], _BADGE, cv2.TM_CCOEFF_NORMED)
        peaks = (q > 0.8) & (q == cv2.dilate(q, _PEAK))
        for v, u in np.argwhere(peaks).tolist():
            x0, y0 = left + u, start + v
            px, py = x0 + 7, y0 + 6
            score = (
                float(q[v, u])
                - 0.09 * abs(py - center) / 12
                - 0.075 * min(abs(px - mid), abs(px - mid + 17)) / radius
            )
            if score <= 0.8 or (best and score <= best[0]):
                continue
            patch = view[y0 : y0 + 13, x0 : x0 + 15]
            b, g, r, _ = cv2.mean(patch)
            if max(cv2.mean(patch[3:9, 3:12])) < 155:
                continue
            contrast = cv2.meanStdDev(gray[y0 : y0 + 13, x0 : x0 + 15])[1][0, 0]
            if r - g > 23 and r - b > 10 and g <= 135 and contrast >= 19:
                best = (score, "enemy", px, py)
            elif b - r > 22 and g - r > 7 and contrast >= 13:
                best = (score, "ally", px, py)
    return best


def _chroma(view, x, y, w):
    # A faint red/blue stripe survives on some labels without a level
    # badge. Compare it to the colours immediately above and below it.
    b, g, r = cv2.split(view[y - 9 : y + 9, max(0, x - 6) : x + w].astype(np.float32))
    chroma = np.stack([r - g, b - g], axis=2)
    if x < 6:
        chroma = cv2.copyMakeBorder(chroma, 0, 0, 6 - x, 0, cv2.BORDER_REPLICATE)
    cells = []
    for left, right in ((0, 3), (3, 7), (7, 11), (11, 18), (18, 28), (14, w + 2), (w - 10, w + 4)):
        for top, bottom in ((0, 3), (3, 7), (7, 12), (12, 15), (15, 18)):
            cells.extend(cv2.mean(chroma[top:bottom, left:right])[:2])
    return np.asarray(cells, dtype=np.float32)


class LabelReader:
    def __init__(self):
        path = Path(__file__).with_name("data") / "labels.npz"
        if not path.is_file():
            self.templates = ()
            return
        with np.load(path, allow_pickle=False) as data:
            self.templates = tuple(data[f"t{i}"] for i in range(len(_LABELS)))
            self.weights = data["weights"]
            self.bias = float(data["bias"].item())

    def detect(self, view: np.ndarray) -> list[dict]:
        """Return one observation per readable strip on a 540x960 BGR view.

        Confidence measures text similarity. Positions estimate the feet
        of ground units. The count is only the number printed on the label.
        """
        if view.shape != (960, 540, 3) or view.dtype != np.uint8:
            raise ValueError("Expected a 540x960 BGR uint8 arena view")
        if not self.templates:
            return []
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        results = []
        for score, key, x, y, w in _read(gray, self.templates):
            name, unit, count, distance = _LABELS[key]
            mid = x + w // 2
            badge = _badge(view, gray, mid, y, distance, count)
            feet = y - (26 if name == "goblin-hut" else 15)
            if badge:
                _, team, px, py = badge
                if py > y:
                    feet = py + distance - 15
                if count == 1 and abs(mid - px) > 23:
                    mid = px + 9
            else:
                tint = float(self.weights @ _chroma(view, x, y, w)) + self.bias
                team = "enemy" if tint > 2.8 else "ally" if tint < -2 else "unknown"
            results.append(
                dict(
                    name=name,
                    unit=unit or name,
                    count=count,
                    team=team,
                    x=mid,
                    y=feet,
                    confidence=round(score, 3),
                )
            )
        return results
