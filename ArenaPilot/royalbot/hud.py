"""Read the player-visible HUD from a 540 × 960 BGR arena view.

Everything here describes *one* frame. No observation is silently carried over
from the previous frame. A missing number is distinct from a destroyed tower
or a zero balance. The caller handles the history and the deployment guard.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from .vision_runtime import VisionSession

_DATA = Path(__file__).with_name("data")
_DIGESTS = {
    "timer": "abef7808bbfe0b67b04a287f707b3a2e78e59f2983af2df9cc7c80b1c1cdcdaf",
    "elixir": "39b8ef9a1f0bd1ba1e2c8b4410990928c4e9bfcd85773ee6df1cc746b45b8f92",
    "towers": "74b5357ad631a8898f09a3fb011c4eabf84f099b13e2644d8f0a2c6f09cda760",
}
_TIME_PATTERN = re.compile(r"(\+?)([0-3]):([0-5][0-9])")
_RADIANS = np.linspace(-2.0, 3.54, 48, dtype=np.float32)
_RING_SCALE = np.asarray([0.54, 0.74, 0.96, 1.04, 1.12, 1.20, 1.29, 1.37])[:, None]
_COSINES = _RING_SCALE * np.cos(_RADIANS)
_SINES = _RING_SCALE * np.sin(_RADIANS)


def _decode(probabilities: np.ndarray) -> tuple[str, float]:
    """Collapse contiguous CTC runs before removing blank symbols."""
    # Short OCR strips. Only the winning score of each nonblank run matters.
    chars, digits = [], []
    prev = 0
    for i, symbol in enumerate(probabilities.argmax(axis=1).tolist()):
        if symbol != prev:
            if symbol:
                chars.append(" 0123456789:+"[symbol])
            if 1 <= symbol <= 11:
                digits.append(float(probabilities[i, symbol]))
            prev = symbol
        elif 1 <= symbol <= 11:
            digits[-1] = max(digits[-1], float(probabilities[i, symbol]))
    return "".join(chars), min(digits, default=0.0)


class _Reader:
    """Local inference. Reuse an OCR result only for pixel-identical input."""

    def __init__(self, kind: str):
        path = _DATA / f"hud_{kind}.onnx"
        model = path.read_bytes()
        if hashlib.sha256(model).hexdigest() != _DIGESTS[kind]:
            raise RuntimeError(f"Файл распознавания повреждён — {path.name}")
        self.batch = {"timer": 3, "towers": 6, "elixir": 3}[kind]
        self._session = VisionSession(model, batch=self.batch)
        self._input = self._session.get_inputs()[0]
        self._previous = None

    def __call__(self, patches: list[np.ndarray]) -> list[tuple[str, float]]:
        if not patches:
            return []
        n = max(self.batch, len(patches)) if self._session.gpu else len(patches)
        canvas = np.zeros((n, *self._input.shape[1:]), dtype=np.uint8)
        for dest, bgr in zip(canvas, patches):
            h, w = bgr.shape[:2]
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=dest[:h, :w])
        if self._previous is not None:
            previous, readings = self._previous
            if len(patches) == len(readings) and np.array_equal(canvas, previous):
                return list(readings)
        scores = self._session.run(None, {self._input.name: canvas})[0]
        readings = [_decode(p) for p in scores[:len(patches)]]
        self._previous = canvas, tuple(readings)
        return readings


def _at(
    image: np.ndarray,
    anchor: tuple[float, float],
    target: tuple[float, float],
    scale: tuple[float, float],
    size: tuple[int, int],
    sharpen: float = 0.0,
) -> np.ndarray:
    """Move a detected landmark to the same point on the OCR canvas."""
    sx, sy = scale
    tx = target[0] - sx * anchor[0]
    ty = target[1] - sy * anchor[1]
    result = cv2.warpAffine(image, np.float32([[sx, 0, tx], [0, sy, ty]]), size)
    if sharpen:
        blur = cv2.GaussianBlur(result, (5, 5), 0.8)
        result = cv2.addWeighted(result, 1 + sharpen, blur, -sharpen, 0)
    return result


def _span(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.asarray(mask, bool), prepend=False, append=False)).tolist()
    return list(zip(edges[::2], edges[1::2]))


def _timer(frame: np.ndarray, model: _Reader) -> tuple[int | None, bool | None, float]:
    roi = frame[:90, -100:]
    # A portrait device and a landscape emulator with a portrait game window
    # can have the same board but different amounts of UI above the clock.
    white = cv2.inRange(roi, (177, 177, 177), (255, 255, 255)).sum(axis=1) // 255
    lines = [(a, b) for a, b in _span((white >= 7) & (white < 65)) if 10 <= b - a <= 29 and a < 54]
    if not lines:
        return None, None, 0.0
    a, b = lines[0]
    center = (a + b - 1) / 2
    wide = cv2.resize(roi[:46], (64, 37))
    # Captions near the top edge of recordings must not turn into digits.
    wide[:6] = 0
    standard = cv2.resize(roi[:55, -90:], (64, 37))
    sy = 13 / max(13, b - a)
    aligned = _at(roi, (54.0, center), (35.0, 24.0), (0.65, sy), (64, 37))
    aligned[:6] = 0
    readings = model([wide, standard, aligned])
    ranked = []
    for value, certainty in readings:
        match = _TIME_PATTERN.fullmatch(value)
        if not match or certainty < 0.84:
            continue
        sign, minutes, seconds = match.groups()
        remaining = int(minutes) * 60 + int(seconds)
        if remaining <= 180:
            ranked.append((certainty, remaining, bool(sign)))
    if not ranked:
        # A narrow leading 1 can disappear under the first three resizes.
        # Retry with a taller digit area and require agreement across widths.
        bottom = min(90, b + 7)
        if bottom < 40 or bottom > 63:
            return None, None, 0.0
        left, right = model([cv2.resize(roi[:bottom, -width:], (64, 37)) for width in (90, 100)])
        match = _TIME_PATTERN.fullmatch(left[0])
        conf = min(left[1], right[1])
        if left[0] != right[0] or not match or conf < 0.94:
            return None, None, 0.0
        sign, minutes, seconds = match.groups()
        remaining = int(minutes) * 60 + int(seconds)
        if remaining > 180:
            return None, None, 0.0
        ranked.append((conf, remaining, bool(sign)))
    ranked.sort(reverse=True)
    conf, seconds, sign = ranked[0]
    if any(n != seconds and c > 0.94 for c, n, _ in ranked[1:]):
        return None, None, 0.0
    blue, green, red = roi[max(0, a - 13) : b + 3, 10:].astype(np.int16).transpose(2, 0, 1)
    red_area = np.mean((red > 127) & (red - green > 52) & (red - blue > 45))
    overtime = bool(red_area > 0.25 or (sign and red_area > 0.10))
    if overtime and seconds > 120:
        return None, None, 0.0
    return seconds, overtime, conf


def _read_number(frame: np.ndarray, model: _Reader, covered: bool) -> tuple[int | None, float]:
    roi = frame[906:, 94:232].copy()
    if covered:
        # A sticker can obscure the bar but leave the number intact. Suppress
        # only a wide white object attached to the bottom, away from the digit.
        solid = (roi[37:50].min(axis=2) > 216).mean(axis=0) > 0.9
        for start, stop in _span(solid):
            if 63 <= start <= 100 and stop - start > 10:
                roi[:, start:] = roi[:, 47:48]
                break
    patches = [
        _at(roi, (67, 27), (14, 12), (0.68, 0.80), (32, 28)),
        _at(roi, (67, 27), (14, 12), (0.61, 0.72), (32, 28), 0.65),
    ]
    outputs = model(patches)
    confident = [
        (int(v), p)
        for v, p in outputs
        if p >= 0.90 and v.isdigit() and 0 <= int(v) <= 10 and str(int(v)) == v
    ]
    if not confident or len({number for number, _ in confident}) != 1:
        return None, 0.0
    digit, confidence = max(confident, key=lambda it: it[1])
    if len(confident) < 2 and confidence < 0.98:
        return None, 0.0
    return digit, confidence


def _bar(frame: np.ndarray, cy: int) -> tuple[float | None, float, bool]:
    """Measure the coloured fill to sub-unit precision.

    Test for the empty dark-blue track as well as the filled pink track.
    Treat white captions, black letterboxes and fading HUDs as *unknown*.
    """
    patch = frame[cy - 6 : cy + 7, 147:517]
    b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
    pink = (r > 140) & (b > 142) & (r - g > 30) & (b - g > 27)
    tint = (r > 211) & (b > 217) & (g > 160) & (r - g > 12) & (b - g > 12)
    track = (b > 57) & (b < 213) & (r < 94) & (g < 135) & (b - r > 40) & (b - g > 21)
    coverage = ((pink | tint | track)[:, 40:]).mean()
    caption = float(((r > 212) & (g > 212) & (b > 212))[:, 40:].mean()) > 0.32
    if caption or coverage < 0.78:
        return None, 0.0, caption
    # Ignore the number printed over the first segment. Selection borders
    # and segment dividers are thin, so a short gap is harmless.
    active = (pink | tint).mean(axis=0) > 0.43
    segments = _span(active)
    end = 0
    for start, stop in segments:
        if stop - start < 3 or stop < 26:
            continue
        if start > max(38, end + 8):
            if stop - start > 12:
                return None, 0.0, False
            break
        end = stop
    if not end:
        if track[:, 44:].mean() < 0.78:
            return None, 0.0, False
        return 0.0, 0.80, False
    value = min(10.0, end / 37.0)
    if value > 9.91:
        value = 10.0
    return round(value, 2), float(min(0.98, coverage)), False


def _elixir(frame: np.ndarray, model: _Reader) -> tuple[float | None, int | None, str, float, bool]:
    b, g, r = frame[910:, 105:149].astype(np.int16).transpose(2, 0, 1)
    drop = (r > 162) & (b > 150) & (g < 175) & (r - g > 60) & (b - g > 60)
    if drop.sum() < 265:
        return None, None, "unknown", 0.0, False
    y = int(round(910 + np.nonzero(drop)[0].mean()))
    if not 922 <= y <= 949:
        return None, None, "unknown", 0.0, False
    estimate, quality, caption = _bar(frame, y)
    digit, confidence = _read_number(frame, model, caption)
    if estimate is not None:
        if digit is not None:
            # Small offsets arise from the card selection outline and scaling.
            # Contradictory inputs are unsafe to use for placement.
            if not -0.27 <= estimate - digit <= 1.18:
                return None, None, "unknown", 0.0, True
            estimate = max(float(digit), min(estimate, digit + 0.99))
            quality = min(confidence, max(0.94, quality))
        elif estimate == 0:
            # The first part of the track lies under the elixir number.
            return None, None, "unknown", 0.0, True
        return estimate, digit, "bar", quality, True
    if digit is not None:
        return None, digit, "digit", confidence, True
    return None, None, "unknown", 0.0, True


_BADGES = ((76, 80, 183), (396, 80, 183), (76, 538, 641), (396, 538, 641),
           (219, 0, 90), (219, 662, 777))
_BADGE_PRIOR = 1 / (1 + ((np.arange(103) - np.array([[71], [71], [36], [36]])) / 40)**2)


def _tower_badges(frame: np.ndarray):
    """Find all six golden level badges in one pass, padding outside each ROI."""
    patches = np.zeros((6, 115, 35, 3), np.int16)
    for i, (x, start, end) in enumerate(_BADGES):
        half = 12 if i < 4 else 17
        patches[i, :end-start, 17-half:18+half] = frame[start:end, x-half:x+half+1]
    b, g, r = patches.transpose(3, 0, 1, 2)
    gold = (r > 154) & (g > 120) & (r > g - 5) & (r - g < 85) & (g > b + 55)
    rows = gold.sum(axis=2, dtype=np.float32)
    smoothed = cv2.blur(rows, (17, 1), borderType=cv2.BORDER_CONSTANT)
    smoothed[:4, :103] *= _BADGE_PRIOR
    labels = [None] * 6
    for i, (bx, start, end) in enumerate(_BADGES):
        y = int(smoothed[i, :end-start].argmax())
        if smoothed[i, y] < (3.2 if i < 4 else 7.5):
            continue
        local = gold[i, max(0, y - 8):y + 9]
        x = float(np.nonzero(local)[1].mean()) - 17
        labels[i] = bx + (0 if abs(x) < 3 else round(x)), start + y
    return labels


def _health_colour(frame: np.ndarray, x: int, y: int, ally: bool) -> float:
    b, g, r = frame[max(0, y - 5) : y + 10, x + 12 : x + 77].astype(np.int16).transpose(2, 0, 1)
    if ally:
        fill = (b > 145) & (g > 98) & (b - r > 58) & (b - g > 16)
    else:
        fill = (r > 151) & (r - g > 85) & (r - b > 24)
    return float((fill.sum(axis=0) > 3).mean())


def _health(frame: np.ndarray, model: _Reader) -> tuple[list, list, list, list, list]:
    # Separate slots let a destroyed or occluded tower stay unknown.
    labels = _tower_badges(frame)
    patches, slots = [], []
    colours = [0.0] * 6
    for i, point in enumerate(labels):
        if point is None:
            continue
        x, y = point
        ally = i in (2, 3, 5)
        colours[i] = _health_colour(frame, x, y, ally)
        if i >= 4:
            if colours[i] < 0.15:
                continue
            patch = _at(frame, point, (8, 11 if ally else 19), (0.55, 0.58), (78, 32))
        elif ally:
            patch = _at(frame, point, (9, 9), (0.65, 0.78), (64, 32), 0.8)
        else:
            patch = _at(frame, point, (9, 18), (0.72, 0.68), (64, 32), 0.75)
        patches.append(patch)
        slots.append(i)

    scores = [0.0] * 6
    values: list[int | None] = [None] * 6

    def valid(i: int, text: str, conf: float) -> bool:
        if not text or not text.isdigit() or text[0] == "0" or len(text) > 4:
            return False
        if conf < (0.91 if i >= 4 or len(text) < 3 else 0.82):
            return False
        if i < 4 and (int(text) > 6500 or (int(text) < 100 and colours[i] > 0.39)):
            return False
        if i < 4 and int(text) < 500 and colours[i] > 0.66:
            # Missing digits from an overlay do not fit a mostly full bar.
            return False
        return True

    retry, missed = [], []
    for i, (text, conf) in zip(slots, model(patches)):
        if valid(i, text, conf):
            values[i], scores[i] = int(text), conf

    # Do not run two extra OCR passes on a collapsed tower's empty plaque.
    rubble = [values[i] is None and colours[i] <= .065 and values[4+i//2] is not None
              and _rubble(frame, i) for i in range(4)]
    for i in range(4):
        if labels[i] is None or values[i] is not None or rubble[i]:
            continue
        retry.append(_at(frame, labels[i], (9, 11 if i >= 2 else 18), (0.62, 0.68), (64, 32)))
        missed.append(i)

    for i, (text, conf) in zip(missed, model(retry)):
        if valid(i, text, conf) and conf >= 0.90:
            values[i], scores[i] = int(text), conf
    # Enemy and friendly numbers have different backgrounds. Shorten the
    # friendly crop if the nameplate above the bar crowds its digits.
    retry, missed = [], []
    for i in (2, 3):
        if labels[i] is None or values[i] is not None or rubble[i]:
            continue
        missed.append(i)
        retry.append(_at(frame, labels[i], (9, 8), (0.60, 0.75), (64, 32)))
        retry.append(_at(frame, labels[i], (9, 8), (0.70, 0.75), (64, 32), 1.4))
    decoded = model(retry)
    for j, i in enumerate(missed):
        candidates = [(text, p) for text, p in decoded[j * 2 : j * 2 + 2] if p >= 0.94 and valid(i, text, p)]
        if len({s for s, p in candidates}) == 1:
            text, score = max(candidates, key=lambda a: a[1])
            values[i], scores[i] = int(text), score
    visible = [
        point is not None and (values[i] is not None or colours[i] > 0.065) for i, point in enumerate(labels)
    ]
    return values, scores, visible, [p[1] if p else None for p in labels], rubble


def _rubble(frame, slot):
    """Broken stone rim enclosing exposed wood, in the calibrated board view."""
    x = 108 if slot % 2 == 0 else 429
    y = 215 if slot < 2 else 578
    def colour(dx, dy):
        return cv2.mean(frame[y+dy-4:y+dy+4, x+dx-6:x+dx+6])[:3]
    b, g, r = colour(0, 0)
    if not (r > g+18 and g > b+15 and r-b > 55):
        return False
    for dx, dy in ((-22, 0), (22, 0), (0, -14), (0, 17)):
        blue, green, red = colour(dx, dy)
        if not (blue > b+30 and green > g+10 and red-blue < 64 and green > 135):
            return False
    return True


def _no_ability() -> dict:
    return {"visible": False, "ready": False, "confidence": 0.0, "box": [0, 0, 0, 0], "cost": None}


def _ability(frame: np.ndarray, digits: _Reader) -> dict:
    """Find a round ability button with a small purple price at upper left."""
    area = frame[610:815, 396:540]
    b, g, r = area.astype(np.int16).transpose(2, 0, 1)
    purple = (b > 88) & (r > 104) & (g < 140) & (r - g > 30) & (b - g > 30) & (abs(b - r) < 90)
    count, _, stats, centers = cv2.connectedComponentsWithStats(purple.astype(np.uint8))
    for j in range(1, count):
        _, _, w, h, size = map(int, stats[j])
        if not (16 <= w <= 36 and 15 <= h <= 36 and 0.72 < w / h < 1.52 and 0.28 < size / (w * h) < 0.90):
            continue
        x, y = centers[j] + [396, 610]
        cx, cy = int(round(x + 1.05 * w)), int(round(y + 0.80 * h))
        rx, ry = int(round(1.35 * w)), int(round(1.24 * h))
        if not (436 <= cx <= 507 and 642 <= cy <= 783 and cx + rx < 540):
            continue
        xs = np.rint(cx + rx * _COSINES).astype(np.int32).clip(0, 539)
        ys = np.rint(cy + ry * _SINES).astype(np.int32)
        samples = frame[ys, xs]
        intensity = samples.max(axis=2)
        centre = intensity[:2].mean()
        dark_ring = float((intensity[2:] < 93).mean(axis=1).max())
        contrast = float(centre - intensity[2:].mean(axis=1).min())
        if dark_ring < 0.42 or contrast < 40:
            continue
        saturation = np.ptp(samples[:2], axis=2)
        coloured = float(((saturation > 49) & (intensity[:2] > 137)).mean())
        prices = digits(
            [
                _at(frame, (x, y - 1), (14, 12), (28 / w, 28 / h), (32, 28), 0.8),
                _at(frame, (x, y - 1), (14, 12), (30 / w, 26 / h), (32, 28), 0.6),
            ]
        )
        if prices[0][0] != prices[1][0] or prices[0][0] not in {"1", "2", "3", "4"}:
            continue
        cost = int(prices[0][0])
        confidence = min(
            prices[0][1],
            prices[1][1],
            0.58 + dark_ring * 0.55,
            0.60 + contrast / 220,
            0.78 + coloured * 0.47,
        )
        if confidence < 0.70:
            continue
        return {
            "visible": True,
            "ready": bool(confidence >= 0.90 and coloured > 0.28 and centre > 145),
            "confidence": round(float(confidence), 4),
            "box": [cx - rx, cy - ry, cx + rx, cy + ry],
            "cost": cost,
        }
    return _no_ability()


class HudReader:
    """Single-frame readout. Coordinates refer to the normalised arena."""

    def __init__(self):
        self._clock = _Reader("timer")
        self._elixir = _Reader("elixir")
        self._hp = _Reader("towers")

    @staticmethod
    def _check(frame: np.ndarray):
        if not isinstance(frame, np.ndarray) or frame.shape != (960, 540, 3) or frame.dtype != np.uint8:
            raise ValueError("Ожидается BGR-кадр размером 540×960 с uint8.")

    def ability(self, frame: np.ndarray) -> dict:
        """Detect visual readiness. The planner still needs an elixir check."""
        self._check(frame)
        return _ability(frame, self._elixir)

    def read(self, frame: np.ndarray, pool=None) -> dict:
        self._check(frame)
        towers = pool.submit(_health, frame, self._hp) if pool else None
        clock, overtime, clock_conf = _timer(frame, self._clock)
        balance, digit, source, elixir_conf, drop = _elixir(frame, self._elixir)
        ability = self.ability(frame) if drop and clock is not None else _no_ability()
        hp, scores, visible, levels, rubble = towers.result() if towers else _health(frame, self._hp)
        number_count = sum(n is not None for n in hp[:4])
        evidence = []
        if clock is not None:
            evidence.append("clock")
        if number_count:
            evidence.append("towers")
        if drop:
            evidence.append("elixir_drop")
        if source != "unknown":
            evidence.append("elixir_" + source)
        # Multiple independent cues are necessary. A frozen timer after the
        # last crown without a hand and elixir drop must not enable an action.
        certainty = (
            clock_conf * 0.36 + 0.25 * drop + 0.20 * elixir_conf + 0.19 * min(number_count / 2.0, 1.0)
        )
        if not drop or clock is None or number_count == 0 or clock == 0:
            certainty = min(certainty, 0.48)
        multiplier = None
        if clock is not None:
            # Standard 1v1 schedule. Custom modes must provide their own clock.
            multiplier = (2 if overtime else 1) + int(clock <= 60)
        return {
            "clock": clock,
            "overtime": overtime,
            "multiplier": multiplier,
            "clock_confidence": round(clock_conf, 4),
            "hp": hp[:4],
            "king_hp": hp[4:],
            "hp_confidence": [round(c, 4) for c in scores[:4]],
            "hp_visible": visible[:4],
            "rubble": rubble,
            "hp_y": levels[:4],
            "elixir": balance,
            "elixir_digit": digit,
            "elixir_source": source,
            "elixir_confidence": round(elixir_conf, 4),
            "ability": ability,
            "confidence": round(certainty, 4),
            "evidence": evidence,
        }
