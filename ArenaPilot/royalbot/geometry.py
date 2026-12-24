"""Project a portrait screenshot into separate calibrated game, HUD and hand views.

All positions in the world are in continuous tile units. Top left = (0,0),
bottom right = (18,32). Taps go through the inverse mapping using tile centres.
The right-hand commentary in a split video is never passed to a detector.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import cv2
import numpy as np

RECT = tuple[int, int, int, int]
CANONICAL = (540, 960)
# Centre and pitch of the grid in the user's tall video after normalization.
CX, CY, DX, DY = 268.34, 394.75, 29.213, 18.99
# The board model was trained on an independent, shorter Android layout.
NETWORK = (183.26, 293.16, 16.64, 13.36)
TOWERS = ((3.5, 6.5), (14.5, 6.5), (3.5, 25.5), (14.5, 25.5), (9.0, 3.0), (9.0, 29.0))


def point_from_analysis(x: float, y: float):
    return 9.0 + (x - CX) / DX, 16.0 + (y - CY) / DY


def analysis_point(x: float, y: float):
    return CX + (x - 9.0) * DX, CY + (y - 16.0) * DY


def rect_checked(rect, w, h):
    x0, y0, x1, y1 = map(int, rect)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and x1 - x0 >= 180 and y1 - y0 >= 300):
        raise ValueError("Область игры за пределами кадра или слишком мала.")
    return x0, y0, x1, y1


def split_box(w, h):
    return (0, round(171 * h / 848), round(244 * w / 464), round(716 * h / 848))


def _looks_split(frame):
    h, w = frame.shape[:2]
    if abs(w / h - 464 / 848) > 0.016:
        return False
    # Picture-in-picture, black letterbox and a nearly black commentary pane.
    s = cv2.resize(frame, (116, 212), interpolation=cv2.INTER_AREA)
    return (
        float(s[:17].mean()) < 12
        and float(s[-17:].mean()) < 12
        and float(s[49:154, 68:112].mean()) < 62
        and float(s[49:154, :58].mean()) > 52
    )


def _trim_black(frame):
    h, w = frame.shape[:2]
    # Remove *only* fully black borders. Do not zoom the picture on dark arenas.
    p = cv2.resize(frame, (240, max(160, round(240 * h / w))), interpolation=cv2.INTER_AREA)
    p = p.max(axis=2)
    ry = np.flatnonzero((p > 17).mean(1) > 0.25)
    rx = np.flatnonzero((p > 17).mean(0) > 0.25)
    if not len(ry) or not len(rx):
        return 0, 0, w, h
    l, r = round(rx[0] * w / 240), round((rx[-1] + 1) * w / 240)
    t, b = round(ry[0] * h / p.shape[0]), round((ry[-1] + 1) * h / p.shape[0])
    if t < 0.009 * h:
        t = 0
    if b > 0.991 * h:
        b = h
    if l < 0.009 * w:
        l = 0
    if r > 0.991 * w:
        r = w
    if r - l >= 180 and b - t >= 300 and 0.38 < (r - l) / (b - t) < 0.73:
        return l, t, r, b
    return 0, 0, w, h


def _panel_width(img):
    """Estimate hand width from the blue HUD upper edge and not the phone's aspect."""
    h, w = img.shape[:2]
    expected = min(w, h * 0.576)
    y0 = int(h - 0.393 * expected)
    s = cv2.resize(img[y0:], (420, 108), interpolation=cv2.INTER_LINEAR)
    b, g, r = cv2.split(s.astype(np.int16))
    blue = (b > 106) & (b - r > 61) & (g - r > 25) & (b - g > 8)
    frac = blue.mean(1)
    limit = min(0.60, 0.63 * expected / w)
    best = None
    for i in range(2, 46):
        score = frac[i : i + 4].mean() - 0.5 * frac[i - 2 : i].mean() - 0.005 * abs(i - 15)
        if frac[i : i + 4].mean() > limit and (best is None or score > best[0]):
            best = (score, i)
    if best is None:
        return expected, False
    row = best[1]
    cols = np.flatnonzero(blue[row : row + 6].mean(0) > 0.58)
    if not len(cols):
        return expected, False
    width = min(420, 2 * max(210 - cols[0], cols[-1] + 1 - 210) + 2) * w / 420
    height = (108 - row) * (h - y0) / 108
    by_height = height / 0.338
    panel = np.median((expected, width, by_height))
    panel = float(np.clip(panel, expected * 0.93, min(w, expected * 1.05)))
    return panel, True


def _level_badges(img, guess_x, guess_y, dx, dy):
    """Gold tower plaques occur in same-row pairs separated by exactly 11 tiles."""
    h, w = img.shape[:2]
    f = 17.0 / dx
    small = cv2.resize(
        img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    gold = ((hue >= 12) & (hue <= 37) & (sat > 79) & (val > 145)).astype(np.uint8)
    b, g, r = cv2.split(small.astype(np.int16))
    enemy = (r > 124) & (r > b + 35) & (r > g + 35)
    ally = (b > 106) & (b > r + 30) & (g > r + 13)
    # A bright square level sign followed by red or blue HP, with white digits above.
    light = (r > 156) & (b > 152) & (g > 163)

    def density(a, kernel):
        return cv2.boxFilter(a.astype(np.float32), -1, kernel)

    square = density(gold, (11, 11))
    points = {}
    for team in range(2):
        band = density(ally if team else enemy, (33, 9))
        numbers = density(light, (29, 9))
        score = (
            0.62 * square
            + 0.25 * np.roll(band, -22, 1)
            + 0.26 * np.roll(np.roll(numbers, -23, 1), (2 if not team else -2), 0)
        )
        for side in range(2):
            x = round((guess_x + (-6.66 if side == 0 else 4.34) * dx) * f)
            y = round((guess_y + (-12.9 if not team else 9.5) * dy) * f)
            a, c = max(0, x - 17), max(0, y - 35)
            win = score[c : y + 36, a : x + 18]
            if not win.size:
                continue
            yy, xx = np.ogrid[c : c + win.shape[0], a : a + win.shape[1]]
            local = win - 0.041 * ((xx - x) / 14) ** 2 - 0.042 * ((yy - y) / 30) ** 2
            j, i = np.unravel_index(local.argmax(), local.shape)
            if local[j, i] >= 0.31 and square[c + j, a + i] >= 0.235:
                points[(team, side)] = ((a + int(i) + 0.5) / f, (c + int(j) + 0.5) / f, float(local[j, i]))
    return points


def _calibrate_board(img):
    h, w = img.shape[:2]
    cx = w * 0.5
    cy = h * (0.418 if w / h > 0.50 else 0.412)
    dx = min(w * 0.05415, h * 0.02635)
    dy = dx * 0.81
    hits = _level_badges(img, cx, cy, dx, dy)
    spans, shifts, river = [], [], []
    for team in (0, 1):
        l, r = hits.get((team, 0)), hits.get((team, 1))
        if l and r and abs(l[1] - r[1]) < dy * 0.55:
            pitch = (r[0] - l[0]) / 11
            if 0.938 * dx <= pitch <= 1.058 * dx:
                spans.append(pitch)
                shifts.append((l[0] + r[0]) / 2 + 1.16 * pitch)
    if spans:
        dx = float(np.median(spans))
        dy = dx * 0.811
        cx = float(np.clip(np.median(shifts), w * 0.5 - 0.18 * dx, w * 0.5 + 0.18 * dx))
    for (team, side), (bx, by, q) in hits.items():
        expected = cx + (-6.66 if side == 0 else 4.34) * dx
        if abs(bx - expected) < 0.41 * dx:
            river.append(by + (-9.53 if team else 12.94) * dy)
    if len(river) >= 2 and np.percentile(river, 75) - np.percentile(river, 25) <= dy * 1.25:
        cy = float(np.clip(np.median(river), cy - 0.04 * h, cy + 0.04 * h))
    reliable = bool(spans and len(river) >= 2)
    return cx, cy, dx, dy, reliable


def _timer_view(image, width):
    """Keep clock digits visible below Android status bars and inset layouts."""
    scale = 492 / width
    matrix = np.array([[scale, 0, 136 - scale * image.shape[1]], [0, scale, 0]], np.float32)
    patch = cv2.warpAffine(
        image, matrix, (136, 136), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    white = cv2.inRange(patch[:, -100:], (177, 177, 177), (255, 255, 255)) != 0
    horizontal = white.sum(1)
    bands = (horizontal >= 7) & (horizontal < 65)
    edges = np.flatnonzero(np.diff(bands, prepend=False, append=False))
    for a, b in zip(edges[::2], edges[1::2]):
        if not 11 <= b - a <= 26:
            continue
        columns = np.flatnonzero(white[a:b].sum(0) >= 3)
        if not len(columns) or columns[-1] - columns[0] < 29:
            continue
        mid = int((a + b) // 2)
        if mid <= 44:
            break
        # Only a dark clock panel or red overtime panel should be shifted.
        around = patch[a - 6 : b + 4, -78:].astype(np.int16)
        dark = (around[:, :, 1] < 105) & (around[:, :, 0] < 137)
        if dark.mean() >= 0.4:
            top = min(mid - 33, 61)
            return patch[top : top + 75]
    return patch[:75]


@dataclass(frozen=True)
class Layout:
    raw_size: tuple[int, int]
    crop: RECT
    kind: str
    cx: float
    cy: float
    dx: float
    dy: float
    panel_width: float
    aligned: bool
    panel: bool

    @property
    def w(self):
        return self.crop[2] - self.crop[0]

    @property
    def h(self):
        return self.crop[3] - self.crop[1]

    @property
    def is_reference(self):
        return self.kind == "split"

    @classmethod
    def detect(cls, raw: np.ndarray, mode="auto", crop=None, *, video=True):
        h, w = raw.shape[:2]
        if crop is not None:
            rect = rect_checked(crop, w, h)
            kind = "crop"
        elif video and (mode == "split" or (mode == "auto" and _looks_split(raw))):
            rect = rect_checked(split_box(w, h), w, h)
            kind = "split"
        else:
            rect = rect_checked(_trim_black(raw) if mode == "auto" else (0, 0, w, h), w, h)
            kind = "portrait"
        x0, y0, x1, y1 = rect
        image = raw[y0:y1, x0:x1]
        height, width = image.shape[:2]
        if kind == "split":
            return cls(
                (w, h),
                rect,
                kind,
                CX * width / 540,
                CY * height / 960,
                DX * width / 540,
                DY * height / 960,
                width,
                True,
                True,
            )
        if not 0.365 < width / height < 0.82:
            raise ValueError("Укажите портретную область игры. Нужен весь экран вместе с картами.")
        pw, panel = _panel_width(image)
        a, b, c, d, aligned = _calibrate_board(image)
        return cls((w, h), rect, kind, a, b, c, d, pw, aligned, panel)

    def cut(self, raw):
        if raw.shape[:2] != self.raw_size[::-1]:
            raise ValueError("Размер кадра изменился. Выберите источник заново.")
        x0, y0, x1, y1 = self.crop
        return raw[y0:y1, x0:x1]

    def project(self, x, y):
        """Continuous tile units to coordinates local to the game crop."""
        return self.cx + (x - 9) * self.dx, self.cy + (y - 16) * self.dy

    def unproject(self, x, y):
        return 9 + (x - self.cx) / self.dx, 16 + (y - self.cy) / self.dy

    def target(self, col, row):
        if not (0 <= col < 18 and 0 <= row < 32):
            raise ValueError("Клетка вне арены.")
        x, y = self.project(col + 0.5, row + 0.5)
        return self.absolute(x, y)

    def absolute(self, x, y):
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < self.w and 0 <= y < self.h):
            raise ValueError("Точка вне области игры.")
        return int(x) + self.crop[0], int(y) + self.crop[1]

    @property
    def hand_height(self):
        # The hand detector locates the actual panel edge in this view.
        return float(np.clip(self.h / self.panel_width, 1.726, 2.24) * self.panel_width)

    def hand_point(self, x, y):
        return self.w * 0.5 + (x - 270) * self.panel_width / 540, self.h + (y - 960) * self.hand_height / 960

    def center_in_hand(self, box: Iterable[int]):
        x0, y0, x1, y1 = box
        return self.absolute(*self.hand_point(0.5 * (x0 + x1), 0.5 * (y0 + y1)))

    def board_image(self, image, native=True, dest=None):
        """Warp once from the original resolution to the detector's scale."""
        cx, cy, dx, dy = NETWORK if native else (CX, CY, DX, DY)
        ax, ay = dx / self.dx, dy / self.dy
        matrix = np.array([[ax, 0, cx - ax * self.cx], [0, ay, cy - ay * self.cy]], np.float32)
        return cv2.warpAffine(
            image,
            matrix,
            (368, 652) if native else (CANONICAL if dest is None else (540, 720)),
            dst=dest,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def view(self, image):
        if self.is_reference:
            return cv2.resize(image, CANONICAL, interpolation=cv2.INTER_LINEAR)
        view = np.empty((960, 540, 3), np.uint8)
        self.board_image(image, native=False, dest=view[:720])
        # Reproject the bottom strip independently. It scales with the panel,
        # not with the arena, on wide emulators.
        ax, ay = 540 / self.panel_width, 960 / self.hand_height
        if ax == ay == 1 and self.w == 540 and self.h >= 240:
            view[720:] = image[-240:]
        else:
            matrix = np.array([[ax, 0, 270 - ax * self.w / 2], [0, ay, 240 - ay * self.h]], np.float32)
            cv2.warpAffine(
                image, matrix, (540, 240), dst=view[720:], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        # Timer has a fixed offset from the upper-right corner of the viewport.
        view[:75, -136:] = _timer_view(image, self.panel_width)
        return view

    def board_coords(self, x, y, native=True):
        cx, cy, dx, dy = NETWORK if native else (CX, CY, DX, DY)
        return 9 + (x - cx) / dx, 16 + (y - cy) / dy
