"""Local, single-frame perception of troops and buildings.

The tile network reports feet, including ground projections for airborne
units. Boxes around these points are estimates for display. If a level
badge is visible but its unit is ambiguous, keep the observation untyped.
Tracker state, card rotation and decisions are intentionally separate.
"""

from __future__ import annotations

import hashlib
import os
from threading import local
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .geometry import CX, CY, DX, DY, NETWORK, TOWERS


_DATA = Path(__file__).with_name("data")
_HASH = "65600908b448a72d94d470b234868105a3425059bbaddb365b7976d71f7d3c67"
_NX, _NY, _SX, _SY = NETWORK
_MATRIX = np.array([[_SX / DX, 0, _NX - CX * _SX / DX], [0, _SY / DY, _NY - CY * _SY / DY]], np.float32)

# Output channel pairs, in the order of the PBatch23888 weights.
# Even channels are friendly. See data/board_LICENSE.txt.
UNITS = tuple(
    """
archer archer-queen balloon bandit barbarian barbarian-hut bat battle-healer
battle-ram bomb-tower bomber bowler brawler cannon cannon-cart dark-prince
dart-goblin electro-dragon electro-giant electro-spirit electro-wizard
elite-barbarian elixir-collector elixir-golem-large elixir-golem-medium
elixir-golem-small executioner fire-spirit firecracker fisherman flying-machine
furnace giant giant-skeleton giant-snowball goblin goblin-cage goblin-drill
goblin-hut golden-knight golem golemite guard heal-spirit hog hog-rider
baby-dragon hunter ice-golem ice-spirit ice-wizard inferno-dragon inferno-tower
knight lava-hound lava-pup little-prince lumberjack magic-archer mega-knight
mega-minion mighty-miner miner minion minipekka monk mortar mother-witch
musketeer night-witch pekka phoenix-egg phoenix-large phoenix-small prince
princess ram-rider rascal-boy rascal-girl royal-ghost royal-giant royal-guardian
royal-hog royal-recruit skeleton skeleton-dragon skeleton-king sparky spear-goblin
tesla tombstone valkyrie wall-breaker witch wizard x-bow zappy berserker
boss-bandit goblin-demolisher goblin-giant goblin-machine goblinstein
goblinstein-doctor rune-giant skeleton-barrel spirit-empress
spirit-empress-mounted suspicious-bush bomb
""".split()
)

_CARDS = {
    "archer": "archers",
    "barbarian": "barbarians",
    "bat": "bats",
    "brawler": "goblin-cage",
    "elite-barbarian": "elite-barbarians",
    "elixir-golem-large": "elixir-golem",
    "elixir-golem-medium": "elixir-golem",
    "elixir-golem-small": "elixir-golem",
    "goblin": "goblins",
    "goblinstein-doctor": "goblinstein",
    "golemite": "golem",
    "guard": "guards",
    "hog": "mother-witch",
    "lava-pup": "lava-hound",
    "minion": "minions",
    "minipekka": "mini-pekka",
    "phoenix-egg": "phoenix",
    "phoenix-large": "phoenix",
    "phoenix-small": "phoenix",
    "rascal-boy": "rascals",
    "rascal-girl": "rascals",
    "royal-guardian": "little-prince",
    "royal-hog": "royal-hogs",
    "royal-recruit": "royal-recruits",
    "skeleton": "skeletons",
    "skeleton-dragon": "skeleton-dragons",
    "spear-goblin": "spear-goblins",
    "spirit-empress-mounted": "spirit-empress",
    "wall-breaker": "wall-breakers",
    "zappy": "zappies",
}
_AIR = frozenset(
    """
balloon bat baby-dragon electro-dragon flying-machine inferno-dragon lava-hound
lava-pup mega-minion minion phoenix-large phoenix-small skeleton-barrel
skeleton-dragon spirit-empress-mounted
""".split()
)
_JUMP = frozenset("dark-prince hog hog-rider prince ram-rider royal-hog".split())
_SMALL = frozenset(
    """
bat electro-spirit fire-spirit goblin heal-spirit hog ice-spirit lava-pup minion
royal-hog skeleton spear-goblin wall-breaker elixir-golem-small
""".split()
)
_LARGE = frozenset(
    """
barbarian-hut bomb-tower bowler elixir-collector elixir-golem-large flying-machine
giant giant-skeleton goblin-cage goblin-giant goblin-hut golem mega-knight
pekka royal-giant skeleton-king sparky x-bow
""".split()
)
_EXCLUDE = {"bomb", "giant-snowball"}
_SIZES = {
    "balloon": (45, 59),
    "electro-giant": (55, 66),
    "inferno-tower": (40, 67),
    "skeleton-barrel": (40, 60),
    "furnace": (28, 29),
    "phoenix-egg": (20, 19),
    "archer": (21, 24),
    "musketeer": (23, 33),
    "skeleton-dragon": (37, 36),
    "baby-dragon": (39, 38),
    "cannon": (39, 44),
}


class _Badge(NamedTuple):
    x: float
    y: float
    team: str
    strength: float
    hp: float | None


def _size(unit):
    default = (18, 19) if unit in _SMALL else (45, 48) if unit in _LARGE else (30, 34)
    return _SIZES.get(unit, default)


def _can_stand(unit, col, row, destroyed):
    """Keep live towers and off-bridge water from appearing as troops."""
    if not (0 <= col < 18 and 0 <= row < 32):
        return False
    if unit in _AIR or unit == "phoenix-egg":
        return True
    if abs(row - 16) < 0.84 and min(abs(col - 3.5), abs(col - 14.5)) > 1.65 and unit not in _JUMP:
        return False
    for i, (x, y) in enumerate(TOWERS):
        radius = 1.24 if i < 4 else 1.74
        if i not in destroyed and abs(col - x) < radius and abs(row - y) < radius:
            return False
    return True


def _health(frame, x, y, team):
    """Read the pink/blue stripe to the right of a level badge, if intact.

    Check both the filled and empty parts. A missing bar is not evidence
    that the unit has full health or that its health has reached zero.
    """
    strip = frame[y - 1 : y + 2, x + 5 : x + 41].astype(np.float32).mean(axis=0)
    if len(strip) < 11:
        return 0.0, None
    if team == "enemy":
        full, empty = (138, 82, 245), (72, 49, 94)
    else:
        full, empty = (252, 205, 110), (111, 80, 63)
    filled = np.sum((strip - np.array(full, np.float32)) ** 2, axis=1) < 65**2
    depleted = np.sum((strip - np.array(empty, np.float32)) ** 2, axis=1) < 39**2
    # H.264 darkens short red bars. Accept them only beside an intact empty tail.
    if team == "enemy" and 158 <= strip[0, 2] <= 245 and not filled[0]:
        b, g, r = strip[:7].T
        dim = (r >= 158) & (r >= g + 85) & (r >= b + 58) & (b > 54) & (b > g + 15)
        end = int(np.argmin(dim))
        if 2 <= end <= 6 and depleted[end + 1:end + 11].sum() == 10:
            filled[:end] = True
    valid = filled | depleted
    missing = np.flatnonzero(~valid[:-1] & ~valid[1:])
    length = int(missing[0]) if len(missing) else len(valid)
    if not 10 <= length <= 33 or not filled[:3].any():
        return 0.0, None
    if valid[:length].mean() < 0.90:
        return 0.0, None
    n = int(filled[:length].sum())
    if n < 2 or filled[n + 1 : length].any() or depleted[: max(0, n - 1)].any():
        return 0.0, None
    return 0.5 * (length + 4), round(n / length, 2)


def _python_badges(frame):
    """A colour ring around bright level digits. Suppress fixed HUD badges."""
    # Keep the full 7-pixel filter border around the permitted centres.
    view = frame[40:482, 26:340]
    b, g, r = cv2.split(view)
    red = (cv2.subtract(r, g) > 30) & (cv2.subtract(r, b) > 12) & (r > 63) & ((b > 127) | (cv2.add(b, b) > g))
    blue = (cv2.subtract(b, r) > 29) & (cv2.subtract(g, r) > 16) & (cv2.subtract(g, b) < 10) & (b > 72)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    white = (gray > 171) & (r > 146) & (g > 140) & ((b > 132) | ((r > 195) & (g > 148)))

    def density(a, n):
        return cv2.boxFilter(a.view(np.uint8), cv2.CV_32F, (n, n))

    light = density(white, 5)
    centre = density(gray, 5)
    edge = (121 * density(gray, 11) - 25 * centre) / 96
    shadow = density(gray < 90, 11)
    allowed = (light > 0.1) & (light < 0.85) & (centre > edge + 30) & (shadow > 0.04)
    allowed[:9] = allowed[433:] = False
    allowed[:, :9] = allowed[:, 305:] = False
    for x, y in ((94, 120), (274, 120), (94, 423), (274, 423), (184, 52), (184, 442)):
        allowed[max(0,y-54):y-25, x-56:x+5] = False
    # Compute the contrast and ring score only at possible digit centres.
    candidates = cv2.findNonZero(allowed.view(np.uint8))
    if candidates is None:
        return []
    xx, yy = candidates.reshape(-1, 2).T
    centre, edge, light, shadow = (v[yy, xx] for v in (centre, edge, light, shadow))
    contrast = (
        0.20 * np.minimum((centre - edge) / 100, 1)
        + 0.24 * np.minimum(light / 0.4, 1)
        + 0.16 * np.minimum(shadow / 0.25, 1)
    )
    result = []
    for tint, team in ((red, "enemy"), (blue, "ally")):
        area = 81 * density(tint, 9)[yy, xx]
        ring = (area - 25 * density(tint, 5)[yy, xx]) / 56
        around = (225 * density(tint, 15)[yy, xx] - area) / 144
        values = 0.48 * ring + 0.15 * (ring - around) + contrast
        if values.max() < 0.89:
            continue
        score = np.zeros(gray.shape, np.float32)
        score[yy, xx] = values
        peaks = (values >= 0.89) & (values == cv2.dilate(score, np.ones((9, 9), np.uint8))[yy, xx])
        for iy, ix in zip(yy[peaks][:60], xx[peaks][:60]):
            x, y = int(ix), int(iy)
            strength = float(score[y, x])
            x,y=x+26,y+40
            shift, hp = _health(frame, x, y, team)
            if hp is None and (strength < 0.968 or team == "ally"):
                continue
            result.append(_Badge(x + shift, y, team, strength, hp))
    return result


def _load_scanner():
    import os
    import ctypes as ct
    if os.name!="nt" or os.getenv("ARENA_PORTABLE")=="1":
        return None
    try:
        path=_DATA/"vision19.dll"
        if hashlib.sha256(path.read_bytes()).hexdigest()!="e46880cf7a867af6ad83f057907473138435de210a06b77e292e99cc7502d475":
            return None
        scan=ct.CDLL(str(path)).scan19
        scan.argtypes=[ct.c_void_p,ct.c_int]*4
        scan.restype=ct.c_int
        return scan
    except (OSError,AttributeError):
        return None


_scan=_load_scanner()
_work=local()


def _badges(frame):
    if (_scan is None or frame.shape!=(652,368,3) or frame.dtype!=np.uint8
            or not frame.flags.c_contiguous):
        return _python_badges(frame)
    scratch=_work
    if not hasattr(scratch,'buf'):
        scratch.buf=np.zeros((505,369,5),np.uint32)
        scratch.output=np.empty((120,4),np.float32)
    gray=cv2.cvtColor(frame[:504],cv2.COLOR_BGR2GRAY)
    buf,out=scratch.buf,scratch.output
    n=_scan(frame.ctypes.data,frame.nbytes,gray.ctypes.data,gray.nbytes,
            buf.ctypes.data,buf.nbytes,out.ctypes.data,len(out))
    if n<0:
        return _python_badges(frame)
    result=[]
    for xx,yy,score,side in out[:n]:
        x,y,team=int(xx),int(yy),"ally" if side else "enemy"
        shift,hp=_health(frame,x,y,team)
        if hp is None and (float(score)<.968 or side):
            continue
        result.append(_Badge(x+shift,y,team,float(score),hp))
    return result


def _best_badge(badges, x, y, unit, used):
    _, height = _size(unit)
    # Air units project onto the ground a little below the sprite.
    target_y = y - height - (14 if unit in _AIR else 2)
    closest, distance = None, 1.0
    for i, badge in enumerate(badges):
        if i in used:
            continue
        d = ((badge.x - x) / 17) ** 2 + ((badge.y - target_y) / 20) ** 2
        if d < distance:
            closest, distance = i, d
    return closest


def _unit_result(unit, team, x, y, confidence, hp=None, box=None):
    if box is None:
        w, h = _size(unit)
        bottom = y - (13 if unit in _AIR else 0)
        box = [x - w * 0.5, bottom - h, x + w * 0.5, bottom]
    return {
        "unit": unit,
        "name": _CARDS.get(unit, unit),
        "team": team,
        "x": float(x),
        "y": float(y),
        "box": list(map(float, box)),
        "confidence": float(confidence),
        "hp": hp,
    }


def _decode(probs, offsets, badges, destroyed):
    """Consolidate neighbouring cells that voted for the same foot."""
    hits = np.flatnonzero(probs >= 0.22)
    if not hits.size:
        return [], set()
    cls, rows, cols = np.unravel_index(hits, probs.shape)
    scores = probs[cls, rows, cols]
    kept = []
    used = set()
    for idx in np.argsort(-scores)[:240]:
        c, r, k = int(cls[idx]), int(rows[idx]), int(cols[idx])
        unit = UNITS[c // 2]
        if unit in _EXCLUDE:
            continue
        team = "enemy" if c % 2 else "ally"
        score = float(scores[idx])
        row = (r + float(offsets[0, r, k])) * 0.5
        col = (k + float(offsets[1, r, k])) * 0.5
        if not _can_stand(unit, col, row, destroyed):
            continue
        x, y = _NX + (col - 9) * _SX, _NY + (row - 16) * _SY
        if any(
            ((a["x"] - x) / _SX) ** 2 + ((a["y"] - y) / _SY) ** 2 < (0.70 if unit in _SMALL else 0.86) ** 2
            and (a["unit"] in _AIR) == (unit in _AIR)
            for a in kept
        ):
            continue
        badge_id = _best_badge(badges, x, y, unit, used)
        badge = badges[badge_id] if badge_id is not None else None
        if badge is not None:
            team = badge.team
            used.add(badge_id)
        if badge is None and score < 0.40:
            continue
        if not badge and score < 0.52 and probs[c ^ 1, r, k] > 0.72 * score:
            continue
        if badge is not None and score < 0.32:
            unit = "unknown"
        # Arena ornaments, clan emblems and the multiplier can look like
        # flying units. These regions alone cannot establish a threat.
        if badge is None and (
            (row < 2.45 and (col < 5 or col > 13))
            or (abs(row - 16) < 1.55 and (col < 1.5 or col > 16.5))
        ):
            continue
        entry = _unit_result(unit, team, x, y, score, badge.hp if badge else None)
        entry["badge"] = badge is not None
        kept.append(entry)
        if len(kept) >= 45:
            break
    return kept, used


def _add_unknowns(kept, badges, used, destroyed, *, require_health=False):
    for i, badge in enumerate(badges):
        # A red decoration or ability cost can resemble a level digit.
        # When the model found no unit here, require an actual health bar.
        if i in used or (require_health and badge.hp is None):
            continue
        x, y = badge.x, badge.y + 35
        if any(abs(a["x"] - x) < 18 and abs(a["y"] - y) < 26 for a in kept):
            continue
        if not _can_stand("unknown", 9 + (x - _NX) / _SX, 16 + (y - _NY) / _SY, destroyed):
            continue
        score = min(0.60, 0.34 + (badge.strength - 0.9) * 0.95)
        kept.append(_unit_result("unknown", badge.team, x, y, score, badge.hp))
        if len(kept) >= 45:
            break


class BoardDetector:
    """Run on a normalized 540×960 view or a 368×652 board warp.

    Coordinates in each result are pixels of the given input view. The optional
    destroyed argument is a collection of indices into geometry.TOWERS.
    """

    classes = UNITS

    def __init__(self, model_path=None, *, threads=3):
        self.net = None
        self.error = ""
        self.backend = "markers"
        path = _DATA / "board.onnx" if model_path is None else Path(model_path)
        try:
            from .vision_runtime import VisionSession

            binary = path.read_bytes()
            if hashlib.sha256(binary).hexdigest() != _HASH:
                raise ValueError("Повреждён файл нейросети арены")
            quick=None
            if model_path is None and os.getenv('ARENA_FULL_BOARD')!='1' and os.getenv('ARENA_CPU')!='1':
                try:
                    variant=(_DATA/'board19.onnx').read_bytes()
                    if hashlib.sha256(variant).hexdigest()=="3dc9f24283cf693e5866531d4b4481dd2a466971cb8a9decc5c58224119b956d":
                        quick=variant
                except OSError:
                    pass
            self.net = VisionSession(binary, threads, gpu_source=quick)
            self.backend = "onnx"
        except Exception as exc:
            self.error = str(exc)

    def detect_native(self, frame: np.ndarray, *, destroyed=(), pool=None) -> list[dict]:
        if frame.shape != (652, 368, 3) or frame.dtype != np.uint8:
            raise ValueError("BoardDetector.detect_native expects a 368x652 uint8 BGR frame")
        if np.ptp(frame[60:500:6, 40:328:6]) < 22:
            return []
        pending = pool.submit(_badges, frame) if pool else None
        badges = None if pending else _badges(frame)
        kept, used = [], set()
        if self.net is not None:
            batch = cv2.cvtColor(frame[33:513, 8:360], cv2.COLOR_BGR2RGB)[None]
            try:
                probs, offsets = self.net.run(["tile_probs", "foot_offsets"], {"images": batch})
            except Exception as exc:
                self.error, self.net, self.backend = str(exc), None, "markers"
            else:
                if pending:
                    badges = pending.result()
                kept, used = _decode(probs[0], offsets[0], badges, destroyed)
        if badges is None:
            badges = pending.result()
        _add_unknowns(kept, badges, used, destroyed, require_health=self.net is not None)
        return kept

    def detect(self, frame: np.ndarray, *, destroyed=()) -> list[dict]:
        if frame.shape != (960, 540, 3) or frame.dtype != np.uint8:
            raise ValueError("BoardDetector.detect expects a 540x960 uint8 BGR frame")
        network = cv2.warpAffine(frame, _MATRIX, (368, 652), borderMode=cv2.BORDER_REPLICATE)
        detections = self.detect_native(network, destroyed=destroyed)
        for unit in detections:
            unit["x"] = CX + (unit["x"] - _NX) * DX / _SX
            unit["y"] = CY + (unit["y"] - _NY) * DY / _SY
            x0, y0, x1, y1 = unit["box"]
            unit["box"] = [
                max(0.0, CX + (x0 - _NX) * DX / _SX),
                max(0.0, CY + (y0 - _NY) * DY / _SY),
                min(540.0, CX + (x1 - _NX) * DX / _SX),
                min(960.0, CY + (y1 - _NY) * DY / _SY),
            ]
        return detections
