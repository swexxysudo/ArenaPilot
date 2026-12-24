"""Identify the four hand cards and the smaller preview from a 540 x 960 BGR frame.

The ONNX network returns a numerical descriptor. Recognition is open-set:
a low score, a near tie and a slot in transit all mean "unknown". In particular,
a preview is never a playable fifth slot. All inference is local to this process.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from .vision_runtime import VisionSession

from .hand_profile import _read

_DATA = Path(__file__).with_name("data")

# Mirror's 1 is its surcharge, never its stand-alone price. Spirit Empress is
# budgeted at the more expensive of its two forms. See data/hand_LICENSE.txt.
_BY_COST = {
    1: "electro-spirit fire-spirit heal-spirit ice-spirit mirror skeletons",
    2: (
        "barbarian-barrel bats berserker bomber giant-snowball goblin-curse goblins "
        "ice-golem rage spear-goblins suspicious-bush the-log wall-breakers zap"
    ),
    3: (
        "archers arrows bandit cannon clone dart-goblin earthquake elixir-golem "
        "firecracker fisherman goblin-barrel goblin-gang guards ice-wizard knight "
        "little-prince mega-minion miner minions princess royal-delivery royal-ghost "
        "skeleton-army skeleton-barrel tombstone tornado vines"
    ),
    4: (
        "baby-dragon battle-healer battle-ram bomb-tower dark-prince electro-wizard "
        "fireball flying-machine freeze furnace goblin-cage goblin-demolisher "
        "goblin-drill goblin-hut golden-knight hog-rider hunter inferno-dragon "
        "lumberjack magic-archer mighty-miner mini-pekka minion-giant mortar "
        "mother-witch musketeer night-witch phoenix poison rune-giant skeleton-dragons "
        "skeleton-king tesla valkyrie zappies"
    ),
    5: (
        "archer-queen balloon barbarians bowler cannon-cart electro-dragon executioner "
        "giant goblin-machine goblinstein graveyard inferno-tower minion-horde monk "
        "prince ram-rider rascals ronin royal-hogs void witch wizard"
    ),
    6: (
        "barbarian-hut boss-bandit elite-barbarians elixir-collector giant-skeleton "
        "goblin-giant lightning rocket royal-giant sparky spirit-empress x-bow"
    ),
    7: "barbarian-king electro-giant lava-hound mega-knight pekka royal-recruits",
    8: "golem",
    9: "three-musketeers",
}
COSTS: dict[str, int] = {n: c for c, group in _BY_COST.items() for n in group.split()}

Box = tuple[int, int, int, int]


def _check_frame(frame: np.ndarray) -> None:
    if frame.shape != (960, 540, 3) or frame.dtype != np.uint8:
        raise ValueError("HandDetector expects a 540x960 uint8 BGR frame")


def _hud_top(frame: np.ndarray) -> int | None:
    """Find the bright blue horizontal strip above the cards, even in tall views."""
    b, g, r = cv2.split(frame[740:843, ::3].astype(np.int16))
    blue = (b > 110) & (b - r > 65) & (g - r > 27) & (b - g > 10)
    fraction = blue.mean(axis=1)
    runs = np.flatnonzero(np.convolve(fraction > 0.57, np.ones(4), mode="valid") == 4)
    if not len(runs):
        return None
    # Prefer the actual upper edge to a blue stretch of the arena.
    firsts = runs[np.diff(runs, prepend=-2) > 1]
    y = max(
        firsts,
        key=lambda a: (
            float(fraction[a : a + 8].mean()) - 0.4 * float(fraction[max(0, a - 4) : a].mean() if a else 1)
        ),
    )
    return int(740 + y)


def _inset(frame: np.ndarray, top: int) -> int:
    """Some wider emulators centre a narrower card panel inside the arena."""
    b, g, r = cv2.reduce(frame[top : top + 8], 0, cv2.REDUCE_AVG, dtype=cv2.CV_32F)[0].T
    blue = (b > 132) & (b - g > 15) & (b - r > 72) & (g - r > 33)
    ends = np.flatnonzero(np.convolve(blue, np.ones(6), mode="valid") == 6)
    if not len(ends):
        return 0
    # The right corner is clean. The left one often adjoins blue scenery.
    padding = int(540 - 6 - ends[-1])
    return padding if 8 <= padding <= 75 else 0


def _boxes(top: int, inset: int = 0) -> list[Box]:
    h = 960 - top
    # Card artwork occupies a constant fraction of the panel, not of the screen.
    # Wider displays inset the panel more than the compressed video HUD.
    narrow = float(np.clip((180 - h) / 28, 0, 1))
    left = round(124 - 3 * narrow)
    step = 100 + 1.3 * narrow
    main = [
        (round(left + i * step), top + round(h * 0.12), round(left + i * step) + 91, 960 - round(h * 0.25))
        for i in range(4)
    ]
    x = round(33 - 9 * narrow)
    boxes = main + [(x, 960 - round(h * 0.36), x + round(41 + 6 * narrow), 960 - round(h * 0.055))]
    if not inset:
        return boxes
    scale = 1 - inset / 270
    return [(inset + round(x0 * scale), y0, inset + round(x1 * scale), y1) for x0, y0, x1, y1 in boxes]


def _crop(frame: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    algo = cv2.INTER_AREA if x1 - x0 >= 56 else cv2.INTER_LINEAR
    tile = cv2.resize(frame[y0:y1, x0:x1], (56, 72), interpolation=algo)
    return cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)


def _color(tile: np.ndarray) -> bool | None:
    """Use the magenta cost badge plus central colour. Ignore lit borders."""
    core = tile[13:49, 10:46]
    rgb = tile[54:68, 19:37].astype(np.int16)
    r, g, b = cv2.split(rgb)
    magenta = ((r > 85) & (b > 95) & (r - g > 35) & (b - g > 28)).mean()
    cr,cg,cb=cv2.split(core)
    chroma = cv2.max(cv2.max(cr,cg),cb)-cv2.min(cv2.min(cr,cg),cb)
    if magenta > 0.15 and chroma.mean() > 11:
        return True
    if magenta < 0.08 and (chroma > 34).mean() < 0.12:
        return False
    return None


def _reference(name: str) -> tuple[str, str]:
    variant = "evolution" if name.endswith("_ev1") else "base"
    name = name.removesuffix("_ev1").replace("_", "-")
    if name == "minipekka":
        name = "mini-pekka"
    return name, variant


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vec = vectors.astype(np.float32, copy=False)
    if vec.ndim != 2 or vec.shape[1] != 128 or not np.isfinite(vec).all():
        raise ValueError("Invalid hand embedding matrix")
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)


def _unknown(box: Box) -> dict:
    return {
        "name": "unknown",
        "variant": "unknown",
        "cost": None,
        "confidence": 0.0,
        "playable": None,
        "box": list(box),
    }


class HandDetector:
    """CPU reader. An optional local .npz profile adds labelled examples.

    A profile contains only vectors, canonical names and variants. No Python
    objects are unpickled. If supplied, deck is a set of allowed card names.
    The allow-list rejects unlikely predictions and never forces a match.
    """

    def __init__(
        self,
        profile: str | Path | None = None,
        *,
        deck: Iterable[str] | None = None,
        threads: int = 2,
    ) -> None:
        self._session = VisionSession(str(_DATA / "hand_embedder.onnx"), threads, batch=5)
        self.deck = frozenset(deck) if deck is not None else None
        with np.load(_DATA / "hand_embeddings.npz", allow_pickle=False) as base:
            self._labels = [_reference(str(n)) for n in base["names"]]
            self._vectors = _normalize(base["vectors"])
        extra = _DATA / "hand_extra.npz"
        if extra.is_file():
            self._load(extra)
        self.profile_error: str | None = None
        if profile is not None:
            try:
                self._load(Path(profile))
            except ValueError as exc:
                self.profile_error = str(exc)
        self.known_cards = frozenset(n for n, _ in self._labels if n in COSTS)
        self._previous: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._matches = [None] * 5

    def _load(self, path: Path) -> None:
        rows = _read(path)
        if rows:
            vectors = _normalize(np.stack([v for _, _, v in rows]))
            self._labels.extend((n, variant) for n, variant, _ in rows)
            self._vectors = np.vstack([self._vectors, vectors])

    def _encode(self, tiles: list[np.ndarray]) -> np.ndarray:
        batch = np.stack(tiles, axis=0)
        if self._session.gpu and len(tiles) < 5:
            batch = np.pad(batch, ((0, 5-len(tiles)), (0, 0), (0, 0), (0, 0)))
        return _normalize(self._session.run(["embeddings"], {"images": batch})[0][:len(tiles)])

    def describe(self, frame: np.ndarray, slot: int) -> np.ndarray:
        """Get one 128-D descriptor for local enrollment. The preview has index 4."""
        _check_frame(frame)
        if slot not in range(5):
            raise ValueError("Expected slot 0 to 4")
        top = _hud_top(frame)
        if top is None:
            raise ValueError("Не вижу панель карт. Выберите кадр боя.")
        tile = _crop(frame, _boxes(top, _inset(frame, top))[slot])
        gray = cv2.cvtColor(tile[8:-8, 8:-8], cv2.COLOR_RGB2GRAY)
        contrast = np.percentile(gray, 95) - np.percentile(gray, 5)
        detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean()
        if float(gray.std()) < 16 or contrast < 40 or detail < 2.5:
            raise ValueError("Слот пустой или изображение слишком размыто. Выберите другой кадр.")
        if slot == 4 and _color(tile) is False:
            raise ValueError("Дождитесь окончания отсчёта у следующей карты.")
        vector = self._encode([tile])[0]
        if float(vector @ self._vectors[self._labels.index(("blank", "base"))]) > 0.80:
            raise ValueError("Слот пустой. Дождитесь появления карты.")
        return vector

    def _match(self, scores: np.ndarray, preview: bool) -> tuple[str, str, float] | None:
        order = np.argsort(-scores)
        i = order[0]
        name, variant = self._labels[i]
        if name not in COSTS or (self.deck is not None and name not in self.deck):
            return None
        # Compare different *cards*. A second matching variant of the same
        # card is supporting evidence, not a rival class.
        second = next(float(scores[k]) for k in order[1:] if self._labels[k][0] != name)
        first = float(scores[i])
        if first < (0.62 if preview else 0.66) or first - second < 0.085:
            return None
        return name, variant, min(first, 1.0)

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Return four slots, then the preview. Boxes are xyxy with exclusive ends."""
        _check_frame(frame)
        top = _hud_top(frame)
        if top is None:
            self._previous.clear()
            return [_unknown(b) for b in _boxes(774)]

        boxes = _boxes(top, _inset(frame, top))
        tiles = [_crop(frame, b) for b in boxes]
        # Cache descriptors of visually unchanged slots. Compare against the
        # last *encoded* tile so a gradual fade cannot accumulate unnoticed.
        changed = [
            i
            for i, t in enumerate(tiles)
            if i not in self._previous or cv2.norm(t, self._previous[i][0], cv2.NORM_L1) > 1.5 * t.size
        ]
        if changed:
            encoded = self._encode([tiles[i] for i in changed])
            for i, descriptor in zip(changed, encoded):
                self._previous[i] = (tiles[i], descriptor)
            scores = np.stack([self._previous[i][1] for i in range(5)]) @ self._vectors.T
            for i in changed:
                self._matches[i] = self._match(scores[i], i == 4)
        out = [_unknown(b) for b in boxes]
        for i, tile in enumerate(tiles):
            match = self._matches[i]
            if match is None:
                continue
            name, variant, similarity = match
            color = _color(tile)
            # A grey preview with a countdown over it belongs to a transition.
            if i == 4 and color is False:
                continue
            # A card passing across its neighbour can look like a third card.
            if color is None and similarity < 0.80:
                continue
            out[i].update(
                name=name,
                variant=variant,
                confidence=round(similarity, 4),
                cost=None if name == "mirror" else COSTS[name],
                playable=color if i < 4 else None,
            )

        # The preview can move across other slots during a draw animation.
        # Keep one unambiguous reading, never substitute a second-best card.
        seen = set()
        for i in sorted(range(5), key=lambda k: (k == 4, -out[k]["confidence"])):
            name = out[i]["name"]
            if name in seen:
                out[i] = _unknown(boxes[i])
            seen.add(name)
        return out
