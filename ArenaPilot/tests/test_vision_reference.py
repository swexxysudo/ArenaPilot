"""Opt-in integration test on the supplied 464 x 848 recording, v12044...u370."""

import os

import cv2
import pytest

from royalbot.board import BoardDetector
from royalbot.geometry import Layout
from royalbot.hand import HandDetector
from royalbot.hud import HudReader

# Expected classes by visual inspection, hand left -> right + preview.
NAMES = {
    "G": "graveyard",
    "F": "furnace",
    "B": "barbarian-barrel",
    "P": "poison",
    "H": "goblin-hut",
    "I": "ice-wizard",
    "S": "skeletons",
    "K": "knight",
}
TRUTH = [
    "GFBPI",
    "GIBP?",
    "GIBPH",
    "GIB_H",
    "GIBHS",
    "GIBHS",
    "GIBHS",
    "GSBH?",
    "GSBHK",
    "gF_H?",
    "GFPHI",
    "GFPHI",
    "GFPHI",
    "GIPH?",
    "GIPHS",
    "GIPHS",
    "GSPH?",
    "GSPHK",
    "G_PHK",
    "GBPH?",
    "GBPHF",
    "GBFHI",
    "gB_hI",
    "g_ihK",
    "g_ih?",
    "gpihF",
    "gpIhF",
    "gPIHF",
    "GPIHF",
    "GP_HF",
    "GPFHB",
    "GPBHS",
    "GSBH?",
    "GSBHK",
    "GSBKI",
    "G_IKF",
    "GPI_H",
    "GPI_H",
    "GPI_B",
    "g_IBS",
    "GSIBF",
    "GSI_F",
    "GSIKH",
    "GSIKH",
    "?SIH?",
    "_SihB",
    "BSIHF",
    "BSIHF",
    "BSIFK",
    "BS_FK",
    "BSKFG",
    "BSGFP",
    "BSPF?",
]
assert len(TRUTH) == 53 and all(len(r) == 5 for r in TRUTH)


# Values independently transcribed from the portrait crop. A missing label
# indicates that the number is obscured at this sample. Times are in 1/2 s.
def tower_labels(i):
    changes = [
        {0: 3052, 64: None, 65: 3052},
        {
            0: 3052,
            8: 3012,
            9: 2972,
            10: 2932,
            11: 2892,
            13: 2498,
            14: 2319,
            43: 2279,
            44: 2239,
            45: 2199,
            46: 2159,
            54: None,
            55: 1583,
            65: 1543,
            66: None,
            67: 1463,
            68: 1423,
            79: 1403,
            80: 1363,
            81: 1323,
            82: 1283,
            83: 1263,
            90: 1182,
            91: None,
            93: 272,
            94: 53,
            95: 33,
        },
        {0: 3052, 74: 2848, 87: 2708, 88: 2568},
        {0: 3052, 39: 2901, 48: 2848, 65: None, 66: 2848, 73: None, 74: 2848},
    ]
    return [v[max(k for k in v if k <= i)] for v in changes]


ELIXIR = (
    "896678856778"
    + "997788?45667"
    + "895677897789"
    + "8?788?663422"
    + "0112344567?7"
    + "867867967?75"
    + "6867?6457879"
    + "679745245786"
    + "7868978A56??"
)


def test_supplied_replay():
    path = os.getenv("ARENA_VIDEO")
    if not path:
        pytest.skip("Set ARENA_VIDEO to the path of the original 58.2 s MP4")
    cap = cv2.VideoCapture(path)
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 0.01
    hand, hud, board = HandDetector(), HudReader(), BoardDetector()
    assert board.backend == "onnx"
    layout = None
    clock = energy = hits = gaps = hp_count = 0
    known = miss = wrong = blank = preview = 0
    deck = set()
    n = 0
    try:
        while cap.grab():
            n += 1
            if (n - 1) % 15:
                continue
            index = (n - 1) // 15
            ok, raw = cap.retrieve()
            assert ok
            if layout is None:
                layout = Layout.detect(raw)
                assert layout.is_reference
            crop = layout.cut(raw)
            frame = layout.view(crop)
            info = hud.read(frame)
            cards = hand.detect(frame)
            if index >= 106:
                if index >= 108:
                    assert info["confidence"] <= 0.48
                    assert all(c["name"] == "unknown" for c in cards)
                continue
            assert info["confidence"] > 0.74
            assert info["overtime"] == (index >= 87)
            expected = (173 if index < 87 else 293) - 2 * index
            assert info["clock"] == expected
            clock += 1
            if ELIXIR[index] != "?":
                energy += 1
                assert info["elixir_digit"] == int(ELIXIR[index], 16)
                assert info["elixir_source"] == "digit"
            for t, val in zip(tower_labels(index), info["hp"]):
                if t is None:
                    continue
                hp_count += 1
                if val is None:
                    gaps += 1
                else:
                    assert val == t, (index / 2, val, t)
                    hits += 1
            if index % 2:
                continue
            found = board.detect_native(layout.board_image(crop))
            for u in found:
                assert 0.0 <= u["confidence"] <= 1.0
                assert u["team"] in ("ally", "enemy")
                x, y = layout.board_coords(u["x"], u["y"])
                assert 0 <= x < 18 and 0 <= y < 32
            for slot, (label, card) in enumerate(zip(TRUTH[index // 2], cards)):
                if label == "?":
                    continue
                if label == "_":
                    assert card["name"] == "unknown"
                    blank += 1
                    continue
                if slot == 4:
                    assert card["name"] == NAMES[label.upper()] and card["playable"] is None
                    preview += 1
                elif card["name"] == "unknown":
                    miss += 1
                elif card["name"] == NAMES[label.upper()]:
                    assert card["playable"] == label.isupper()
                    known += 1
                    deck.add(card["name"])
                else:
                    wrong += 1
    finally:
        cap.release()
    print(
        f"frames={n}, clock={clock}, elixir={energy}, hp={hits}/{hp_count}, unread={gaps}, "
        f"hand={known}, unread={miss}, wrong={wrong}, next={preview}, blank={blank}"
    )
    assert clock == 106 and energy == 100 and n >= 1740
    assert hp_count == 417 and hits >= 380 and hits + gaps == hp_count
    assert known >= 195 and miss <= 1 and not wrong and preview == 43 and blank == 15
    assert deck == set(NAMES.values())
