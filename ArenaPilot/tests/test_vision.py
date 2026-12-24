"""Local and opt-in real-data checks for the screen-only detector stack."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from royalbot.board import BoardDetector
from royalbot.geometry import Layout, _timer_view, analysis_point, point_from_analysis
from royalbot.hand import COSTS, HandDetector
from royalbot.hand_profile import add_sample, list_samples, remove_sample
from royalbot.hud import HudReader, _bar, _decode, _span


def test_unmatched_badge_needs_health():
    from royalbot.board import _Badge, _add_unknowns
    kept = []
    _add_unknowns(kept, [_Badge(290, 445, "enemy", .99, None),
                         _Badge(235, 320, "enemy", .99, .61)], set(), (), require_health=True)
    assert len(kept) == 1
    assert kept[0]["hp"] == .61 and kept[0]["name"] == "unknown"


@pytest.fixture(scope="module")
def readers():
    board = BoardDetector()
    assert board.backend == "onnx", board.error
    return HandDetector(), HudReader(), board


@pytest.mark.parametrize("fill", [(0, 0, 0), (255, 255, 255), (196, 128, 0), (190, 32, 200)])
def test_flat_nonbattle_has_no_hand_or_timer(readers, fill):
    hand, hud, board = readers
    frame = np.full((960, 540, 3), fill, np.uint8)
    layout = Layout.detect(frame, video=False)
    assert not layout.aligned
    view = layout.view(layout.cut(frame))
    info = hud.read(view)
    assert info["confidence"] <= 0.48
    assert info["clock"] is None
    assert not info["ability"]["ready"]
    assert all(c["name"] == "unknown" for c in hand.detect(view))
    assert not board.detect_native(layout.board_image(frame))


def test_grid_and_crop_roundtrip():
    raw = np.zeros((1340, 800, 3), np.uint8)
    layout = Layout.detect(raw, crop=(40, 30, 760, 1310))
    assert layout.cut(raw).shape == (1280, 720, 3)
    for col in range(18):
        for row in range(32):
            x, y = col + 0.5, row + 0.5
            px, py = layout.target(col, row)
            assert layout.unproject(px - 40, py - 30) == pytest.approx((x, y), abs=0.06)
            assert point_from_analysis(*analysis_point(x, y)) == pytest.approx((x, y))
    for illegal in [(18, 3), (-1, 0), (1, -2), (0, 32)]:
        with pytest.raises(ValueError):
            layout.target(*illegal)
    with pytest.raises(ValueError):
        layout.cut(raw[5:])
    with pytest.raises(ValueError):
        Layout.detect(raw, crop=(-1, 0, 720, 1280))
    with pytest.raises(ValueError):
        Layout.detect(raw.transpose(1, 0, 2), video=False)


def test_crop_excludes_commentary_and_video_only():
    frame = np.zeros((848, 464, 3), np.uint8)
    frame[171:716, :244] = [130, 170, 125]
    frame[171:716, 244:] = [23, 12, 4]
    lay = Layout.detect(frame)
    assert lay.is_reference and lay.crop == (0, 171, 244, 716)
    assert not Layout.detect(frame, video=False).is_reference
    view = lay.view(lay.cut(frame))
    frame[:, 244:] = 255
    assert np.array_equal(view, lay.view(lay.cut(frame)))


def test_responsive_clock_anchor():
    sample = np.zeros((930, 492, 3), np.uint8)
    sample[23:41, -80:-55] = 245
    sample[23:41, -50:-29] = 245
    shifted = np.roll(sample, 44, axis=0)
    ref = _timer_view(sample, 492)
    view = _timer_view(shifted, 492)
    assert ref.shape == (75, 136, 3)
    assert np.abs(np.nonzero(ref)[0].mean() - np.nonzero(view)[0].mean()) < 2.0


@pytest.mark.parametrize("second,score,expected", [
    ("1:16", .99, 76), ("1:18", .99, None), ("1:16", .85, None), ("3:16", .99, None)
])
def test_timer_second_pass_needs_two_strong_matching_views(second, score, expected):
    from royalbot.hud import _timer
    frame = np.zeros((960, 540, 3), np.uint8)
    frame[24:43, -80:-53] = 255
    def model(batch):
        if len(batch) == 3:
            return [("1:16", .72)] * 3
        assert len(batch) == 2
        return [("1:16", .99), (second, score)]
    assert _timer(frame, model)[0] == expected


def test_numeric_ctc_handles_doubled_digits():
    path = np.array([3, 3, 11, 11, 4, 0, 4, 0, 0], np.int64)
    assert _decode(np.eye(13)[path]) == ("2:33", 1.0)
    assert _decode(np.eye(11)[[0, 0]]) == ("", 0.0)
    assert _span([True, True, False, True]) == [(0, 2), (3, 4)]


def test_bar_shape_and_caption():
    frame = np.zeros((960, 540, 3), np.uint8)
    frame[920:950, 147:517] = (120, 55, 22)
    for units in (1, 2, 6, 9, 10):
        frame[920:950, 147 : 147 + 37 * units] = (230, 90, 215)
        value, confidence, caption = _bar(frame, 936)
        assert not caption and value == units and confidence > 0.9
    frame[920:950, 178:] = 255
    assert _bar(frame, 936) == (None, 0.0, True)


def test_fallback_model_and_invalid_inputs(tmp_path, readers):
    hand, hud, _ = readers
    reader = BoardDetector(tmp_path / "missing.onnx")
    assert reader.backend == "markers" and reader.error
    bad = np.zeros((540, 960, 3), np.uint8)
    for fn in (reader.detect, reader.detect_native, hand.detect, hud.read):
        with pytest.raises(ValueError):
            fn(bad)


def test_local_card_profile(readers, tmp_path):
    hand, _, _ = readers
    assert len(hand.known_cards) >= 121 and len(COSTS) >= 124
    p = tmp_path / "карты.npz"
    assert not list_samples(p)
    blank = np.zeros((960, 540, 3), np.uint8)
    for slot, name in [(0, "knight"), (4, "name-not-in-vocabulary"), (5, "archers")]:
        with pytest.raises(ValueError):
            add_sample(hand, blank, slot, name, path=p)
    assert not p.exists()

    class TestReader:
        def describe(self, frame, slot):
            return np.eye(128, dtype=np.float32)[slot]

    mock = TestReader()
    assert add_sample(mock, blank, 0, "knight", "hero", p) == 0
    assert list_samples(p) == [{"index": 0, "name": "knight", "variant": "hero"}]
    with pytest.raises(ValueError):
        add_sample(mock, blank, 0, "archers", path=p)
    detected = HandDetector(profile=p)
    assert not detected.profile_error
    remove_sample(0, p)
    assert not list_samples(p)
    p.write_bytes(b"bad")
    assert HandDetector(profile=p).profile_error


def test_pycb_fixtures(readers):
    if not os.getenv("ARENA_FIXTURES"):
        pytest.skip("Set ARENA_FIXTURES to the py-clash-bot tests/fixtures directory")
    folder = Path(os.environ["ARENA_FIXTURES"])
    hand, hud, board = readers
    positive = {
        "real_battle": (
            88,
            [2893, 3052, 1230, 3052],
            1,
            ["giant", "mini-pekka", "fireball", "knight", "musketeer"],
        ),
        "card_hand_bgr_regression": (
            163,
            [4858] * 4,
            5,
            ["lumberjack", "ram-rider", "ice-wizard", "unknown", "musketeer"],
        ),
    }
    negative = 0
    seen = set()
    for path in sorted(folder.glob("*.png")):
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        layout = Layout.detect(img, video=False)
        crop = layout.cut(img)
        frame = layout.view(crop)
        info = hud.read(frame)
        names = [c["name"] for c in hand.detect(frame)]
        if path.stem not in positive:
            negative += 1
            assert info["confidence"] <= 0.48 and info["clock"] is None
            assert names == ["unknown"] * 5
            continue
        seen.add(path.stem)
        timer, hp, digit, expected = positive[path.stem]
        assert layout.aligned and layout.panel and info["confidence"] > 0.90
        assert info["clock"] == timer and info["hp"] == hp
        assert info["elixir_digit"] == digit and abs(info["elixir"] - digit) < 0.20
        assert names == expected
        units = board.detect_native(layout.board_image(crop))
        for unit in units:
            x, y = layout.board_coords(unit["x"], unit["y"])
            assert 0 <= x < 18 and 0 <= y < 32
        if path.stem == "real_battle":
            assert sum(u["name"] == "archers" and u["team"] == "ally" for u in units) >= 2
        else:
            assert any(u["name"] == "balloon" and u["team"] == "enemy" for u in units)
            assert any(u["name"] == "royal-giant" and u["team"] == "ally" for u in units)
    assert negative >= 14 and seen == set(positive)
