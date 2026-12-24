import json
import pytest
import numpy as np
from royalbot.engine import Analyzer, Movie, DEMO, report
from royalbot.geometry import Layout
from royalbot.labels import LabelReader
from royalbot.effects import rage_circle
from royalbot.hand import HandDetector
from royalbot.hand_profile import add_sample, remove_sample, list_samples


pytestmark = pytest.mark.skipif(not DEMO.is_file(), reason="Optional local replay")


def test_caption_and_spell_cues():
    movie = Movie(DEMO)
    try:
        labels = LabelReader()
        _, f = movie.read()
        l = Layout.detect(f)
        assert not labels.detect(np.zeros((960, 540, 3), np.uint8))
        assert not rage_circle(l.view(l.cut(f)))
        movie.seek(10.0)
        _, f = movie.read()
        v = l.view(l.cut(f))
        enemies = [d["name"] for d in labels.detect(v) if d["team"] == "enemy"]
        assert "three-musketeers" in enemies
        x, y, c = rage_circle(v)
        assert 12.5 < x < 14.5 and 18.5 < y < 20.5 and c > 0.65
        crop = f.copy()
        crop[:, 244:] = 255
        assert np.array_equal(v, l.view(l.cut(crop)))
    finally:
        movie.close()


def test_numeric_profile(tmp_path):
    movie = Movie(DEMO)
    try:
        _, frame = movie.read()
        l = Layout.detect(frame)
        view = l.view(l.cut(frame))
        p = tmp_path / "cards.npz"
        assert add_sample(HandDetector(), view, 0, "graveyard", "base", p) == 0
        assert list_samples(p)[0]["name"] == "graveyard"
        assert HandDetector(profile=p).detect(view)[0]["name"] == "graveyard"
        remove_sample(0, p)
        assert list_samples(p) == []
        p.write_bytes(b"bad file")
        h = HandDetector(profile=p)
        assert h.profile_error and h.detect(view)[0]["name"] == "graveyard"
    finally:
        movie.close()


def test_red_timer_is_never_an_input_authorization(tmp_path):
    movie = Movie(DEMO)
    bot = Analyzer(profile=None)
    movie.seek(35)
    r = []
    try:
        while pair := movie.read(10):
            t, fr = pair
            if t > 37.5:
                break
            record = bot.process(fr, t).record
            r.append(record)
            assert not record["sent"]
            if record["hud"].get("clock_estimated"):
                assert not record["ready"]
                assert abs(173 - 4 * t - record["hud"]["clock"]) < 1.6
    finally:
        movie.close()
    assert sum(i["valid"] for i in r) > 22
    assert any(i["hud"].get("clock_estimated") for i in r)
    f = tmp_path / "report.json"
    report(f, r)
    assert len(json.loads(f.read_bytes())["frames"]) == len(r)
