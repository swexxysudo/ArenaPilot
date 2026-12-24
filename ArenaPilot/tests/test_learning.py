import os
from pathlib import Path
import cv2
import numpy as np
import pytest

from royalbot import learning
from royalbot.learning import Match, Memory, Play, score_screen
from royalbot.state import Event, Action, Battle
from royalbot.tactics import Advice, Planner


def state():
    b = Battle()
    b.valid = b.clock_ok = True
    b.good = 5
    b.elapsed = 45.
    b.hp = b.hp_prev = [3000] * 6
    b.hp_last_seen = [45.] * 6
    b.elixir = 6.
    return b


def dispatch(m, b):
    a = Action(0, "hog-rider", 14, 17, "test")
    m.sent(b, Advice("test", a, context="cycle"))
    return Event(b.elapsed, "ally", a.name, 14.5, 17.5)


@pytest.mark.parametrize("outcome,score", [("loss", (0, 3)), ("win", (3, 1))])
def test_score_screen(outcome, score):
    if not os.getenv("ARENA_FIXTURES"):
        pytest.skip("External test images")
    img = cv2.imread(str(Path(os.environ["ARENA_FIXTURES"]) / f"post_battle_{outcome}.png"))
    assert img is not None
    assert score_screen(img) == score
    assert score_screen(cv2.resize(img, (900, 1600))) == score
    assert score_screen(img[::-1]) is None
    img[490:] = 0
    assert score_screen(img) is None


def test_confirmed_plays_only_once_and_persist(tmp_path, monkeypatch):
    file = tmp_path / "memory.sqlite3"
    memory = Memory(file)
    m = Match(memory)
    b = state()
    monkeypatch.setattr(learning, "score_screen", lambda im: im)
    event = dispatch(m, b)
    m.observe(b, [Event(b.elapsed, "ally", "knight", inferred=True)], None, 0)
    assert not m.plays
    m.observe(b, [event], None, .1)
    assert len(m.plays) == 1
    b.elapsed += 6
    b.hp_last_seen = [b.elapsed] * 6
    b.hp[1] -= 480
    m.observe(b, [], None, 6)
    b.valid = False
    for i, score in enumerate([None, (1, 0), (1, 0), None, (0, 1), (0, 1)]):
        m.observe(b, [], score, 7 + i * .2)
    assert not file.exists()
    assert "Поражение" in m.observe(b, [], (0, 1), 8.3)
    for i in range(10):
        m.observe(b, [], (0, 1), 9 + i * .2)
    assert memory.count == memory.plays == 1
    assert memory.wins == 0
    # Tower damage on the correct lane can earn credit in a lost game.
    assert Memory(file).bonus("cycle", "hog-rider") > 0
    assert not memory.bonus("def:balloon", "hog-rider")


def test_outcome_without_confirmation_or_after_timeout(tmp_path, monkeypatch):
    memory = Memory(tmp_path / "m.db")
    m = Match(memory)
    b = state()
    monkeypatch.setattr(learning, "score_screen", lambda _: (1, 0))
    event = dispatch(m, b)
    m.observe(b, [], None, 1)
    b.valid = False
    for t in (2, 3, 4):
        m.observe(b, [], None, t)
    assert not memory.count
    b.valid = True
    m.observe(b, [event], None, 5)
    b.valid = False
    for t in (33, 34, 35, 36):
        m.observe(b, [], None, t)
    assert not memory.count


def test_failed_hog_and_good_defence_only_when_hp_is_fresh():
    b = state()
    attack = Play("cycle", "hog-rider", 39, 0, 3000, 3000, True)
    attack.assess(b)
    assert attack.reward(1) < 0
    defence = Play("def:hog-rider", "cannon", 39, 1, 3000, 3000)
    defence.assess(b)
    assert defence.reward(-1) > 0
    lost = Play("def:hog-rider", "cannon", 39, 1, 3000, 3000)
    b.hp[3] = 2200
    b.hp_last_seen[3] = 38
    lost.assess(b)
    assert lost.effect is None
    b.hp_last_seen[3] = b.elapsed
    lost.assess(b)
    assert lost.reward(1) < 0


def test_one_tower_signal_is_limited_and_replaced_when_both_visible():
    b = state()
    b.hp_prev = b.hp.copy()
    b.hp_prev[0] = None
    b.hp_last_seen[0] -= 1
    defence = Play("def:hog-rider", "cannon", 39, 0, 3000, 3000)
    attack = Play("cycle", "hog-rider", 39, 0, 3000, 3000, True)
    defence.assess(b)
    attack.assess(b)
    assert attack.reward(-1) == -.18
    assert defence.effect is None and defence.partial_effect == .175
    b.hp_last_seen[0] = b.elapsed - .2
    defence.assess(b)
    assert defence.effect == .35 and defence.reward(-1) > 0
    b.hp_prev[0] = 2900
    assert learning.tower(b, 0) is None


def test_partial_attack_only_for_fast_push_with_enemy_hp():
    b = state()
    b.hp[1] = 2450
    fast = Play("push", "goblin-barrel", 39, 1, 3000, None, True)
    slow = Play("push", "giant", 39, 1, 3000, None)
    fast.assess(b)
    slow.assess(b)
    assert fast.reward(-1) == .23 and slow.reward(-1) == -.18
    b.hp[1] = 500
    fast.assess(b)
    assert fast.reward(-1) == -.18


def test_undo_disable_reset_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "HISTORY", 2)
    path = tmp_path / "m.db"
    mem = Memory(path)
    for i in range(3):
        assert mem.save(0, (1, 0), [("full", "knight", 1. if i else -1.)] * 10)
    assert mem.count == 2 and mem.plays == 20
    assert mem.bonus("full", "knight") == pytest.approx(.2833)
    assert mem.change("off")
    assert not Memory(path).enabled
    assert not mem.bonus("full", "knight")
    assert not mem.save(1, (0, 1), [("full", "knight", -1.)])
    assert mem.change("on") and mem.change("undo")
    assert mem.count == 1 and mem.plays == 10
    assert mem.bonus("full", "knight") == .17
    assert mem.change("reset")
    assert not mem.save(0, (0, 1), [("full", "knight", -1.)])
    assert not Memory(path).weights


def test_experience_changes_next_decision_but_respects_legal_cards(tmp_path):
    class Equal:
        def infer(self, b):
            return 1., np.zeros(4), np.zeros((4, 32, 18))
    b = state()
    b.deck = ["knight", "archers", "skeletons", "ice-spirit", "giant"]
    b.repeats = [3] * 5
    b.hand = [dict(name=n, playable=True, cost=3, confidence=.95) for n in b.deck]
    memory = Memory(tmp_path / "s.db")
    p = Planner(Equal(), memory=memory)
    assert p.decide(b).action.name == "knight"
    assert memory.save(0, (1, 0), [("cycle", "archers", .8)])
    advice = p.decide(b)
    assert advice.action.name == "archers" and 0 < advice.learned <= .65
    b.hand[1]["playable"] = False
    assert p.decide(b).action.name == "knight"
    b.pending = (advice.action, b.elapsed)
    assert not p.decide(b).action


def test_bad_storage_does_not_break_play(tmp_path):
    path = tmp_path / "db"
    path.write_bytes(b"bad database")
    m = Memory(path)
    assert m.error and m.bonus("full", "knight") == 0
    assert not m.save(0, (1, 0), [("full", "knight", .3)])
    assert path.read_bytes() == b"bad database"
