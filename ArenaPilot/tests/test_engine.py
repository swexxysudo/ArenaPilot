from dataclasses import replace
import threading
import numpy as np
import pytest

from royalbot.hand import COSTS
from royalbot.state import Battle, Unit, Action, Event, generated
from royalbot.engine import Analyzer, Movie, DEMO, authorized_action
from royalbot.geometry import Layout
from royalbot.tactics import Planner, legal_tiles, ANYWHERE
from royalbot.policy import Policy


def readings(names, elixir=8, clock=110):
    hand = [
        dict(
            name=n,
            variant="base",
            playable=i < 4 and COSTS[n] <= elixir,
            cost=COSTS[n],
            confidence=0.91,
            box=[0, 0, 1, 1],
        )
        for i, n in enumerate(names.split())
    ]
    hud = dict(
        clock=clock,
        elixir_digit=int(elixir),
        elixir=elixir,
        elixir_confidence=0.99,
        hp=[3052] * 4,
        overtime=False,
        confidence=0.99,
    )
    return hud, hand


def battle(names="hog-rider cannon fireball ice-spirit the-log", elixir=8):
    b = Battle()
    for i in range(3):
        b.update(*readings(names, elixir), [], i * 0.25)
    return b


class Stub:
    def __init__(self, probability=0.9):
        self.gate = probability

    def infer(self, b):
        logits = np.zeros((4, 32, 18))
        logits[:, 2, 9] = 15
        return self.gate, np.zeros(4), logits


def test_full_grid_and_tower_placement():
    b = battle()
    for name in COSTS:
        m = legal_tiles(name, b)
        assert m.shape == (32, 18) and m.any()
        if name not in ANYWHERE:
            assert not m[:17].any() and not m[24:27, 2:5].any()
            assert not m[27:31, 7:11].any()
    assert not legal_tiles("poison", b)[3, 9]
    assert legal_tiles("poison", b)[6, 3]


@pytest.mark.parametrize("x,expected", [(3.5, 14), (14.5, 3)])
def test_hog_punishes_committed_tank_with_reserve(x, expected):
    b = battle()
    b.units = [Unit("golem", "enemy", x, 4, .94, hits=3)]
    b.history.append(Event(b.elapsed - .4, "enemy", "golem", x, 4, True))
    planner = Planner(Stub(0))
    a = planner.decide(b).action
    assert (a.name, a.col, a.row) == ("hog-rider", expected, 17)
    b.elixir = 6.9
    assert planner.decide(b).action is None
    b.elixir = 8
    b.units[0].observed = False
    assert planner.decide(b).action is None
    b.units[0].observed = True
    b.units.append(Unit("tesla", "enemy", 9, 10, .95, hits=3))
    assert planner.decide(b).action is None
    b.units.pop()
    b.history.append(Event(b.elapsed, "ally", "ice-spirit"))
    assert planner.decide(b).action is None


def test_hog_never_ignores_immediate_attack():
    b = battle()
    b.units = [Unit("golem", "enemy", 3, 5, .94, hits=4),
               Unit("hog-rider", "enemy", 14, 20, .98, hits=3)]
    b.history.append(Event(b.elapsed - .4, "enemy", "golem", 3, 5, True))
    assert Planner(Stub(0)).decide(b).action.name == "cannon"


def test_air_defence_and_confirmed_fireball_combo():
    b = battle("the-log cannon musketeer fireball skeletons")
    b.units = [Unit("balloon", "enemy", 3.5, 19.5, .9, hits=4)]
    planner = Planner(Stub())
    assert planner.decide(b).action.name == "musketeer"
    b.units = [Unit("wizard", "enemy", 13, 8, .91, hits=4)]
    a = planner.decide(b).action
    assert a.name == "fireball"
    assert np.hypot(a.col + .5 - 13, a.row + .5 - 8) <= 2.5
    assert np.hypot(a.col + .5 - 14.5, a.row + .5 - 6.5) <= 3.3
    b.units[0].observed = False
    assert planner.decide(b).action.name != "fireball"


def test_response_bonus_requires_recent_opponent_action():
    from royalbot.tactics import _reply
    b = battle()
    b.history.append(Event(b.elapsed - .5, "enemy", "hog-rider"))
    assert 0 < _reply(b)["cannon"] <= .65
    assert max(map(abs, _reply(b).values())) <= .65
    b.elapsed += 5
    assert not _reply(b)
    b.history.append(Event(b.elapsed, "ally", "cannon"))
    assert not _reply(b)


def test_shorter_wait_still_requires_confirmation():
    b = battle()
    p = Planner(Stub())
    a = p.decide(b).action
    b.sent(a)
    b.elapsed += 1
    assert p.decide(b).action is None
    b.pending = None
    b.last_play = b.elapsed
    b.elapsed += .16
    assert p.decide(b).action is None
    b.elapsed += .06
    assert p.decide(b).action


def test_short_cache_invalidates_on_board_change_and_deadline(monkeypatch):
    from unittest.mock import Mock
    b = battle()
    model = Policy()
    run = Mock(wraps=model.net.run)
    monkeypatch.setattr(model.net, "run", run)
    model.infer(b)
    b.elapsed += .02
    model.infer(b)
    assert run.call_count == 1
    b.units = [Unit("giant", "enemy", 14, 12, .91, hits=4)]
    model.infer(b)
    assert run.call_count == 2
    b.last_source += .08
    model.infer(b)
    assert run.call_count == 3
    b.hand[0]["playable"] = False
    model.infer(b)
    assert run.call_count == 4


def test_timings():
    assert generated(118, 122) == pytest.approx(6 / 2.8)
    assert generated(239, 241) == pytest.approx(5 / 2.8)
    assert generated(5, 5) == 0


def test_slot_order_is_not_strategy():
    b = battle()
    d = battle("ice-spirit fireball hog-rider cannon the-log")
    model = Policy()
    g, c, t = model.infer(b)
    gg, cc, tt = model.infer(d)
    assert g == pytest.approx(gg)
    assert np.allclose(cc, c[[3, 2, 0, 1]])
    assert np.allclose(tt, t[[3, 2, 0, 1]])
    assert np.isfinite(t).all()


def test_no_throwing_spells():
    b = battle("poison rocket arrows zap cannon")
    assert not Planner(Stub()).decide(b).action


def test_finish():
    b = battle()
    b.hp[1] = 33
    b.hp_prev[1] = 33
    b.hp_last_seen[1] = b.elapsed
    a = Planner(Stub(0)).decide(b).action
    assert a.name == "fireball" and (a.col, a.row) == (14, 6)


def test_reserve_and_defence():
    b = battle()
    p = Planner(Stub(0.01))
    assert p.decide(b).action is None
    b.units = [Unit("hog-rider", "enemy", 3.8, 19, 0.99, hits=3)]
    a = p.decide(b).action
    assert a.name == "cannon" and 7 <= a.col <= 10 and a.row <= 23
    b = battle(elixir=0)
    assert p.decide(b).action is None


def test_new_enemy_and_swarm():
    b = battle()
    for k in range(6):
        group = [Unit("minions", "enemy", 3.3 + j * 0.5, 9.0 + 0.1 * k, 0.89, "minion") for j in range(3)]
        b.update(*readings("knight archers musketeer ice-spirit witch"), group, 0.75 + 0.1 * k)
    assert b.enemy_deck == ["minions"]
    assert len([e for e in b.history if e.team == "enemy"]) == 1


def test_unstable_track_never_names_random_cards():
    b = battle()
    for i, name in enumerate(["archer-queen", "witch", "barbarians", "guards", "unknown", "phoenix"]):
        b.elapsed += .15
        b._track([Unit(name, "enemy", 4, 8 + .1*i, .83, badge=True)])
        assert b.units[0].name == "unknown"
    assert not b.enemy_deck and not b.history


def test_name_requires_evidence_and_does_not_stick():
    b = battle()
    for i in range(3):
        b.elapsed += .15
        b._track([Unit("electro-wizard", "enemy", 4, 9 + .2*i, .54, badge=True)])
        assert b.units[0].name == ("unknown" if i < 2 else "electro-wizard")
    assert b.enemy_deck == ["electro-wizard"]
    b.elapsed += .15
    b._track([Unit("guards", "enemy", 4, 9.6, .7, badge=True)])
    assert b.units[0].name == "unknown" and "guards" not in b.enemy_deck
    b.elapsed += .15
    b._track([])
    assert not b.units[0].observed


def test_unsupported_ally_and_background_do_not_get_labels():
    b = battle()
    b.deck += ["ice-golem", "musketeer", "skeletons"]
    for _ in range(10):
        b.elapsed += .15
        b._track([Unit("zappies", "ally", 14, 20, .87, badge=True),
                  Unit("lava-hound", "enemy", 2, 4, .52)])
        assert all(u.name == "unknown" for u in b.units)
        assert not b.enemy_deck


def test_confirm_real_change_only():
    b = battle()
    a = Action(0, "hog-rider", 3, 17, "")
    b.sent(a)
    for k in range(2):
        b.update(*readings("hog-rider cannon fireball ice-spirit the-log", 2), [], 0.9 + 0.2 * k)
        assert b.pending and not b.history
    for k in range(2):
        b.update(*readings("the-log cannon fireball ice-spirit skeletons", 4, 109), [], 1.4 + 0.2 * k)
    assert not b.pending and len(b.history) == 1 and b.history[0].name == "hog-rider"
    assert b.history[0].x == 3.5


def test_unconfirmed_disarms():
    b = battle()
    b.sent(Action(0, "hog-rider", 3, 17, ""))
    for i in range(1, 6):
        b.update(*readings("hog-rider cannon fireball ice-spirit the-log", 8, 110 - i), [], 0.5 + i)
    assert b.locked and not Planner(Stub()).decide(b).action


def test_autoplay_guard():
    l = Layout((540, 960), (0, 0, 540, 960), "portrait", 270.0, 395.0, 29.0, 19.0, 540, True, True)
    b = battle()
    a = Action(0, "hog-rider", 3, 17, "")
    assert authorized_action(b, l, a)
    assert not authorized_action(b, replace(l, kind="split"), a)
    assert not authorized_action(b, l, replace(a, slot=1))
    assert not authorized_action(b, l, replace(a, row=4))
    assert not authorized_action(b, l, replace(a, row=25))
    assert not authorized_action(b, replace(l, panel=False), a)
    b.clock_ok = False
    assert not authorized_action(b, l, a)
    b.clock_ok = True
    b.source = "estimate"
    assert not authorized_action(b, l, a)


@pytest.mark.skipif(not DEMO.is_file(), reason="Optional local replay")
def test_emulator_transport_on_cropped_video():
    class Fake:
        def __init__(self):
            self.actions = []

        def play(self, x, y, stop):
            self.actions.append((x, y))
            return True

    bot = Analyzer(profile=None)
    bot.planner = Planner(Stub())
    fake = Fake()
    movie = Movie(DEMO)
    try:
        _, frame = movie.read(10)
        crop = frame[171:716, :244].copy()
        with pytest.raises(ValueError):
            bot.process(frame, 0, device=fake)
        for i in range(6):
            bot.process(crop, i * 0.18, live=True, device=fake, stop=threading.Event())
        assert not fake.actions and not bot.b.pending
        _, frame = movie.read(10.1)
        crop = frame[171:716, :244].copy()
        bot.process(crop, 1.08, live=True, device=fake, stop=threading.Event())
        assert len(fake.actions) == 1 and bot.b.pending
        (x0, y0), (x1, y1) = fake.actions[0]
        assert 0 < x0 < 244 and 460 < y0 < 535 and 0 < x1 < 244 and 30 < y1 < 450
        guard = threading.Event()
        for i in range(15):
            r = bot.process(np.zeros_like(crop), 1.2 + 0.1 * i, live=True, device=fake, stop=guard).record
            assert r["checking"] and not r["ready"] and not r["sent"] and not guard.is_set()
        r = bot.process(np.zeros_like(crop), 2.8, live=True, device=fake, stop=guard).record
        assert guard.is_set() and r["disarm_reason"] and not r["armable"]
        for i in range(4):
            r = bot.process(crop, 3.0 + .1*i, live=True).record
        assert r["valid"] and not r["sent"] and not bot.b.locked
        assert len(fake.actions) == 1
    finally:
        movie.close()


@pytest.mark.parametrize("fps", [5, 12, 30, 60])
def test_missing_timer_does_not_depend_on_frame_rate(fps):
    b = battle()
    initial = b.deck.copy()
    hud, cards = readings("hog-rider cannon fireball ice-spirit the-log")
    partial = dict(hud, clock=None, confidence=.48, evidence=["towers", "elixir_drop"])
    for i in range(fps):
        b.update(partial, cards, [], .6 + i/fps)
        assert not b.locked and not b.valid and not b.legal(0) and not b.clock_ok
    for i in range(3):
        b.update(dict(hud, clock=109), cards, [], 1.6 + i/fps)
        assert not b.locked and b.valid and b.good == i+1
    assert b.deck == initial and b.legal(0)
    b.update(partial, cards, [], 2.4)
    b.update(partial, cards, [], 6.5)
    assert b.locked and not b.valid


def test_expired_gap_cannot_resume_input_on_return():
    b = battle()
    hud, cards = readings("hog-rider cannon fireball ice-spirit the-log")
    b.update(dict(hud, clock=None, confidence=.2), cards, [], 1.)
    b.update(dict(hud, clock=107), cards, [], 3.)
    assert b.locked and not Planner(Stub()).decide(b).action


@pytest.mark.skipif(not DEMO.is_file(), reason="Optional local replay")
def test_auto_deck_from_embedded_replay():
    m = Movie(DEMO)
    bot = Analyzer(profile=None)
    try:
        while item := m.read(5):
            t, frame = item
            r = bot.process(frame, t).record
            assert not r["sent"]
            if r["action"]:
                a = r["action"]
                assert r["hand"][a["slot"]]["playable"]
            if t > 12:
                break
        assert set(bot.b.deck) == set(
            "graveyard furnace goblin-hut barbarian-barrel knight poison skeletons ice-wizard".split()
        )
    finally:
        m.close()
