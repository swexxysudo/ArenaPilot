import numpy as np

from royalbot.hud import _rubble
from royalbot.learning import Play
from royalbot.state import Action, Battle, Unit


def test_stable_rubble_requires_low_tower_and_active_king():
    b = Battle()
    b.hp[2:4] = [67, 3052]
    b.hud = dict(hp=[None] * 4, king_hp=[None, None], rubble=[False] * 4)
    for t in (1, 2):
        b.elapsed = t
        b._towers()
    b.hud["rubble"][2:] = [True, True]
    for t in (3, 4):
        b.elapsed = t
        b._towers()
    b.hud["king_hp"][1] = 4696
    for t in (5, 5.1, 5.2):
        b.elapsed = t
        b._towers()
        assert b.hp[2:4] == [67, 3052]
    b.elapsed = 5.3
    b._towers()
    assert b.hp[2:4] == [0, 3052]
    b.hud["hp"][2] = 400
    for t in (10, 11):
        b.elapsed = t
        b._towers()
    assert b.hp[2] == 0
    defence = Play("def:dark-prince", "knight", 5, 0, None, 67)
    defence.assess(b)
    assert defence.partial_effect < 0


def test_stone_rim_around_wood_not_an_empty_screen():
    frame = np.zeros((960, 540, 3), np.uint8)
    assert not _rubble(frame, 2)
    frame[555:602, 76:140] = (162, 175, 202)
    assert not _rubble(frame, 2)
    frame[570:586, 100:116] = (95, 137, 185)
    assert _rubble(frame, 2) and not _rubble(frame, 3)


def test_dropped_digit_cannot_create_a_finishable_tower():
    b = Battle()
    b.hp[0] = 2383
    for t, hp in ((0, 266), (.05, 266), (.11, 266), (.15, None), (.2, 2066), (.28, 2066)):
        b.elapsed = t
        b.hud = dict(hp=[hp, None, None, None])
        b._towers()
        assert b.hp[0] >= 2066
    assert b.hp[0] == 2066
    for t in (1, 1.3):
        b.elapsed = t
        b.hud["hp"][0] = 300
        b._towers()
    assert b.hp[0] == 300


def test_contradictory_expensive_spawn_needs_stronger_evidence():
    b = Battle()
    b.enemy_deck = ["archers", "guards", "dark-prince", "rage", "ice-golem",
                    "heal-spirit", "firecracker", "magic-archer"]
    for confidence in (.51, .76, .77, .77, .77):
        b.elapsed += .08
        b._track([Unit("lava-hound", "enemy", 14, 14, confidence, badge=True)])
        assert b.units[0].name == "unknown"
    for _ in range(2):
        b.elapsed += .08
        b._track([Unit("lava-hound", "enemy", 14, 14, .95, badge=True)])
    assert b.units[0].name == "lava-hound"


def test_late_draw_does_not_confirm_a_timed_out_command():
    b = Battle()
    b.deck = ["hog-rider", "the-log"]
    b.slots[0] = "hog-rider"
    b.sent(Action(0, "hog-rider", 3, 17, ""))
    b.hand = [dict(name="the-log", confidence=.95)]
    for t in (3.4, 3.6):
        b.elapsed = t
        b._cards()
    assert b.locked and b.history[0].inferred


def test_units_can_cross_destroyed_tower_and_threat_moves_to_surviving_towers():
    from unittest.mock import Mock
    from royalbot.engine import Analyzer
    from royalbot.geometry import TOWERS
    from royalbot.tactics import _danger
    a = Analyzer.__new__(Analyzer)
    a.b, a.board, a.pool = Battle(), Mock(), None
    a.board.detect_native.return_value = []
    a.b.hp[2:4] = [0, None]
    a._units(Mock(is_reference=False), None, None)
    assert a.board.detect_native.call_args.kwargs["destroyed"] == (2,)
    u = Unit("dark-prince", "enemy", *TOWERS[2], .9)
    assert _danger(u, [TOWERS[3], TOWERS[5]]) < _danger(u, [TOWERS[2], TOWERS[3], TOWERS[5]])
