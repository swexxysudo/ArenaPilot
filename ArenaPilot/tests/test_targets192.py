"""Compression, tower coverage and dispatch on the last hit before 2:02."""
from dataclasses import replace

import numpy as np

from royalbot.board import _health
from royalbot.combat import viable
from royalbot.state import Action, Unit
from royalbot.tactics import Planner, spell_allowed
from test_engine import Stub, battle


def short_bar():
    # BGR sample from a compressed 540x960 arena, after reprojection.
    frame = np.zeros((3, 42, 3), np.uint8)
    frame[:, 5:8] = [(92, 56, 168), (88, 48, 191), (81, 41, 174)]
    frame[:, 8:22] = (71, 44, 96)
    return frame


def test_short_bar_needs_both_red_tip_and_continuous_empty_part():
    frame = short_bar()
    assert _health(frame, 0, 1, "enemy")[1] == .18
    assert _health(frame, 0, 1, "ally")[1] is None
    frame[:, 11:14] = 0
    assert _health(frame, 0, 1, "enemy")[1] is None
    frame = short_bar()
    frame[:, 5:8] = (71, 44, 96)
    assert _health(frame, 0, 1, "enemy")[1] is None


def test_low_archer_with_other_tower_still_full():
    b = battle("cannon fireball hog-rider the-log musketeer", 9)
    b.hp[2] = b.peaks[2] = 1206
    archer = Unit("magic-archer", "enemy", 3.28, 19.09, .535, hits=4,
                  hp=_health(short_bar(), 0, 1, "enemy")[1], hp_time=b.elapsed)
    b.units = [archer]
    log = Action(3, "the-log", 3, 21, "test")
    assert not spell_allowed(b, log)
    assert Planner(Stub()).decide(b).action.name == "hog-rider"
    for changed in [replace(archer, hp=.25), replace(archer, hp=None),
                    replace(archer, hp_time=b.elapsed-.3), replace(archer, vy=-2)]:
        b.units = [changed]
        assert viable(b, "the-log")
    b.units = [archer, replace(archer, x=4.5, hp=1.)]
    assert spell_allowed(b, log)
    b.units = [archer]
    b.hp[2] = 0
    assert spell_allowed(b, log)


def test_unknown_low_target_does_not_delay_a_charge_or_second_threat():
    from royalbot.tactics import _recheck_cannon
    b = battle("cannon fireball hog-rider the-log musketeer", 9)
    for _ in range(3):
        b.elapsed += .04
        b._track([Unit("unknown", "enemy", 3.4, 19.1, .52, hp=.18)])
    u = b.units[0]
    assert _recheck_cannon(b, [u])
    assert not _recheck_cannon(b, [u, replace(u, x=14)])
    for change in (dict(vy=1.5), dict(y=22.), dict(hp=None), dict(low_since=b.elapsed-.51),
                   dict(hp_time=b.elapsed-.1), dict(name="dark-prince")):
        assert not _recheck_cannon(b, [replace(u, **change)])
    b.hp[2] = 0
    assert not _recheck_cannon(b, [u])
