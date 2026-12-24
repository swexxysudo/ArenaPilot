from dataclasses import replace
from math import hypot
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from royalbot import android, board
from royalbot.combat import CARDS, UNITS, can_hit, viable, aim_points, roll_contact, valid_attack
from royalbot.engine import authorized_action
from royalbot.geometry import Layout
from royalbot.state import Action, Unit
from royalbot.tactics import BUILDING_ONLY, Planner, spell_allowed
from test_engine import Stub, battle


def target(name, x=3.5, y=20.5, **kwargs):
    return Unit(name, "enemy", x, y, .94, hits=5, **kwargs)


class ForceFirst(Stub):
    def infer(self, b):
        # Try to force a point-blank deployment in either lane.
        tiles = np.zeros((4, 32, 18))
        tiles[0, 20, [3, 14]] = 100
        return 1, np.array([100., 0, 0, 0]), tiles


@pytest.mark.parametrize("name", ["the-log", "barbarian-barrel", "earthquake"])
def test_all_air_variants_and_conflicting_labels(name):
    b = battle("the-log barbarian-barrel earthquake arrows fireball")
    for slug, card in CARDS.items():
        for kind in card["units"]:
            if not UNITS[kind]["flying"]:
                continue
            u = target(slug, unit=kind)
            b.units = [u]
            assert not can_hit(name, u) and not viable(b, name)
            assert not aim_points(name, u, 3.5, 22.5)
            assert can_hit("arrows", u)
    for kind in board._AIR:
        assert not can_hit(name, target(board._CARDS.get(kind, kind), unit=kind))
    for u in [target("balloon", unit="knight"), target("knight", unit="bat"),
              target("spirit-empress"), target("unknown")]:
        assert not can_hit(name, u)
    assert can_hit(name, target("spirit-empress", unit="spirit-empress"))
    assert can_hit(name, target("phoenix", unit="phoenix-egg"))


def test_flicker_and_overlapping_air_track_do_not_authorize_log():
    b = battle("the-log barbarian-barrel musketeer arrows fireball")
    log = Action(0, "the-log", 3, 22, "test")
    for name in ("bats", "bats", "knight", "knight", "knight", "knight"):
        b.elapsed += .04
        b._track([target(name)])
        assert not spell_allowed(b, log)
    for _ in range(8):
        b.elapsed += .04
        b._track([target("knight")])
    assert spell_allowed(b, log)
    b.units.append(target("baby-dragon", x=3.9))
    assert not spell_allowed(b, log)
    b.units[0].badge = True
    assert spell_allowed(b, log)
    b.units[0].x = 14.5
    assert not spell_allowed(b, log)


@pytest.mark.parametrize("fps", [10, 30, 60, 120])
def test_crossing_target_velocity_and_intercept(fps):
    b = battle("the-log barbarian-barrel musketeer arrows fireball")
    for i in range(fps+1):
        b.elapsed += 1/fps
        b._track([target("knight", 3.5 + 2*i/fps, 19.5 + i/fps)])
    u = b.units[0]
    assert u.vx == pytest.approx(2, abs=.05)
    assert u.vy == pytest.approx(1, abs=.05)
    assert not aim_points("the-log", u, u.x, u.y+4)
    t = roll_contact("the-log", u, u.y+4)
    assert aim_points("the-log", u, u.x+2*t, u.y+4)
    assert not aim_points("the-log", u, u.x+1, u.y+.5)


def test_retreating_unit_leaves_barrel_range_before_latest_contact():
    u = target("knight", x=7.11, y=19.18, vx=-.26, vy=-2.09)
    assert not aim_points("barbarian-barrel", u, 6.5, 20.5)
    assert aim_points("the-log", u, 6.5, 20.5)


def test_roll_checks_allied_shot_before_distant_impact():
    b = battle("the-log barbarian-barrel musketeer arrows fireball")
    u = target("knight", y=18.5, hp=.05)
    b.hp[2] = 0
    b.units = [u, Unit("wizard", "ally", 3.5, 23.5, .99, hits=6)]
    near = Action(0, "the-log", 3, 19, "test")
    assert spell_allowed(b, near)
    assert not spell_allowed(b, replace(near, row=23))


@pytest.mark.parametrize("x", [3.5, 14.5])
@pytest.mark.parametrize("name", ["mini-pekka", "pekka", "prince", "knight"])
def test_musketeer_shoots_from_outside_melee_even_against_bad_model(x, name):
    b = battle("musketeer hog-rider ice-golem skeletons the-log")
    u = target(name, x, vy=1.6)
    b.units = [u]
    a = Planner(ForceFirst()).decide(b).action
    assert a.name == "musketeer"
    px, py = a.col+.5, a.row+.5
    assert hypot(px-x, py-u.y) >= 4
    fx, fy = u.predicted(1.1)
    assert hypot(px-fx, py-fy) >= 4
    fx, fy = u.predicted()
    assert hypot(px-fx, py-fy) <= 6
    layout = Layout((540,960),(0,0,540,960),"portrait",270.,395.,29.,19.,540,True,True)
    assert not authorized_action(b, layout, replace(a, col=int(x), row=20))


@pytest.mark.parametrize("foe", sorted(BUILDING_ONLY))
def test_building_seekers_cannot_be_distracted_by_ice_golem(foe):
    b = battle("ice-golem cannon musketeer hog-rider the-log")
    b.units = [target(foe)]
    action = Planner(ForceFirst()).decide(b).action
    assert action and action.name in {"musketeer", "cannon"}
    assert not valid_attack(b.units[0], Unit("ice-golem", "ally", 3.5, 20.5, .99))


@pytest.mark.parametrize("x", [3.5, 14.5])
def test_ice_golem_kites_inward_and_needs_cover(x):
    b = battle("ice-golem hog-rider giant wall-breakers cannon")
    b.units = [target("mini-pekka", x)]
    p = Planner(ForceFirst())
    a = p.decide(b).action
    assert a.name == "ice-golem" and "Увести" in a.reason
    assert 2.5 <= (a.col+.5-x) * (1 if x < 9 else -1) <= 4.5
    b.hp[2:4] = [0, 0]
    advice = p.decide(b)
    assert not advice.proposal or advice.proposal.name != "ice-golem"


def test_check_frame_age_again_after_focus(monkeypatch):
    dev = android.Emulator("emulator-5554")
    dev._frame = (10., 540, 960)
    clock = Mock(return_value=10.03)
    monkeypatch.setattr(android, "monotonic", clock)
    def slow_focus():
        clock.return_value = 10.17
        return True
    dev._check_focus = slow_focus
    dev._run = Mock(side_effect=AssertionError("no ADB"))
    assert not dev.play((120, 830), (210, 500), Event(), max_age=.15)
    assert dev._frame is None
