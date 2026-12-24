import pytest

from royalbot.combat import aim_points, in_flight
from royalbot.state import Action
from royalbot.tactics import Planner, legal_tiles
from royalbot.policy import Policy
from test_defence193 import ForceFirst, target
from test_engine import battle, readings


@pytest.mark.parametrize("first", ["the-log", "knight", "mini-pekka", "earthquake"])
def test_ground_distraction_does_not_override_air_defence(first):
    b = battle(f"{first} musketeer hog-rider ice-golem fireball")
    b.units = [target("goblins", y=17), target("balloon", x=14.5, y=22.5)]
    action = Planner(ForceFirst()).decide(b).action
    assert action.name == "musketeer" and action.col >= 9


@pytest.mark.parametrize("foe,y,expected", [
    ("minions", 20, "musketeer"), ("balloon", 25, "musketeer"), ("balloon", 19, "cannon")
])
def test_cannon_only_for_reachable_air_pull(foe, y, expected):
    b = battle("cannon musketeer hog-rider ice-golem fireball")
    b.units = [target(foe, y=y)]
    assert Planner(ForceFirst()).decide(b).action.name == expected


def test_spell_prioritizes_imminent_tower_hit_over_opposite_swarm():
    b = battle("fireball musketeer hog-rider ice-golem the-log")
    hog = target("hog-rider", x=14.5, y=23, vy=1.6)
    b.units = [target("skeletons", x=x) for x in (3, 4, 5)] + [hog]
    a = Planner(ForceFirst()).decide(b).action
    assert a.name == "fireball" and aim_points(a.name, hog, a.col+.5, a.row+.5)


def test_ground_defence_falls_back_to_other_lane_without_air_answer():
    b = battle("knight skeletons hog-rider ice-golem musketeer")
    b.units = [target("mini-pekka"), target("balloon", x=14.5, y=22.5)]
    advice = Planner(ForceFirst()).decide(b)
    assert advice.action.name == "knight" and advice.action.col < 9
    assert advice.context == "def:mini-pekka"


def test_draw_does_not_restart_spell_travel_time():
    b = battle("fireball musketeer hog-rider ice-golem the-log")
    b.sent(Action(0, "fireball", 3, 20, "test"))
    b.elapsed += 1
    _, b.hand = readings("the-log musketeer hog-rider ice-golem knight")
    b._cards()
    b._cards()
    u = target("knight")
    assert not b.pending and in_flight(b, u, .4) > 0
    b.elapsed += .6
    assert in_flight(b, u, 1) == 0


def test_cached_tiles_are_isolated_and_follow_destroyed_towers():
    b = battle()
    mask = legal_tiles("cannon", b)
    assert mask.any() and not mask[26, 3]
    mask[:] = False
    assert legal_tiles("cannon", b).any()
    b.hp[2] = 0
    assert legal_tiles("cannon", b)[26, 3]


def test_small_jitter_can_reuse_scores_but_a_new_cell_or_bridge_crossing_cannot():
    b = battle()
    u = target("knight", x=3.85, y=14.2)
    b.units = [u]
    p = Policy()
    initial = p.infer(b)
    u.x = 3.9
    assert p.infer(b) is initial
    u.vx = .2
    moved = p.infer(b)
    assert moved is not initial
    u.y = 14.41
    assert p.infer(b) is not moved
