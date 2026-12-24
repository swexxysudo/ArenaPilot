import numpy as np
from royalbot.sequence import SequencePrior
from royalbot.state import Event, Battle
from royalbot.policy import Policy


def scene():
    b = Battle()
    b.elapsed = 126.
    b.hand = [dict(name=name) for name in ("fireball", "hog-rider", "cannon", "ice-spirit", "ice-golem")]
    b.history = [Event(114., "ally", "musketeer"), Event(119., "ally", "skeletons"),
                 Event(124., "enemy", "hog-rider")]
    return b


def test_context_changes_and_bounded_zone_scores():
    model, b = SequencePrior(), scene()
    first = model.infer(b)
    assert len(first) == 4 and "ice-golem" not in first
    for adjustment, zone in first.values():
        assert abs(adjustment) <= .75
        assert zone.shape == (32,18) and zone.max() == 0 and zone.min() >= -.601
        assert np.isfinite(zone).all()
    assert model.infer(b) is first
    b.history.append(Event(125., "enemy", "balloon"))
    new = model.infer(b)
    assert new is not first
    assert any(first[n][0] != new[n][0] for n in first)
    b.hand[:4] = b.hand[:4][::-1]
    swapped = model.infer(b)
    for n in new:
        assert np.allclose(new[n][0], swapped[n][0])
        assert np.allclose(new[n][1], swapped[n][1])


def test_no_opponent_no_adjustment_or_unknown_mappings():
    model, b = SequencePrior(), scene()
    b.history.pop()
    assert model.infer(b) == {}
    b.history.append(Event(b.elapsed, "enemy", "knight"))
    b.hand[0]["name"] = "unknown"
    assert "unknown" not in model.infer(b)
    assert model.metrics['test'] > 100000
    assert model.metrics['top1'] > model.metrics['base'][0]
    assert model.metrics['zone'] > model.metrics['base'][1]


def test_int8_model_and_float_override(monkeypatch):
    monkeypatch.delenv("ARENA_FP32", raising=False)
    assert Policy().fast
    monkeypatch.setenv("ARENA_FP32", "1")
    assert not Policy().fast


def test_positions_and_six_card_history_influence_scores():
    model = SequencePrior()
    b = scene()
    b.history = [Event(108+i, "enemy", "knight", 3.5, 6.) for i in range(5)] + b.history
    before = model.infer(b)
    b.history[-1] = Event(124., "enemy", "hog-rider", 14., 14.)
    after = model.infer(b)
    assert any(not np.allclose(before[k][1],after[k][1]) for k in before)
    assert any(np.ptp(zone,axis=1).max() > 0 for _,zone in after.values())
    assert model.metrics["games"][0] > 300000
    assert model.metrics["train"] > 20000000
    assert model.metrics["partial"] > model.metrics["partial_old"]


def test_heldout_data_and_history_bounds():
    model = SequencePrior()
    ids = [model.ids["musketeer"]]*12
    hand = [model.ids[k] for k in ("knight","archers","cannon","zap")]
    a = model.predict(ids,[99.]*12,20.,hand,[None]*4,[None]*4)
    b = model.predict(ids,[40.]*12,20.,hand,[None]*4,[None]*4)
    assert all(np.isfinite(arr).all() for arr in a)
    assert all(np.allclose(x,y) for x,y in zip(a,b))
    ids[-1] = model.ids["giant"]
    c = model.predict(ids,[40.]*12,20.,hand,[None]*4,[None]*4)
    assert not np.allclose(a[0],c[0])
