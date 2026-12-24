import numpy as np
from royalbot.state import Battle, Event
from royalbot.scouting import forecast, relative_tiles
from royalbot.sequence import SequencePrior
from training.features17 import additional


def test_forecast_does_not_change_observations_and_stops_when_seen():
    b = Battle()
    b.enemy_deck = ['hog-rider', 'musketeer', 'ice-golem']
    assert forecast(tuple(b.enemy_deck[:2])) is None
    assert forecast(tuple(b.enemy_deck)) == 'the-log'
    assert forecast(tuple(reversed(b.enemy_deck))) == 'the-log'
    assert 'the-log' not in b.enemy_deck and not b.history and not b.units
    b.enemy_deck.append('the-log')
    assert forecast(tuple(b.enemy_deck)) is None
    assert forecast(('hog-rider','musketeer','unknown')) is None


def test_placements_follow_lane_and_expire():
    b = Battle()
    b.elapsed = 30
    b.history = [Event(28,'enemy','hog-rider',3.5,14.5)]
    left = relative_tiles(b,'cannon')
    assert left.shape == (32,18)
    b.history = [Event(28,'enemy','hog-rider',14.5,14.5)]
    right = relative_tiles(b,'cannon')
    assert np.array_equal(left[:,::-1],right)
    assert not np.array_equal(left,right)
    b.elapsed = 34
    assert relative_tiles(b,'cannon') is None
    b.history.append(Event(33,'ally','hog-rider',14.5,17.5))
    assert relative_tiles(b,'cannon') is None


def test_mana_uses_past_costs_only_and_resets_per_game():
    names = ['unknown','ice-spirit','hog-rider','mirror','knight']
    def simulate(cards):
        group = np.array([0,0,0,0,1])
        tick = np.array([56,60,112,168,56])
        side = np.array([0,1,0,0,0])
        coords = np.ones(5,dtype=np.int32)
        past = np.full((5,12),-1)
        return additional(group,tick,side,np.array(cards),coords,coords,past,names)[:,0]
    low = simulate([1,1,2,2,2])
    high = simulate([2,4,2,1,1])
    assert low.tolist() == [60,61,60,30,60]
    assert high.tolist() == [60,61,30,10,60]
    assert simulate([2,1,1,2,2])[2] == high[2]


def test_hidden_elixir_and_longer_locations():
    model=SequencePrior()
    ids=[model.ids["knight"]]*12
    hand=[model.ids[n] for n in ("hog-rider","zap","fireball","musketeer")]
    def predict(mana,extra=None):
        return model.predict(ids,[1.]*12,90,hand,[None]*7+[extra],[None]*7+[15.5],mana)[0]
    assert np.allclose(predict(None),predict(-1))
    assert not np.allclose(predict(3.),predict(9.))
    assert not np.allclose(predict(6.),predict(6.,4.5))
