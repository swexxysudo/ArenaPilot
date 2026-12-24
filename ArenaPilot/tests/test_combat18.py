import pytest
import numpy as np
from dataclasses import replace
from royalbot.state import Unit, Event
from royalbot.tactics import Planner, spell_allowed
from royalbot.combat import DATA, DIRECT, CARDS, covered, viable, stats, aim_points
from royalbot.engine import authorized_action
from royalbot.guide import NOTES, row
from royalbot.hand import COSTS
from royalbot.geometry import Layout
from test_engine import Stub, battle

class PreferSpell(Stub):
    def infer(self,b):
        tiles=np.zeros((4,32,18))
        tiles[0,18,14]=90
        return 1, np.array([80.,0,0,0]), tiles

def enemy(name="goblins",x=3.5,y=19.5,hp=None):
    return Unit(name,'enemy',x,y,.95,hits=4,hp=hp)

def new():
    return battle('the-log barbarian-barrel zap arrows fireball',10)

def test_database():
    assert set(CARDS)==set(COSTS)==set(NOTES)
    assert len(CARDS)==124 and DATA['wiki_pages']==286
    assert sum(bool(c["wiki"]) for c in CARDS.values())==120
    assert all(len(row(name))==7 for name in CARDS)
    assert all(CARDS[s]["damage"] and CARDS[s]['radius'] for s in DIRECT)
    assert row('the-log')[5]=='3.9 × 10.1'
    assert stats(enemy('knight'))['hp']==1766
    assert stats(enemy('musketeer'))['damage']==217
    assert stats(replace(enemy('golem'),unit='golemite'))['hp']<stats(enemy('golem'))['hp']

@pytest.mark.parametrize('spell',sorted(DIRECT))
def test_no_cast_on_disappeared_or_dead_target(spell):
    b=new()
    b.overtime=True
    for target in [replace(enemy(),observed=False),enemy('unknown'),enemy(hp=0),
                   replace(enemy(),hits=1),replace(enemy(),confidence=.27)]:
        b.units=[target]
        assert not viable(b,spell)
        assert not Planner(PreferSpell()).decide(b).action

def test_log_guard_tracks_and_rechecks_after_loss():
    b=new()
    for _ in range(3):
        b.elapsed+=.06
        b._track([enemy()])
    p=Planner(PreferSpell())
    a=p.decide(b).action
    assert a and a.name=='the-log' and abs(a.col-3)<=1 and a.row>=19
    layout=Layout((540,960),(0,0,540,960),'portrait',270.,395.,29.,19.,540,True,True)
    assert authorized_action(b,layout,a)
    assert not authorized_action(b,layout,replace(a,col=14))
    b.elapsed+=.04
    b._track([])
    assert b.units and not b.units[0].observed
    assert not authorized_action(b,layout,a)
    assert not p.decide(b).action

def test_log_travel_and_ground_only():
    b=new()
    b.units=[enemy("balloon"),enemy("bats")]
    assert not viable(b,"the-log") and not viable(b,"barbarian-barrel")
    assert len(viable(b,"arrows"))==2
    assert not aim_points('the-log',enemy(),3.5,17.5)
    assert not aim_points('barbarian-barrel',enemy(y=11),3.5,17.5)
    assert aim_points('the-log',enemy(y=11),3.5,17.5)
    assert not aim_points('the-log',replace(enemy(),vx=2),3.5,23.5)
    b.units=[enemy(y=5)]
    assert Planner(PreferSpell()).decide(b).action.name not in ('the-log','barbarian-barrel')

def test_single_shot_ally_and_other_lane():
    b=new()
    u=enemy("knight",hp=.06)
    friend=Unit('musketeer','ally',3.5,22,.95,hits=5)
    b.units=[u,friend]
    assert covered(b,u,'the-log')
    assert not Planner(PreferSpell()).decide(b).action
    v=enemy("hog-rider",14.5,19)
    b.units.append(v)
    a=Planner(PreferSpell()).decide(b).action
    assert a.name=='the-log' and abs(a.col-14)<=1
    assert not spell_allowed(b,replace(a,col=3))
    b.units=[u,replace(friend,x=14)]
    assert not covered(b,u,'the-log')
    b.units=[u,replace(friend,name="giant")]
    assert not covered(b,u,'the-log')
    b.units=[u,replace(friend,observed=False)]
    assert not covered(b,u,'the-log')

def test_princess_tower_not_counted_twice_or_when_destroyed():
    b=new()
    u=enemy('skeletons')
    b.units=[u]
    assert covered(b,u,'the-log')
    b.units.append(enemy('giant',4,21))
    assert not covered(b,u,'the-log')
    b.units=[u]
    b.hp[2]=0
    assert not covered(b,u,'the-log')

def test_ally_target_type_and_stale_health():
    b=new()
    u=enemy("balloon",hp=.06)
    friend=Unit("mini-pekka","ally",3.5,20,.96,hits=4)
    b.units=[u,friend]
    assert not covered(b,u,"arrows")
    friend.name='musketeer'
    assert covered(b,u,"arrows")
    u.hp_time=b.elapsed-1
    assert not covered(b,u,'arrows')
    for _ in range(4):
        b.elapsed+=.1
        b._track([enemy(hp=.25)])
    assert b.units[0].hp==.25
    b.elapsed+=.28
    b._track([enemy()])
    assert b.units[0].hp is None

def test_ground_defender_never_finishes_air_and_spell_in_flight():
    b=new()
    u=enemy("archers")
    b.units=[u]
    b.history=[Event(b.elapsed-.6,"ally","fireball",3.5,19.5)]
    assert not viable(b,"the-log")
    b.history[0]=replace(b.history[0],inferred=True)
    assert viable(b,'the-log')
    b.history[0]=replace(b.history[0],inferred=False,x=14)
    assert viable(b,'the-log')
    b.history[0]=replace(b.history[0],x=3.5,t=b.elapsed-2)
    assert viable(b,'the-log')

def test_defensive_aoe_overrides_neural_preference_for_empty_tower():
    b=battle('zap poison rocket lightning arrows')
    b.overtime=True
    p=Planner(PreferSpell())
    assert p.decide(b).action is None
    b.units=[enemy('knight')]
    a=p.decide(b).action
    assert a.name=='zap' and abs(a.col-3)<=2 and spell_allowed(b,a)
    b.units=[]
    b.hp[0]=32
    assert not p.decide(b).action
    b.hp_prev[0]=32
    a=p.decide(b).action
    assert a and spell_allowed(b,a)
    b.history.append(Event(b.elapsed-.1,'ally','fireball',3.5,6.5))
    assert not p.decide(b).action
