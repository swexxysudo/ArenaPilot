from dataclasses import replace
import cv2
import numpy as np
from royalbot.field import FieldPrior
from royalbot.board import _badges, _python_badges
from royalbot.state import Unit, Battle
from royalbot.sequence import SequencePrior
from royalbot.scouting import _deck_table


def test_lane_hints_require_current_observations_and_follow_threat():
    b=Battle()
    b.elixir=7.
    b.source="bar"
    u=Unit("hog-rider","enemy",3.5,19,.9,hits=3)
    b.units=[u]
    field=FieldPrior()
    options=["unknown","the-log","cannon","mini-pekka"]
    left=field.infer(b,options)
    u.x=14.5
    right=field.infer(b,options)
    for n in options[1:]:
        assert left[n].shape==(18,) and left[n].min()>=-.321 and left[n].max()==0.
    assert "unknown" not in left
    for n in ("the-log","mini-pekka"):
        assert left[n][3]>left[n][14] and right[n][3]<right[n][14]
    assert field.metrics["accuracy"]>field.metrics["baseline"]
    b.source="estimate"
    assert not field.infer(b,options)
    b.source="bar"
    u.observed=False
    assert not field.infer(b,options)


def test_group_defence_counts_a_swarm_once():
    field=FieldPrior()
    u=Unit("balloon","enemy",14.,20.,.9,hits=3)
    assert field.counters([replace(u,observed=False)]) is None
    single=field.counters([u])
    assert np.array_equal(single,field.counters([u,replace(u,x=15.)]))
    dual=field.counters([u,replace(u,name="hog-rider")])
    assert not np.array_equal(single,dual)
    assert np.abs(dual).max()<=.461
    assert field.counter_metrics["accuracy"]>field.counter_metrics["base"]


def test_deck_and_sequence_upgrade():
    assert _deck_table()[2]["extra"]==21992
    model=SequencePrior()
    assert model.params["a.weight"].shape==(512,384)
    assert model.metrics['lane']>model.metrics['before'][3]
    assert model.metrics['top2']>model.metrics['before'][1]


def test_fast_detector_agrees_on_badge_and_noncontiguous_input():
    frame=np.zeros((652,368,3),np.uint8)
    for x,y in ((35,49),(160,220),(330,472),(274,120)):
        cv2.rectangle(frame,(x-4,y-4),(x+4,y+4),(102,35,206),-1)
        cv2.rectangle(frame,(x-1,y-2),(x+1,y+2),(255,255,255),-1)
    for sample in (frame,frame[:,::-1]):
        def read(func):
            return [(v.x,v.y,v.team,v.hp) for v in func(sample)]
        assert read(_badges)==read(_python_badges)
