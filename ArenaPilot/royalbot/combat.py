"""Visible targets and conservative estimates of damage before spell impact."""
import json
from pathlib import Path
from math import hypot
from .geometry import TOWERS

DATA = json.loads((Path(__file__).with_name('data')/'catalog18.json').read_bytes())
CARDS, UNITS = DATA['cards'], DATA['units']
TOWER_HITS = {int(k):v for k,v in DATA['princess'].items()}
ROLL_SPEED = {'the-log': 5., 'barbarian-barrel': 4.5}
ROLL = set(ROLL_SPEED)
ROLL_START = .43
ROLL_MARGIN = .15
GROUND = ROLL | {'earthquake'}
DIRECT = ROLL | set('zap giant-snowball arrows fireball lightning rocket royal-delivery poison tornado earthquake vines goblin-curse void'.split())
# Approximate seconds from command to first damaging hit. No server timing is exposed.
DELAYS = {'royal-delivery':2.6,'rocket':1.7,'fireball':1.25,'arrows':1.05,
          'giant-snowball':1.0,'lightning':.95,'poison':1.,'void':1.35,
          'the-log':.85,'barbarian-barrel':.8,'cannon':1.}
SLOW_RAMP = {'sparky','mighty-miner','inferno-tower','inferno-dragon','mortar'}


def stats(u):
    if u.unit in UNITS:
        return UNITS[u.unit]
    entries=CARDS.get(u.name,{}).get('units')
    return UNITS.get(entries[0],{}) if entries else {}


def visible(u):
    return u.observed and (u.hp is None or u.hp>0)


def confirmed(u):
    return (visible(u) and u.hits>=2 and u.confidence>=.43 and
            u.name in CARDS and bool(stats(u).get('hp')))


def airborne(u):
    return bool(stats(u).get('flying'))


def can_hit(name,u):
    if name not in GROUND:
        return True
    forms = CARDS.get(u.name, {}).get("units", ())
    # A card and its entity can disagree when tracks cross or change form.
    if not forms or (u.unit and u.unit not in forms):
        return False
    if u.name == "spirit-empress" and not u.unit:
        return False
    return stats(u).get("flying") is False


def reliable_ground(b, target):
    if b.elapsed - target.last_air < .35:
        return False
    if target.votes:
        recent = list(target.votes)[-3:]
        if (len(recent) < 3 or any(n != target.name for n, _, _ in recent)
                or min(p for _, p, _ in recent) < .45):
            return False
        if (not target.badge and target.hp is None and
                any(u.team == 'enemy' and u is not target and in_range(target, u, 1.4)
                    and (b.elapsed - u.last_air < .35 or airborne(u)) for u in b.units)):
            return False
    return True


def in_range(src,dst,radius):
    return (src.x-dst.x)**2+(src.y-dst.y)**2 <= radius**2


def roll_contact(name, u, y, age=0.):
    """Seconds until contact measured from the current observation."""
    speed = ROLL_SPEED[name]
    return (y - u.y + speed * (ROLL_START - age)) / (speed + max(-2.2, min(2.2, u.vy)))


def valid_attack(unit, target):
    info=stats(unit)
    other=stats(target)
    return (info.get('damage') and info.get('reach') and
            (not info['buildings'] or other.get('building')) and
            info['air' if other.get('flying') else 'ground'] and
            in_range(unit,target,info['reach']+.22))


def in_flight(b,target,delay):
    # Only a confirmed friendly cast has both a location and an event.
    for e in reversed(b.history[-10:]):
        age=b.elapsed-e.t
        if age>3:
            break
        if (e.team!='ally' or e.inferred or e.x is None or e.y is None or
            e.name not in DIRECT or not can_hit(e.name,target)):
            continue
        # Confirmation can arrive a second after the spell started travelling.
        if e.dispatched_at is not None:
            age = b.elapsed - e.dispatched_at
        card=CARDS[e.name]
        wait = (roll_contact(e.name, target, e.y, age) if e.name in ROLL
                else DELAYS.get(e.name, .7) - age)
        if not -.18<=wait<=delay:
            continue
        x,y=target.predicted(max(0.,wait))
        if e.name in ROLL:
            width,length=card['path']
            if abs(x-e.x)>width/2 or not 0<=e.y-y<=length:
                continue
        elif hypot(x-e.x,y-e.y)>card['radius']-.15:
            continue
        if e.name in {'lightning','void','vines','tornado','goblin-curse'}:
            continue
        return card['damage'] or 0
    return 0


def covered(b,target,spell,delay=None):
    """Would an unambiguous source likely finish this target before impact?"""
    info=stats(target)
    if not info.get('hp'):
        return False
    fraction=target.hp
    if target.hp_time is not None and b.elapsed-target.hp_time>.22:
        fraction=None
    # Without a current bar, require enough damage for full health. Never
    # treat an unreadable bar as an almost-dead target.
    hp=info['hp'] * (1 if fraction is None else min(1.,fraction+.035))
    hp+=info.get('shield') or 0
    if delay is None:
        delay=DELAYS.get(spell,.7)
    incoming=in_flight(b,target,delay)
    if incoming>=hp:
        return True
    # A hit on a hidden Bush releases goblins. Don't count it as a cleared lane.
    if hp>900 or info.get('shield') or target.name=='ronin' or (target.unit or target.name)=='suspicious-bush':
        return False
    rivals=[u for u in b.units if u is not target and u.team=='enemy' and visible(u)]
    for ally in b.units:
        if (ally.team!='ally' or not confirmed(ally) or ally.name in SLOW_RAMP or
                not valid_attack(ally,target)):
            continue
        a=stats(ally)
        distance=hypot(ally.x-target.x,ally.y-target.y)
        eta=max(.28,a['first'] or a['interval'] or 1.)+max(0.,distance-1)/14
        if (b.elapsed-target.hit_time < .6 and fraction is not None
                and target.hit_fraction >= fraction and a.get('interval')):
            eta=max(.12,a['interval']-(b.elapsed-target.hit_time))
        if eta>delay or any(valid_attack(ally,u) or
                (u.name=='unknown' and in_range(ally,u,a['reach']+.25)) for u in rivals):
            continue
        # Avoid predicting a hit on a target already moving out of reach.
        ax,ay=ally.predicted(eta)
        x,y=target.predicted(eta)
        if hypot(x-ax,y-ay)>a['reach']+.35:
            continue
        incoming+=a['damage']*.93
    if not info.get('building'):
        for i in (2,3):
            x,y=TOWERS[i]
            live=b.hp[i]
            if not live or b.elapsed-b.hp_last_seen[i]>.8:
                continue
            # A session can start after one princess tower took damage.
            damage=TOWER_HITS.get(max(b.peaks[2], b.peaks[3], live))
            if not damage or (.8>delay and not .8-delay<=b.elapsed-target.hit_time<.65):
                continue
            px,py=target.predicted(.8)
            if (hypot(x-target.x,y-target.y)>7.1 or hypot(x-px,y-py)>7.5 or
                any(hypot(x-u.x,y-u.y)<=7.5 for u in rivals)):
                continue
            # Allow for bar rounding once on a known tower's single shot.
            if fraction is not None and info['hp']*(fraction+.02)<=damage:
                return True
            incoming+=damage*.93
    return incoming>=hp


def aim_points(name,u,x,y):
    # Accept both the planner's tile grid and one final scalar check.
    if not can_hit(name, u):
        return False
    if name in ROLL:
        width,length=CARDS[name]['path']
        t = roll_contact(name, u, y)
        # Both endpoints of the dispatch window must intersect. A target
        # retreating in the direction of the roll can outrun its far end.
        late = roll_contact(name, u, y, -ROLL_MARGIN)
        travel = ROLL_SPEED[name] * (t - ROLL_START)
        late_travel = ROLL_SPEED[name] * (late - ROLL_START - ROLL_MARGIN)
        return ((abs(x-u.x-t*u.vx) <= width*.5-.20) &
                (abs(x-u.x-late*u.vx) <= width*.5-.20) &
                (travel >= .22) & (travel <= length-.35) &
                (late_travel >= .22) & (late_travel <= length-.35) & (y>=17) &
                (t*hypot(u.vx,u.vy) <= 3.2))
    delay=DELAYS.get(name,.7)
    fx,fy=u.predicted(delay)
    return (x-fx)**2+(y-fy)**2 <= CARDS[name]['radius']**2


def viable(b,name):
    return [u for u in b.units if u.team=='enemy' and confirmed(u)
            and can_hit(name,u) and (name not in ROLL or reliable_ground(b, u))
            and not covered(b,u,name)]
