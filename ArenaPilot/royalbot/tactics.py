"""Neural action scores constrained by observed resources and board geometry."""

from dataclasses import dataclass
from functools import lru_cache

import math
import json
from pathlib import Path
import numpy as np
from .geometry import TOWERS
from .learning import situation
from .sequence import SequencePrior
from .field import FieldPrior
from .scouting import relative_tiles, forecast
from .state import Action, Battle
from .combat import CARDS, DIRECT, GROUND, ROLL, UNITS, aim_points, viable, visible, confirmed, covered, stats, roll_contact
from .policy import Policy, softmax, card_id


SPELLS = set(
    "arrows lightning fireball rage freeze rocket poison zap giant-snowball earthquake goblin-curse tornado vines void clone".split()
)
ANYWHERE = SPELLS | {"goblin-barrel", "graveyard", "miner", "goblin-drill"}
BUILDINGS = set(
    "tesla tombstone goblin-hut barbarian-hut cannon inferno-tower bomb-tower goblin-cage mortar x-bow elixir-collector".split()
)
AIR = set(
    "baby-dragon skeleton-dragons electro-dragon inferno-dragon balloon bats minions minion-horde phoenix flying-machine lava-hound mega-minion skeleton-barrel".split()
)
AIR_DEF = {slug for slug,card in CARDS.items() if card['kind']!='spell' and
           any(UNITS[n]['air'] and not UNITS[n]['buildings'] and UNITS[n].get('damage')
               for n in card['units'][:1])} | {'goblin-gang','rascals','royal-delivery','goblin-hut'}
WINS = set(
    "balloon battle-ram royal-hogs hog-rider ram-rider giant golem lava-hound elixir-golem royal-giant goblin-giant electro-giant wall-breakers skeleton-barrel graveyard goblin-barrel goblin-drill".split()
)
AIR_ANSWERS = AIR_DEF | (DIRECT - GROUND)
DEFENSIVE_BUILDINGS = BUILDINGS - {"elixir-collector", "mortar", "x-bow"}
# Deliberately conservative estimates for the final hit on a weak tower.
FINISH = {
    "fireball": 145,
    "poison": 136,
    "zap": 39,
    "rocket": 307,
    "lightning": 228,
    "arrows": 64,
    "giant-snowball": 36,
    "earthquake": 125,
}
RADIUS = {
    "rocket": 2,
    "poison": 3.5,
    "arrows": 4,
    "zap": 2.5,
    "tornado": 5.5,
    "lightning": 3.5,
    "graveyard": 4,
    "earthquake": 3.5,
    "freeze": 3,
    "rage": 3,
}
RADIUS.update({k:c['radius'] for k,c in CARDS.items() if c['radius']})
AIR.add("minion-giant")
PRIMARY = {name: UNITS[c["units"][0]] for name, c in CARDS.items()
           if c["kind"] == "troop" and c["units"]}
BUILDING_ONLY = {name for name, unit in PRIMARY.items() if unit["buildings"]}
RANGED = {name: unit["reach"] for name, unit in PRIMARY.items()
          if (unit["reach"] or 0) >= 4 and not unit["buildings"] and name != "hunter"}
Y, X = np.mgrid[0.5:32:1, 0.5:18:1]
REPLIES = json.loads((Path(__file__).with_name("data") / "replies.json").read_bytes())["lift"]
HOG_CYCLE = set("hog-rider musketeer cannon ice-spirit skeletons ice-golem fireball the-log".split())
HEAVY = {"golem", "lava-hound", "electro-giant", "pekka", "mega-knight"}
SUPPORT = set("musketeer wizard electro-wizard magic-archer witch mother-witch flying-machine "
              "archer-queen little-prince firecracker hunter zappies".split())


def _reply(b):
    if not b.history:
        return {}
    e = b.history[-1]
    if e.team != "enemy" or not 0.25 <= b.elapsed - e.t <= 5:
        return {}
    return REPLIES.get(e.name, {})


def _hog_lane(b, threat):
    # Punish a recent committed tank only with a confirmed track. Keep at
    # least a Cannon in reserve, or a Musketeer against a flying tank.
    if (threat > 0 or not b.history or "hog-rider" not in b.deck
            or len(HOG_CYCLE.intersection(b.deck)) < 5):
        return
    e = b.history[-1]
    if (e.team != "enemy" or e.name not in HEAVY or e.y is None or e.y > 8
            or e.x is None or abs(e.x - 9) < 1.5 or not 0 <= b.elapsed - e.t <= 3.5
            or b.elixir < (8 if e.name in AIR else 7)):
        return
    lane = int(e.x < 9)
    if b.hp[lane] == 0 or any(u.team == "enemy" and u.name in BUILDINGS for u in b.units):
        return
    if any(u.team == "enemy" and u.observed and u.name == e.name and u.hits >= 3
           and u.confidence >= 0.60 and u.y < 10 and (u.x < 9) == (e.x < 9) for u in b.units):
        return lane


def dist(x, y):
    return np.hypot(X - x, Y - y)


@lru_cache(maxsize=256)
def _base_tiles(name, standing):
    # The origin is at the opponent's top-left. Never deploy into the river
    # or open a speculative forward pocket on a missing tower reading.
    ok = np.ones_like(X, dtype=bool)
    if name in ANYWHERE:
        ok &= (Y >= 1) & (Y < 31)
        if name in SPELLS | {"graveyard"}:
            ok &= dist(9, 3) > RADIUS.get(name, 2.5) + 1.85
        elif name != "miner":
            ok &= dist(9, 3) > 3
        if name in ("miner", "goblin-drill"):
            for i, (x, y) in enumerate(TOWERS):
                if standing[i]:
                    ok &= (abs(X - x) >= (2 if i >= 4 else 1.5)) | (abs(Y - y) >= (2 if i >= 4 else 1.5))
        return ok
    building = name in BUILDINGS
    ok &= (Y >= (18 if building else 17)) & ((Y < 31) | ((X >= 6) & (X < 12)))
    if building:
        ok &= (X > 1) & (X < 17) & (Y < 30)
    for i in (2, 3, 5):
        if not standing[i]:
            continue
        x, y = TOWERS[i]
        rad = (2 if i == 5 else 1.5) + int(building)
        ok &= (abs(X - x) >= rad) | (abs(Y - y) >= rad)
    return ok


def legal_tiles(name, b):
    # Callers narrow this mask in place for each fresh frame.
    ok = _base_tiles(name, tuple(h != 0 for h in b.hp)).copy()
    if name in ANYWHERE:
        return ok
    building = name in BUILDINGS
    for u in b.units:
        if u.name in BUILDINGS and u.team == "ally":
            ok &= dist(u.x, u.y) > (2.8 if building else 1.3)
        if name in RANGED and u.team == "enemy" and visible(u) and u.y >= 11:
            enemy = stats(u)
            if enemy.get("buildings") or (enemy.get("reach") or 0) > 2:
                continue
            if PRIMARY[name]["flying"] and enemy and not enemy.get("air"):
                continue
            # Keep shooters clear of both the current position and the
            # predicted melee contact at deployment, even for extreme logits.
            safe = min(4., RANGED[name] * .68)
            ok &= (dist(u.x, u.y) >= safe) & (dist(*u.predicted(1.1)) >= safe)
    return ok


@dataclass
class Advice:
    reason: str
    action: Action | None = None
    gate: float = 0.0
    weights: tuple = (0.0, 0.0, 0.0, 0.0)
    heat: np.ndarray | None = None
    proposal: Action | None = None
    context: str = ""
    defend_lane: int | None = None
    learned: float = 0.0
    sequence: float = 0.0


def _danger(u, towers):
    if not visible(u) or u.team != "enemy" or u.y < 12 or (u.hits < 2 and u.confidence < 0.45):
        return 0.0
    fx, fy = u.predicted(1.)
    near = min(min(math.hypot(u.x - x, u.y - y), math.hypot(fx - x, fy - y)) for x, y in towers)
    return (
        max(0.06, (11 - near) / 9) * (1.45 if u.name in WINS else 1.0) * (1 if u.name != "unknown" else 0.78)
    )


def _answers_air(name, focus):
    # A ground-only defence can lure a Balloon before it reaches the tower.
    return name in AIR_ANSWERS or (name in DEFENSIVE_BUILDINGS
                                  and stats(focus).get("buildings") and focus.predicted()[1] < 24.5)


def _recheck_cannon(b, danger):
    # A low bar on an unidentified troop cannot prove a kill. Wait at most
    # half a second, only for a lone, slow target already in tower range.
    if len(danger) != 1:
        return False
    u = danger[0]
    if (u.name != "unknown" or u.hits < 3 or u.hp is None or u.hp > .20
            or u.low_since is None or not 0 <= b.elapsed - u.low_since < .5
            or u.hp_time != b.elapsed or math.hypot(u.vx, u.vy) > .65):
        return False
    i = 2 if u.x < 9 else 3
    x, y = TOWERS[i]
    return bool(b.hp[i] and b.elapsed - b.hp_last_seen[i] < .4
                and 5 <= math.hypot(x - u.x, y - u.y) <= 7.1)


def finishable(b, name, i):
    if name not in FINISH or not b.hp[i] or b.hp[i]>FINISH[name]:
        return False
    if name == "poison" and not b.overtime and (b.hud.get("clock") or 0) < 2:
        return False
    if not (0 <= b.elapsed - b.hp_last_seen[i] < .8 and b.hp_prev[i] == b.hp[i]):
        return False
    for event in reversed(b.history[-8:]):
        if (event.team=="ally" and not event.inferred and event.name in FINISH
                and 0 <= b.elapsed-event.t < (2. if event.name == "rocket" else 1.25)
                and (event.x,event.y)==TOWERS[i] and FINISH[event.name]>=b.hp[i]):
            return False
    return True


def spell_allowed(b,a):
    if a.name not in DIRECT:
        return True
    x,y=a.col+.5,a.row+.5
    if any((x,y)==TOWERS[i] and finishable(b,a.name,i) for i in (0,1)):
        return True
    for u in viable(b, a.name):
        if not aim_points(a.name, u, x, y):
            continue
        if a.name in ROLL and covered(b, u, a.name, roll_contact(a.name, u, y)):
            continue
        return True
    return False


def _values(b, name, logits, focus, threat, weak, punish=None):
    ok = legal_tiles(name, b)
    if not ok.any():
        return
    tx, ty = TOWERS[weak]
    bonus = 0.0
    tactical = np.zeros_like(X)
    reason = "Выбор модели по состоянию поля"
    # Check tower damage only with a fresh, stable read. Ignore an empty HP box.
    if name in FINISH:
        for i in (0, 1):
            hp = b.hp[i]
            if finishable(b,name,i):
                xx, yy = TOWERS[i]
                tactical -= 12 * dist(xx, yy)
                return 100.0, tactical, ok, f"Добивание башни с {hp} HP"
    targets = (viable(b,name) if name in DIRECT else
               [u for u in b.units if u.team == "enemy" and visible(u) and (u.hits >= 2 or u.confidence >= 0.47)])
    friends = [u for u in b.units if u.team == "ally" and confirmed(u) and u.name not in BUILDINGS]
    if name in DIRECT and not targets:
        return
    if name in DIRECT and threat > .22 and focus and confirmed(focus):
        # A swarm across the arena must not divert a spell from an urgent defence.
        if any(u is focus for u in targets):
            if threat > .5:
                ok &= aim_points(name, focus, X, Y)
        else:
            targets = [u for u in targets if u.y >= 15 and (u.x < 9) == (focus.x < 9)]
            if not targets:
                return
    if name in ROLL or name == "royal-delivery":
        zones = np.zeros_like(X)
        for u in targets:
            hit = aim_points(name,u,X,Y)
            zones += hit
            if name in ROLL:
                eta = roll_contact(name, u, Y)
                miss = abs(X - u.x - eta*u.vx)
                tactical -= hit * (.65 * eta + .45 * miss)
        ok &= zones > 0
        if not ok.any():
            return
        tactical += zones*1.7
        if zones[ok].max()>=2:
            bonus+=1.
        reason = "Перехватить живую цель"
    if name == "hog-rider" and punish is not None:
        bridge = TOWERS[punish][0]
        ok &= (abs(X - bridge) <= 1) & (Y == 17.5)
        if not ok.any():
            return
        return 4.0, logits - dist(bridge, 17.5), ok, "Хог по другой линии после дорогого танка"
    if name == "cannon" and not focus:
        return
    if focus and name in BUILDING_ONLY:
        # A building seeker cannot fight a troop. Ice Golem can draw melee
        # units sideways, but only when they can retarget and we have cover.
        if name == "ice-golem":
            foe = stats(focus)
            fx, fy = focus.predicted(1.)
            if (not confirmed(focus) or foe["buildings"] or not foe["ground"] or foe["flying"]
                    or not 0 < (foe["reach"] or 0) <= 2 or not 15 <= fy <= 23
                    or abs(fx - 9) < 2):
                return
            tower = 2 if fx < 9 else 3
            if not b.hp[tower] and not any(stats(u).get("damage") and not stats(u).get("buildings")
                                            and math.hypot(u.x-fx, u.y-fy) <= 6 for u in friends):
                return
            inward = (X - fx) * (1 if fx < 9 else -1)
            ok &= (inward >= 2.5) & (inward <= 4.5) & (abs(Y - fy) <= 2.5)
            ok &= (dist(fx, fy) <= 4.6) & (dist(focus.x, focus.y) >= 2.5)
            if not ok.any():
                return
            pull = min(9.5, fx + 3.5) if fx < 9 else max(8.5, fx - 3.5)
            return -.5, -dist(pull, max(17.5, fy + .5)), ok, "Увести бойца к центру Ледяным големом"
        if threat > .22 and not stats(focus).get("building"):
            return
    if focus and threat > 0.22:
        fx, fy = focus.predicted()
        foe = stats(focus)
        air = foe.get("flying", focus.name in AIR)
        if air and (name in PRIMARY or name in BUILDINGS) and not _answers_air(name, focus):
            return
        if name in WINS and name != "royal-giant":
            bonus -= min(5, 2 + threat * 2)
        elif name in DEFENSIVE_BUILDINGS and fy < 24.5:
            pull = 8.5 if fx < 9 else 9.5
            tactical -= np.minimum(4, 0.48 * dist(pull, 21.5))
            if foe.get("buildings") and fy < 23:
                ok &= dist(pull, 21.5) <= 1.6
            bonus += 2.6 if foe.get("buildings") else 0.45
            reason = "Стянуть атаку к центру"
        elif name not in ANYWHERE and name not in BUILDINGS:
            can_air = name in AIR_DEF
            if air and not can_air:
                bonus -= 5
            else:
                bonus += 1.0 + min(1.7, threat)
                if air:
                    bonus += 1.0
                    if name == "musketeer" and focus.name in {"balloon", "lava-hound"}:
                        bonus += 1.8
                if name in ROLL:
                    tactical -= np.minimum(6, abs(X - fx) + 0.6 * abs(Y - max(17.5, fy + 2.5)))
                    if fy > 26:
                        bonus -= 3
                else:
                    ranged = name in RANGED
                    if ranged and 16 <= fy <= 29:
                        ok &= dist(fx, fy) <= RANGED[name]
                    def_x = fx + (2.6 if fx < 9 else -2.6) if ranged else fx
                    def_y = fy + (3.0 if ranged else 0.7)
                    tactical -= np.minimum(4, 0.42 * dist(def_x, min(28, def_y)))
                if threat > 0.46:
                    ok &= (abs(X - fx) < 6.8) & (Y < min(30.0, fy + 7.5)) & (Y >= max(17.0, fy - 6))
                reason = "Прикрыть левую линию" if fx < 9 else "Прикрыть правую линию"
    if name in SPELLS:
        if name in {"rage", "clone", "freeze"}:
            push = [u for u in friends if u.y < 15]
            if not push:
                return
            for u in push:
                tactical += 2 * (dist(u.x, u.y) <= RADIUS.get(name, 3))
            ok &= tactical > 0
            reason = "Поддержать своих у башни"
        else:
            radius = RADIUS.get(name, 2.5)
            count = np.zeros_like(X)
            for u in targets:
                zone = aim_points(name,u,X,Y)
                count += zone
                tactical += zone * (2.5 if u.name in BUILDINGS or u.name in WINS else 1.65)
            near_tower = dist(tx, ty) <= radius + 1
            tactical += near_tower * 1.6
            combo = np.zeros_like(ok)
            if name == "fireball" and threat < 0.22:
                # Value on either princess tower. Never aim at the king.
                for i, (xx, yy) in enumerate(TOWERS[:2]):
                    if b.hp[i] == 0:
                        continue
                    for u in targets:
                        if u.name in SUPPORT and u.observed and u.hits >= 3:
                            combo |= (dist(xx, yy) <= radius + 0.8) & aim_points(name,u,X,Y)
                combo &= ok
                if combo.any():
                    ok &= combo
                    bonus += 2.0
                elif count.max() < 2:
                    return
            # A Graveyard push is a bonus, never permission to hit empty tiles.
            grave = any(
                e.team == "ally" and e.name == "graveyard" and b.elapsed - e.t < 7 for e in b.history[-8:]
            )
            if name == "poison" and grave:
                tactical += near_tower * 3
            ok &= count > 0
            if name == "tornado":
                tactical -= dist(9, 19) * 0.36
            if not ok.any():
                return
            best_count = count[ok].max()
            if best_count >= 2:
                bonus += 1.3
            if not grave and best_count < 2 and name in ("lightning", "rocket"):
                bonus -= 2.2
            reason = "Накрыть группу бойцов" if best_count >= 2 else "Заклинание по цели"
            if combo.any():
                reason = "Огненный шар по поддержке и башне"
    elif name in ("graveyard", "miner", "goblin-barrel", "goblin-drill"):
        push = [u for u in friends if u.y <= 17 and (u.x < 9) == (weak == 0)]
        if name == "graveyard":
            if not push and (b.elixir < 9.5 or threat > 0.22):
                return
            bonus += 2.0 if push else -2.5
            tactical -= np.minimum(7, 1.3 * dist(tx + (-1 if weak == 0 else 1), ty + 0.7))
        else:
            tactical -= np.minimum(4, 0.8 * dist(tx, ty))
        reason = "Поддержать контратаку" if push else "Давление на слабую башню"
    elif name in WINS and threat < 0.22:
        tactical += 1.4 * ((X < 9) == (weak == 0))
        reason = "Атака по слабой линии"
        if name == "hog-rider":
            if any(u.name in BUILDINGS for u in targets):
                bonus -= 2.5
            elif any(n in BUILDINGS and 0 <= b.elapsed - b.last_enemy.get(n, -100) <= 35
                     for n in list(b.enemy_rotation)[-3:]) and b.elixir >= 7:
                bonus += 0.8
                reason = "Хог после недавнего здания соперника"
    elif threat < 0.22:
        if name in ("the-log", "barbarian-barrel", "royal-delivery") and not targets:
            bonus -= 3.0
        if name in BUILDINGS:
            reason = "Подготовить защиту"
        elif b.elixir > 8:
            reason = "Начать атаку с запасом на защиту"
    if (
        threat < 0.18
        and b.elixir - b.hand[next(i for i, c in enumerate(b.hand) if c["name"] == name)]["cost"] < 2
        and not b.overtime
    ):
        bonus -= 1.1
    if not ok.any():
        return
    return bonus, logits.astype(float) + tactical, ok, reason


class Planner:
    def __init__(self, policy=None, memory=None):
        self.model = policy or Policy()
        self.memory = memory
        self.sequence = SequencePrior()
        self.field = FieldPrior()

    def decide(self, b: Battle):
        if b.locked:
            return Advice(b.locked)
        if not b.valid:
            return Advice("Ожидание экрана боя")
        if not b.clock_ok or b.good < 2 or b.elapsed < 2:
            return Advice("Проверяю таймер и руку")
        if b.pending:
            return Advice("Жду подтверждения хода")
        if b.elapsed - b.last_play < 0.20:
            return Advice("Карта меняется")
        allowed = [i for i in range(4) if b.legal(i) and card_id(b.hand[i]["name"]) > 1]
        if not allowed:
            return Advice("Коплю эликсир или жду доступную карту")
        gate, card_scores, tiles = self.model.infer(b)
        towers = [TOWERS[i] for i in (2, 3) if b.hp[i] != 0] + [TOWERS[5]]
        threats = []
        for u in b.units:
            score = _danger(u, towers)
            if score and not (confirmed(u) and covered(b, u, "cannon")):
                threats.append((score, u))
        threats.sort(key=lambda pair: pair[0], reverse=True)
        danger = [u for _, u in threats]
        focus = danger[0] if danger else None
        if (focus and stats(focus).get("flying")
                and not any(_answers_air(b.hand[i]["name"], focus) for i in allowed)):
            # With no usable air response, defend the next real ground threat.
            focus = next((u for score, u in threats if score > .22 and confirmed(u)
                          and not stats(u)["flying"]), focus)
        threat = sum(score for score, _ in threats[:4])
        counters = self.field.counters(danger) if threat>.22 else None
        context = situation(b, focus, threat)
        lane = int(focus.x >= 9) if context.startswith("def:") else None
        corrections = [0.0] * 4
        # A previous enemy play may have happened behind the king while
        # another unit is already hitting our tower. Only use history for
        # defence if its latest enemy action actually matches the threat.
        recent = next((e for e in reversed(b.history) if e.team == "enemy"), None)
        relevant = (lane is None or
                    (recent and recent.name == focus.name and focus.observed and
                     b.elapsed - recent.t <= 8 and
                     (recent.x is None or (recent.x >= 9) == bool(lane))))
        reply = _reply(b) if relevant else {}
        priors = self.sequence.infer(b) if relevant else {}
        guess = forecast(tuple(b.enemy_deck)) if threat < .18 and b.elixir < 8 else None
        adjustments = [0.0] * 4
        punish = _hog_lane(b, threat)
        lanes = self.field.infer(b,[b.hand[i]["name"] for i in allowed]) if punish is None else {}
        weak = min((0, 1), key=lambda i: (b.hp[i] == 0, b.hp[i] or 99999))
        if b.hp[0] == b.hp[1]:
            weak = 0 if sum(1 if u.x < 9 else -1 for u in b.units if u.team == "ally") > 0 else 1
        moves = {}
        score = np.full(4, -1e6)
        for i in allowed:
            name = b.hand[i]["name"]
            v = _values(b, name, tiles[i], focus, threat, weak, punish)
            if v is None:
                continue
            extra, values, ok, reason = v
            if name in lanes and extra < 65:
                values = values + lanes[name]
            if name in priors and extra < 65:
                adjustments[i], depth = priors[name]
                if name not in ANYWHERE and punish is None:
                    values = values + depth
                    placement = relative_tiles(b, name)
                    if placement is not None:
                        values += placement * (.35 / 255)
            # A forecast never creates a target or authorizes a play. Prefer
            # retaining a response when cycling, without vetoing an active defence.
            if extra < 65 and punish is None and not threat:
                if ((guess in {"balloon", "lava-hound"} and name == "musketeer")
                        or (guess == "goblin-barrel" and name == "the-log")
                        or (guess in {"hog-rider","royal-hogs"} and name == "cannon")):
                    extra -= .30
            values = np.where(ok, values, -1e6)
            row, col = np.unravel_index(values.argmax(), values.shape)
            if name in ROLL and not spell_allowed(b, Action(i, name, int(col), int(row), reason)):
                continue
            if self.memory is not None and extra < 65:
                corrections[i] = self.memory.bonus(context, name)
            weight = .5 if name in priors else 1.
            if counters is not None and extra<65:
                extra += float(counters[self.field.ids.get(name,0)])
                weight *= .35
            score[i] = (float(card_scores[i]) + extra + weight * reply.get(name, 0.0)
                        + corrections[i] + adjustments[i])
            moves[i] = (Action(i, name, int(col), int(row), reason, float(score[i])), values)
        if not moves:
            if any(b.hand[i]["name"] in DIRECT for i in allowed):
                return Advice("Берегу заклинание · нет цели или хватает защиты", gate=gate)
            return Advice("Пока нет подходящей цели", gate=gate)
        best = int(score.argmax())
        a, values = moves[best]
        if a.name == "cannon" and _recheck_cannon(b, danger):
            return Advice("Перепроверяю цель у башни", gate=gate)
        weights = tuple(float(w) for w in softmax(score))
        heat = np.exp(np.clip((values - values.max()) / 1.6, -40, 0))
        play = (
            gate >= 0.139
            or (a.name == "hog-rider" and punish is not None)
            or threat > 0.50
            or score[best] > 65
            or (b.full_since is not None and b.elapsed - b.full_since >= 1.8)
        )
        if play:
            return Advice(a.reason, a, gate, weights, heat, a, context, lane, corrections[best], adjustments[best])
        return Advice(
            "Коплю эликсир" if b.elixir < 8 else "Жду момента для хода", None, gate, weights, heat, a,
            context, lane, corrections[best], adjustments[best]
        )
