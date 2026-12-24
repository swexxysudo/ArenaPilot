"""Causal state estimates. Nothing here inspects emulator memory or the video's captions."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from .hand import COSTS
from .combat import airborne

UNKNOWN = "unknown"


@dataclass
class Unit:
    name: str
    team: str
    x: float
    y: float
    confidence: float
    unit: str = ""
    hp: float | None = None
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    last: float = 0.0
    votes: deque = field(default_factory=lambda: deque(maxlen=4))
    counted: bool = False
    badge: bool = False
    observed: bool = True
    hp_time: float | None = None
    hit_time: float = -999.
    hit_fraction: float = 0.
    low_since: float | None = None
    last_air: float = -999.
    motion_start: tuple[float, float, float] | None = None

    def identify(self, observation, deck):
        """Only report a class supported by current, recent observations of this track."""
        n, kind, score = observation.name, observation.unit, observation.confidence
        self.votes.append((n, score, observation.badge))
        self.name, self.unit = UNKNOWN, UNKNOWN
        if n == UNKNOWN or score < 0.39:
            return
        if self.team == "ally" and len(deck) == 8 and n not in deck:
            return
        matches = [(p, badge) for name, p, badge in self.votes if name == n]
        if len(matches) < 2 or self.votes[-2][0] not in (n, UNKNOWN):
            return
        # A visible level badge is independent support for the position.
        # Weak labels need at least three consistent observations.
        recent = matches[-3:]
        strong = self.votes[-2][0] == n and min(p for p, _ in matches[-2:]) >= 0.64
        stable = (len(recent) == 3 and sum(p for p, _ in recent) >= 1.5
                  and sum(hit for _, hit in recent) >= 2)
        if not (strong or stable):
            return
        if self.team == "ally" and n not in deck and not strong:
            return
        self.name, self.unit = n, kind

    def predicted(self, advance=0.8):
        return max(0.05, min(17.95, self.x + advance * self.vx)), max(
            0.05, min(31.95, self.y + advance * self.vy)
        )


@dataclass(frozen=True)
class Event:
    t: float
    team: str
    name: str
    x: float | None = None
    y: float | None = None
    inferred: bool = False
    dispatched_at: float | None = None


@dataclass(frozen=True)
class Action:
    slot: int
    name: str
    col: int
    row: int
    reason: str
    score: float = 0.0


def generated(a, b):
    """Standard 1v1 schedule. Integrate across rate transitions."""
    return sum(
        max(0.0, min(b, end) - max(a, start)) * k / 2.8
        for start, end, k in [(0, 120, 1), (120, 240, 2), (240, 310, 3)]
    )


class Battle:
    """One match from the lower player's perspective. Clock unit: in-game seconds."""

    def __init__(self):
        self.elapsed = 0.0
        self.last_source = None
        self.last_tick = -1.0
        self.last_tick_time = -1.0
        self.clock_ok = False
        self.overtime = False
        self.hand = []
        self.prev_names = [None] * 5
        self.repeats = [0] * 5
        self.seen = Counter()
        self.deck = []
        self.forms = {}
        self.slots = [None] * 4
        self.next = None
        self.elixir = None
        self.source = "unknown"
        self.enemy = 6.0
        self.enemy_slack = 0.0
        self.enemy_deck = []
        self.enemy_rotation = deque(maxlen=4)
        self.units = []
        self.hp = [None] * 6
        self.peaks = [0] * 6
        self.hp_prev = [None] * 6
        self.hp_since = [0.] * 6
        self.hp_last_seen = [-999.0] * 6
        self.history = []
        self.valid = False
        self.good = 0
        self.started = False
        self.misses = 0
        self.missing_since = None
        self.missing_deadline = None
        self.hud = {}
        self.last_cost = 0
        self.last_play = -999.0
        self.pending = None
        self.full_since = None
        self.frames = 0
        self.signal = ""
        self.locked = ""
        self.last_enemy = {}
        self.gaps = [0] * 4
        self.ring = None

    def observe_spell(self, ring):
        prev, self.ring = self.ring, ring
        if not self.valid or not prev or not ring:
            return
        x, y, _ = ring
        if y <= 16 or math.dist(prev[:2], ring[:2]) > 0.7:
            return
        if len(self.deck) < 8 or {"lumberjack", "rage"}.intersection(self.deck):
            return
        if "lumberjack" in self.enemy_deck:
            return
        if not any(t.team == "enemy" and math.hypot(x - t.x, y - t.y) < 4.5 for t in self.units):
            return
        self._enemy_play(Unit("rage", "enemy", x, y, 0.85))

    @property
    def enemy_hand(self):
        return [c for c in self.enemy_deck if c not in self.enemy_rotation][:4]

    def _time(self, t, speed):
        c = self.hud.get("clock")
        ot = bool(self.hud.get("overtime")) or self.overtime
        if self.elapsed >= 176 and c is not None and 100 <= c <= 120:
            ot = True
        dt = max(0.0, t - self.last_source) if self.last_source is not None else 0
        self.last_source = t
        old = self.elapsed
        self.clock_ok = False
        guess = old + min(dt * speed, 1.1)
        if c is not None and 0 <= c <= (120 if ot else 180):
            tick = (300 if ot else 180) - c
            if (
                self.last_tick < 0
                or (-1 <= tick - self.last_tick and abs(tick - guess) <= 3.2)
                or (dt > 1 and abs(tick - old - dt * speed) < 3)
            ):
                if self.last_tick != tick:
                    self.last_tick = tick
                    self.last_tick_time = t
                guess = min(tick + 0.99, max(tick, guess))
                self.overtime = ot
                self.clock_ok = t - self.last_tick_time < 1.75 and c > 0
        self.elapsed = min(300.0, max(old, guess)) if self.last_tick >= 0 else 0.0
        return old

    def _towers(self):
        kings = self.hud.get("king_hp", [None, None])
        rubble = self.hud.get("rubble")
        for i, v in enumerate(self.hud["hp"] + kings):
            old = self.hp[i]
            if old == 0:
                # A confirmed wreck remains a wreck, even under a troop label.
                continue
            if v == 0:
                v = None
            if (i < 4 and v is None and rubble and rubble[i] and kings[i//2]
                    and old is not None and old <= 1000):
                v = 0
            if v != self.hp_prev[i]:
                self.hp_since[i] = self.elapsed
            if v is not None and 0 <= v < 15000:
                # OCR occasionally drops a digit for several high-FPS frames.
                # Also require a sustained view of the wreck before freeing tiles.
                suspect = v == 0 or (old is not None and old - v > 1000)
                stable = v == self.hp_prev[i] or (old is not None and 0 <= old - v <= 240 and v >= 200)
                consistent = old is None or v <= old or self.elapsed - self.hp_last_seen[i] > 3
                if stable and consistent and (not suspect or self.elapsed - self.hp_since[i] >= .25):
                    self.hp[i] = v
                    self.peaks[i] = max(v, self.peaks[i])
                    self.hp_last_seen[i] = self.elapsed
            self.hp_prev[i] = v

    def _track(self, detections):
        now = self.elapsed
        free = [u for u in self.units if now - u.last <= 1.25]
        tracked = []
        for d in sorted(detections, key=lambda e: -e.confidence):
            if d.confidence < 0.26:
                continue

            def distance(u):
                if u.team != d.team:
                    return 100
                x, y = u.predicted(now - u.last)
                last_name = u.votes[-1][0] if u.votes else u.name
                return math.hypot(x - d.x, y - d.y) + (
                    0.68 if last_name not in (d.name, UNKNOWN) and d.name != UNKNOWN else 0.0
                )

            u = min(free, key=distance, default=None)
            if u and distance(u) < 1.45 + 1.65 * (now - u.last):
                free.remove(u)
                # Accumulate displacement over real time. Dividing a 16 ms
                # step by 130 ms previously lost most motion at high FPS.
                if not u.observed or now - u.last > .35:
                    u.motion_start = None
                    u.vx = u.vy = 0.
                    u.votes.clear()
                else:
                    at, x0, y0 = u.motion_start or (u.last, u.x, u.y)
                    dt = now - at
                    if dt >= .08:
                        weight = 1. if u.hits <= 2 else .6
                        for k, origin in (("x", x0), ("y", y0)):
                            velocity = max(-2.2, min(2.2, (getattr(d, k) - origin) / dt))
                            setattr(u, "v" + k, (1-weight)*getattr(u, "v" + k) + weight*velocity)
                        u.motion_start = None
                    else:
                        u.motion_start = at, x0, y0
                u.hits += 1
                u.x, u.y = d.x, d.y
                u.confidence = 0.55 * d.confidence + 0.45 * u.confidence
                if u.name != d.name or (u.unit and u.unit != d.unit) or now-u.last > .35:
                    u.hp, u.hp_time, u.hit_time = None, None, -999.
                    u.low_since = None
            else:
                u = Unit(UNKNOWN, d.team, d.x, d.y, d.confidence)
            if d.hp is not None:
                if d.hp > .20:
                    u.low_since = None
                elif u.low_since is None:
                    u.low_since = now
                if u.hp_time is not None and now-u.hp_time < .3 and u.hp is not None:
                    if u.hp - d.hp >= .07:
                        u.hit_time, u.hit_fraction = now, u.hp - d.hp
                    elif d.hp - u.hp >= .08:
                        u.hit_time = -999.
                u.hp, u.hp_time = d.hp, now
            elif u.hp_time is not None and now-u.hp_time > .22:
                u.hp, u.hp_time = None, None
                u.low_since = None
            u.observed = True
            u.last = now
            u.badge = d.badge
            if airborne(d):
                u.last_air = now
            u.identify(d, self.deck)
            # Spawn flashes can resemble costly units. An inferred deck may
            # itself be wrong, so allow strong contrary sightings.
            if (u.team == "enemy" and len(self.enemy_deck) == 8 and u.name not in self.enemy_deck
                    and COSTS.get(u.name, 0) >= 6 and u.confidence < .8):
                u.name = u.unit = UNKNOWN
            tracked.append(u)
            if (
                u.team == "enemy"
                and not u.counted
                and u.name != UNKNOWN
                and u.hits >= 2
                and u.confidence >= 0.46
            ):
                self._enemy_play(u)
        for u in free:
            if u.hits >= 2 and now - u.last < 0.53:
                u.observed = False
                u.name, u.unit = UNKNOWN, UNKNOWN
                u.votes.append((UNKNOWN, 0.0, False))
                tracked.append(u)
        self.units = tracked

    def _enemy_play(self, u):
        # A newly visible unit is only a hypothesis. Do not charge once per
        # member of a swarm or for split forms, spawns and rediscoveries.
        u.counted = True
        n = u.name
        if n not in COSTS or u.unit in (
            "golemite",
            "lava-pup",
            "brawler",
            "hog",
            "phoenix-egg",
            "elixir-golem-medium",
            "elixir-golem-small",
            "royal-guardian",
            "goblinstein-doctor",
        ):
            return
        if u.y > 16 and n not in ("miner", "goblin-drill", "rage"):
            return
        if self.elapsed - self.last_enemy.get(n, -100) < 10:
            return
        if n in ("skeletons", "spear-goblins", "fire-spirit", "barbarians") and any(
            t.team == "enemy"
            and t.name in ("witch", "tombstone", "goblin-hut", "furnace", "barbarian-hut", "battle-ram")
            and math.hypot(u.x - t.x, u.y - t.y) < 4
            for t in self.units
        ):
            return
        if len(self.enemy_deck) == 8 and n not in self.enemy_deck:
            return
        if n in self.enemy_rotation and self.elapsed - self.last_enemy.get(n, -100) < 15:
            return
        if self.enemy + 1.5 < COSTS[n] and u.confidence < 0.8:
            return
        if n not in self.enemy_deck:
            self.enemy_deck.append(n)
        self.enemy_rotation.append(n)
        self.last_enemy[n] = self.elapsed
        self.enemy = max(0.0, self.enemy - COSTS[n])
        self.enemy_slack = min(self.enemy, 8.0, self.enemy_slack + 0.45)
        self.history.append(Event(self.elapsed, "enemy", n, u.x, u.y, True))

    def sent(self, action):
        self.pending = (action, self.elapsed)
        self.signal = "Жду смены карты"

    def _cards(self):
        if self.pending and self.elapsed - self.pending[1] > 3.5:
            self.locked = "Ход не подтверждён. Автоигра остановлена."
            self.pending = None
        for i, card in enumerate(self.hand):
            name = card["name"]
            self.repeats[i] = self.repeats[i] + 1 if self.prev_names[i] == name else 1
            self.prev_names[i] = name
            if i < 4 and name == UNKNOWN:
                self.gaps[i] += 1
            if name == UNKNOWN or self.repeats[i] < 2 or card["confidence"] < 0.68:
                continue
            self.seen[name] += 1
            if name not in self.deck and len(self.deck) < 8:
                self.deck.append(name)
            if card.get("variant") in ("hero", "evolution"):
                self.forms[name] = 2 if card["variant"] == "hero" else 1
            if i == 4:
                self.next = name
                continue
            old = self.slots[i]
            if old and old != name and old in self.deck:
                # A draw replaces exactly one physical slot. Mere fading to
                # grey, drag previews and a predicted move are not plays.
                if self.pending and self.pending[0].slot == i and self.pending[0].name == old:
                    a, dispatched_at = self.pending
                    self.pending = None
                    event = Event(self.elapsed, "ally", old, a.col + 0.5, a.row + 0.5,
                                  dispatched_at=dispatched_at)
                    self.signal = "Ход подтверждён"
                else:
                    event = Event(self.elapsed, "ally", old, inferred=True)
                self.history.append(event)
                self.last_play = self.elapsed
                self.last_cost = COSTS.get(old, 0)
                if self.elixir is not None:
                    self.elixir = max(0.0, self.elixir - self.last_cost)
            self.slots[i] = name
            self.gaps[i] = 0

    def _mana(self):
        h = self.hud
        v, digit = h.get("elixir"), h.get("elixir_digit")
        self.source = "estimate"
        if v is not None:
            self.elixir = float(v)
            self.source = "bar"
        elif digit is not None:
            self.elixir = min(
                10.0, max(digit, min(digit + 0.93, self.elixir if self.elixir is not None else digit + 0.2))
            )
            self.source = "digit"
        elif self.elixir is None:
            self.elixir = min(10.0, 6.0 + generated(0, self.elapsed)) if self.elapsed < 12 else 0.0
        lower = max([c["cost"] for c in self.hand[:4] if c["playable"] and c["cost"]] or [0])
        upper = min(
            [c["cost"] - 0.05 for c in self.hand[:4] if c["playable"] is False and c["cost"]] or [10.0]
        )
        if self.source == "estimate" and lower <= upper:
            self.elixir = max(lower, min(upper, self.elixir))
        if self.elixir < 9.8:
            self.full_since = None
        elif self.full_since is None:
            self.full_since = self.elapsed

    def update(self, hud, hand, detections, t, speed=1.0):
        self.frames += 1
        self.hud, self.hand = hud, hand
        self.signal = ""
        self.valid = bool(
            hud.get("confidence", 0) >= 0.65
            and hud["clock"]
            and sum(c["name"] != UNKNOWN for c in hand[:4]) >= 2
        )
        if self.started and self.missing_deadline is not None and t >= self.missing_deadline:
            self.locked = self.signal = "Бой не подтверждён. Ввод отключён"
        if not self.valid:
            self.good = 0
            self.clock_ok = False
            self.misses += 1
            if self.missing_since is None:
                self.missing_since = t
                self.repeats = [0] * 5
                self.prev_names = [None] * 5
                self.hp_prev = [None] * 6
            if self.started and not self.locked:
                # Elapsed seconds, independent of how fast invalid frames
                # happen to be processed. No play is legal during this gap.
                visible = {"towers", "elixir_drop"}.issubset(hud.get("evidence", ()))
                self.signal = "Перепроверяю таймер" if visible and not hud["clock"] else "Проверяю экран боя"
                self.missing_deadline = self.missing_since + (4.0 if visible else 1.5)
                if t >= self.missing_deadline:
                    self.locked = self.signal = "Бой не подтверждён. Ввод отключён"
            elif self.locked:
                self.signal = self.locked
            return
        self.misses = 0
        self.missing_since = None
        self.missing_deadline = None
        self.good += 1
        if self.good >= 2:
            self.started = True
        old = self._time(t, speed)
        if self.frames == 1 and self.elapsed > 15:
            self.enemy_slack = 6.0
        delta = generated(old, self.elapsed)
        excess = max(0.0, self.enemy + delta - 10.0)
        self.enemy = min(10.0, self.enemy + delta)
        self.enemy_slack = min(9.0, max(0.0, self.enemy_slack - excess) + 0.04 * (self.elapsed - old))
        if self.elixir is not None:
            self.elixir = min(10.0, self.elixir + delta)
        self._towers()
        self._cards()
        self._mana()
        self._track(detections)

    def legal(self, slot):
        if not 0 <= slot < 4 or not self.valid or self.elixir is None:
            return False
        c = self.hand[slot]
        return bool(
            c["name"] in self.deck
            and c["cost"]
            and c["cost"] <= self.elixir + 0.04
            and c["playable"] is True
            and self.repeats[slot] >= 2
            and c["confidence"] >= 0.69
        )
