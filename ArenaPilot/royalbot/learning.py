"""Bounded local card preferences learned from completed, confirmed plays."""
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import sqlite3
import threading
import time

import cv2
import numpy as np

from .hand_profile import DEFAULT_PROFILE

DEFAULT_MEMORY = DEFAULT_PROFILE.with_name("learning.sqlite3")
HISTORY = 200
WINDOW = 6.0


def score_screen(img):
    """Find both ribbons, the confirmation button and the two crown rows."""
    h, w = img.shape[:2]
    if not 0.39 <= w / h <= 0.73:
        return None
    h = round(420 * h / w)
    screen = cv2.resize(img, (420, h))
    b, g, r = cv2.split(screen.astype(np.int16))
    red = (r > 105) & (r > g + 55) & (r > b + 28) & (b > g + 14)
    blue = (b > 116) & (b > r + 55) & (g > r + 25) & (b > g + 25)

    def ribbons(mask, inner=False):
        # Wide clan badges can obscure the outside pair of strips.
        left, right = (117, 276) if inner else (87, 308)
        sides = (mask[:, left:left+25].mean(1) > .65) & (mask[:, right:right+25].mean(1) > .65)
        spans = np.flatnonzero(np.diff(np.r_[False, sides, False])).reshape(-1, 2)
        return [int(end) for start, end in spans if 32 <= end - start <= 61
                and mask[start:end, 90:330].mean() > .56]

    pairs = [(top, bottom) for top in (ribbons(red) or ribbons(red, True)) for bottom in ribbons(blue)
             if 160 <= bottom - top <= 233 and top > 140 and bottom < h * .79]
    if len(pairs) != 1:
        return None
    top, bottom = pairs[0]
    button = blue[bottom + 56:, 173:247].mean(1) > .60
    if not np.any(np.convolve(button.astype(int), np.ones(24), 'valid') >= 21):
        return None
    gold = (r > 204) & (g > 96) & (g < 235) & (r > b + 68) & (g > b + 28)

    def crowns(end):
        scale = (bottom - top) / 187
        fills = [gold[end - round(112 * scale):end - round(64 * scale), x - 29:x + 29].mean()
                 for x in (126, 210, 294)]
        if any(.07 < v < .21 for v in fills):
            return None
        return sum(int(v >= .21) for v in fills)

    ours, theirs = crowns(bottom), crowns(top)
    if ours is None or theirs is None or ours == theirs:
        return None
    return ours, theirs


class Memory:
    """One transaction per finished game. Reading scores never hits disk in battle."""
    def __init__(self, path=DEFAULT_MEMORY):
        self.path = path
        self.lock = threading.RLock()
        self.enabled = True
        self.generation = 0
        self.weights = {}
        self.count = self.wins = self.plays = 0
        self.latest = None
        self.error = ""
        if self.path.exists():
            self._apply()

    def _apply(self, command=None):
        with self.lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
                    db.execute("PRAGMA foreign_keys=ON")
                    db.execute("CREATE TABLE IF NOT EXISTS games(id INTEGER PRIMARY KEY, ts INTEGER, "
                               "ours INTEGER, theirs INTEGER)")
                    db.execute("CREATE TABLE IF NOT EXISTS moves(game INTEGER REFERENCES games(id) "
                               "ON DELETE CASCADE, context TEXT, card TEXT, reward REAL)")
                    db.execute("CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, enabled INTEGER)")
                    if command:
                        command(db)
                    setting = db.execute("SELECT enabled FROM settings WHERE id=1").fetchone()
                    rows = db.execute("SELECT context,card,sum(r),count(*) FROM "
                                      "(SELECT game,context,card,avg(reward) r FROM moves "
                                      "GROUP BY game,context,card) GROUP BY context,card").fetchall()
                    weights = {(c, n): round(max(-.65, min(.65, .85 * total / (4 + count))), 4)
                               for c, n, total, count in rows}
                    count, wins = db.execute("SELECT count(*),count(CASE WHEN ours>theirs THEN 1 END) "
                                            "FROM games").fetchone()
                    plays = db.execute("SELECT count(*) FROM moves").fetchone()[0]
                    recent = db.execute("SELECT id,ts,ours,theirs FROM games ORDER BY id DESC LIMIT 1").fetchone()
                    latest = None
                    if recent:
                        changes = db.execute("SELECT context,card,avg(reward),count(*) FROM moves WHERE game=? "
                                             "GROUP BY context,card ORDER BY avg(reward)", (recent[0],)).fetchall()
                        latest = (*recent[1:], changes)
                self.enabled = not setting or bool(setting[0])
                self.weights, self.count, self.wins, self.plays = weights, count, wins, plays
                self.latest, self.error = latest, ""
                return True
            except (OSError, sqlite3.Error, ValueError, TypeError):
                self.error = "Не удалось прочитать или сохранить опыт. Проверьте файл learning.sqlite3."
                return False

    def change(self, action):
        def update(db):
            if action == "reset":
                db.execute("DELETE FROM games")
            elif action == "undo":
                db.execute("DELETE FROM games WHERE id=(SELECT max(id) FROM games)")
            elif action in ("on", "off"):
                db.execute("INSERT OR REPLACE INTO settings VALUES(1,?)", (int(action == "on"),))
            else:
                raise ValueError(action)
        with self.lock:
            success = self._apply(update)
            if success:
                self.generation += 1
            return success

    def save(self, generation, score, samples):
        def commit(db):
            game = db.execute("INSERT INTO games(ts,ours,theirs) VALUES(?,?,?)",
                              (int(time.time()), *score)).lastrowid
            db.executemany("INSERT INTO moves VALUES(?,?,?,?)", [(game, *row) for row in samples])
            db.execute("DELETE FROM games WHERE id NOT IN (SELECT id FROM games ORDER BY id DESC LIMIT ?)",
                       (HISTORY,))
        with self.lock:
            return bool(samples and self.enabled and self.generation == generation and self._apply(commit))

    def bonus(self, context, card):
        return self.weights.get((context, card), 0.0) if self.enabled and not self.error else 0.0


def situation(b, focus, threat):
    if focus and threat > .22:
        return "def:" + (focus.name if focus.observed and focus.hits >= 2 else "unknown")
    if any(u.team == "ally" and u.observed and u.hits >= 2 and u.y < 17 for u in b.units):
        return "push"
    return "full" if b.elixir >= 8 else "cycle"


def tower(b, i):
    hp = b.hp[i]
    if hp == 0:
        # Destruction is terminal, even when the evaluation window opens later.
        return 0
    age = b.elapsed - b.hp_last_seen[i]
    if (hp is not None and 0 <= hp <= 10000 and 0 <= age < .6
            and (b.hp_prev[i] == hp or (b.hp_prev[i] is None and age < .35))):
        return hp


@dataclass
class Play:
    context: str
    card: str
    at: float
    lane: int
    enemy: int | None
    own: int | None
    fast_attack: bool = False
    effect: float | None = None
    partial_effect: float | None = None

    def assess(self, b):
        enemy, own = tower(b, self.lane), tower(b, self.lane + 2)
        dealt = None if not self.enemy or enemy is None else self.enemy - enemy
        taken = None if not self.own or own is None else self.own - own
        if any(v is not None and not 0 <= v <= 2000 for v in (dealt, taken)):
            self.partial_effect = None
            return
        if dealt is None or taken is None:
            # Keep looking for a complete measurement until the window closes.
            if self.context.startswith("def:") and taken is not None:
                self.partial_effect = .5 * (.35 if taken == 0 else -min(1., taken / 550))
            elif self.fast_attack and dealt is not None:
                self.partial_effect = .5 * (-.32 if dealt == 0 else min(1., dealt / 550))
            return
        delta = (dealt - taken) / 550
        if self.context.startswith("def:") and taken == 0:
            delta += .35
        elif self.fast_attack and dealt == 0:
            delta -= .32
        self.effect = max(-1., min(1., delta))

    def reward(self, result):
        effect = self.effect if self.effect is not None else self.partial_effect
        return round(.18 * result + .82 * (effect or 0.), 4)


class Match:
    def __init__(self, memory):
        self.memory = memory
        self.clear()

    def clear(self):
        self.generation = self.memory.generation
        self.pending = None
        self.plays = []
        self.waiting = []
        self.next_check = -1
        self.score = None
        self.hits = 0
        self.last_good = None

    def sent(self, b, advice):
        if not self.memory.enabled:
            return
        a = advice.action
        lane = advice.defend_lane if advice.defend_lane is not None else int(a.col >= 9)
        fast_attack = (advice.defend_lane is None and
                       ((a.name == "hog-rider" and a.row <= 18) or
                        (a.name == "goblin-barrel" and a.row < 10)))
        self.pending = Play(advice.context, a.name, b.elapsed, lane, tower(b, lane), tower(b, lane + 2),
                            fast_attack)

    def observe(self, b, events, image, t):
        if self.memory.generation != self.generation:
            self.clear()
        if not self.memory.enabled:
            return
        if self.last_good is not None and t - self.last_good > 25:
            self.clear()
            return "Итог боя не распознан. Опыт не изменён"
        if b.valid:
            self.hits = 0
            self.last_good = t if self.plays or self.pending else None
            for event in events:
                if event.team != "ally":
                    continue
                if event.inferred:
                    # Do not attribute a mixed manual sequence to this agent.
                    for play in self.waiting:
                        play.partial_effect = None
                    self.waiting.clear()
                elif self.pending and self.pending.card == event.name:
                    self.plays.append(self.pending)
                    self.waiting.append(self.pending)
                    self.pending = None
            if b.clock_ok and not b.hud.get("clock_estimated"):
                for play in self.waiting[:]:
                    age = b.elapsed - play.at
                    if WINDOW <= age <= WINDOW + 1:
                        play.assess(b)
                    if play.effect is not None or age > WINDOW + 1:
                        self.waiting.remove(play)
            return
        if not self.plays or t < self.next_check:
            return
        self.next_check = t + .12
        score = score_screen(image)
        self.hits = self.hits + 1 if score and score == self.score else int(bool(score))
        self.score = score
        if self.hits < 3:
            return
        result = 1 if score[0] > score[1] else -1
        samples = [(p.context, p.card, p.reward(result)) for p in self.plays]
        measured = sum(p.effect is not None or p.partial_effect is not None for p in self.plays)
        saved = self.memory.save(self.generation, score, samples)
        self.clear()
        if saved:
            label = "Победа" if result > 0 else "Поражение"
            return f"{label} {score[0]}–{score[1]}  •  Учтено ходов {len(samples)}  •  По HP {measured}"
        return self.memory.error or "Опыт не изменён"
