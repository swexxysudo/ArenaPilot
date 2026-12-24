"""ONNX interface for Buttercup by B). All features come from the public screenshot."""

from __future__ import annotations
import json
import os
from pathlib import Path
import math
import numpy as np
import onnxruntime as ort

from .state import Battle, UNKNOWN
from .cards import card_name, unit_name
from .geometry import TOWERS

ROOT = Path(__file__).with_name("data")
DB = json.loads((ROOT / "policy.json").read_bytes())
VOCAB = {s: i for i, s in enumerate(DB["vocab"])}
STATS = DB["stats"]


def card_id(name):
    return VOCAB.get("card:" + card_name(name), 1)


def _entity(name, ally, x, y, hp, maximum, level, kind, flying):
    v = np.zeros(32, np.float32)
    v[0:6] = [
        x / 18,
        y / 32,
        1 if ally else -1,
        hp / maximum if maximum else 0,
        float(bool(maximum)),
        math.log1p(max(hp, 0)) / 12,
    ]
    v[7] = float(flying)
    v[16:19] = [level / 16, 1, kind / 3]
    v[26] = 1
    v[31] = 1
    return VOCAB.get("unit:" + name, 1), v, int(min(y, 31.99)) * 18 + int(min(x, 17.99))


def _cache_position(u):
    kind = STATS.get(unit_name(u.name, u.unit), (0, 11, 0))[2]
    x, y = u.predicted(0 if kind else .8)
    return int(x*2), int(y*2)


def entities(b):
    rows = []
    levels = []
    for team in (0, 1):
        peak = max(b.peaks[2 * team : 2 * team + 2])
        level = 11 + round(math.log(max(1, peak / 3052), 1.1))
        levels.append(min(16, max(1, level)))
    for i, (x, y) in enumerate(TOWERS):
        if b.hp[i] == 0:
            continue
        name = "PrincessTower" if i < 4 else "KingTower"
        ally = i in (2, 3, 5)
        level = levels[ally]
        top = max(b.peaks[i], round(STATS[name][0] * 1.1 ** (level - 11)))
        rows.append(_entity(name, ally, x, y, b.hp[i] or top, top, level, 2, False))
    for u in b.units:
        if u.hits < 2 and u.confidence < 0.51:
            continue
        name = unit_name(u.name, u.unit)
        if name == "unknown" and u.confidence < 0.35:
            continue
        hp0, ref, k, flying, *_ = STATS.get(name, (0, 11, 0, 0))
        ally = u.team == "ally"
        level = levels[ally]
        top = hp0 * 1.1 ** (level - ref)
        hp = top * (min(1.0, max(0.03, u.hp)) if u.hp is not None else 1.0)
        x, y = u.predicted(0 if k else 0.80)
        rows.append(_entity(name, ally, x, y, hp, top, level, k, flying))
    return dict(
        unit_id=np.array([r[0] for r in rows], np.int64),
        entities=np.stack([r[1] for r in rows]),
        cells=np.asarray([[r[2]] for r in rows], np.int64),
    )


def encode(b: Battle):
    """Match the training order, then restore physical slots after prediction."""
    data = entities(b)
    names = [c["name"] for c in b.hand[:4]]
    order = sorted(range(4), key=lambda j: card_name(names[j]))
    ordered = [names[j] for j in order]
    costs = [(b.hand[j]["cost"] or 0) / 10 for j in order]
    legal = [int(b.legal(j)) for j in order]
    deck = sorted(b.deck, key=card_name)[:8]
    deck += [UNKNOWN] * (8 - len(deck))
    n = b.hand[4]["name"]
    data.update(
        hand=np.array(list(map(card_id, ordered)), np.int64),
        deck=np.array(list(map(card_id, deck)), np.int64),
        forms=np.array([b.forms.get(c, 0) for c in deck], np.int64),
        next_id=np.array([card_id(n)], np.int64),
    )
    history = [e for e in b.history if b.elapsed - e.t > 0.1]
    ours = [e for e in history if e.team == "ally"]
    theirs = [e for e in history if e.team == "enemy"]

    def floats(row):
        return np.asarray([row], np.float32)

    for prefix, events in [("our", ours), ("their", theirs)]:
        data[prefix + "_mask"] = floats([bool(events)])
        data[prefix + "_plays"] = np.array([card_id(e.name) for e in events[-64:]] or [0], np.int64)
    our_t, our_xy, other = [], [], []
    for event in ours[-64:]:
        age = math.log1p(b.elapsed - event.t) / 8
        our_t.append([1, 0, age, 1])
        our_xy.append([1, 0, age, age, 0, 0, 0, 0, 1, 1])
    for event in theirs[-64:]:
        age = math.log1p(b.elapsed - event.t) / 8
        other.append([age, int(event.x is not None), (event.x or 0) / 18, (event.y or 0) / 32, 0, 1])
    data.update(
        our_times=np.asarray(our_t or [[0] * 4], np.float32),
        our_places=np.asarray(our_xy or [[0] * 10], np.float32),
        their_places=np.asarray(other or [[0] * 6], np.float32),
        history_info=floats([1, len(ours) > 64]),
        spatial_info=floats([0, 1, 0, 1, 0, 0, 0, 0, 1, 0.1, 0, len(ours) > 64]),
    )
    own = [
        b.elixir / 10,
        (b.hud.get("clock") or 0) / 300,
        b.elapsed / 300,
        (b.hud.get("multiplier") or 1) / 3,
        0,
    ]
    for cost, l in zip(costs, legal):
        own.extend([cost, cost > 0, l])
    evo = False
    for name in deck:
        required = DB["evo"].get(card_name(name), 0) if b.forms.get(name) == 1 else 0
        if required:
            num = sum(e.name == name for e in ours) % (required + 1)
            own.extend([num / 4, int(num == required), required / 4, 1])
            evo = True
        else:
            own.extend([0] * 4)
    ab = b.hud.get("ability", {})
    own.extend(
        [(ab.get("cost") or 0) / 10, ab.get("visible", False), 0, 0, 0, ab.get("ready", False)] + [0] * 12
    )
    out = [e.name for e in ours[-4:]]
    exact = len(b.deck) == 8 and len(set(out)) == 4 and set(out) == set(deck) - set(names) and n == out[0]
    own.append(exact)
    for c in deck:
        own.extend([(out.index(c) + 1) / 4 if exact and c in out else 0, exact])
    own.extend([1, 1, 1, 0, 0, evo, ab.get("visible", False)])
    lower = max(0.0, b.enemy - b.enemy_slack)
    certain = len(b.enemy_deck) == 8 and len(set(b.enemy_rotation)) == 4
    candidates = b.enemy_hand if certain else []
    data.update(
        own=floats(own),
        opponent=floats(
            [
                lower / 10,
                b.enemy / 10,
                b.enemy / 10,
                (b.enemy - lower) / 10,
                0,
                b.enemy_slack > 4,
                len(b.enemy_deck) / 8,
                len(b.enemy_deck) == 8,
                0,
                1,
            ]
        ),
        likely_hand=np.array([card_id(c) for c in candidates] or [0], np.int64),
        likely_next=np.array([card_id(b.enemy_rotation[0]) if certain else 0], np.int64),
        timing=floats(
            [b.elixir / 10, *costs, *legal, any(u.team == "enemy" and u.y >= 14.4 for u in b.units), 1]
        ),
    )
    return data, np.argsort(order)


def softmax(logits):
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


class Policy:
    def __init__(self):
        self._previous = None
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(5,max(1,(os.cpu_count() or 6)//2))
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.fast = os.getenv("ARENA_FP32") != "1"
        if self.fast:
            try:
                self.net = ort.InferenceSession(str(ROOT / "policy_int8.onnx"), options,
                                                providers=["CPUExecutionProvider"])
            except Exception:
                self.fast = False
        if not self.fast:
            self.net = ort.InferenceSession(str(ROOT / "policy.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def infer(self, b):
        # Only reuse raw logits for a few frames. All tactical masks, play
        # permissions and checks on the latest screenshot are always recomputed.
        ab = b.hud.get("ability", {})
        key = (
            b, tuple(b.deck), tuple(b.forms.items()), tuple(b.hp), tuple(b.peaks),
            tuple((c["name"], c["cost"], b.legal(i)) for i, c in enumerate(b.hand)),
            b.hud.get("clock"), b.hud.get("multiplier"), ab.get("cost"), ab.get("visible"), ab.get("ready"),
            round(b.elixir, 1), round(b.enemy, 1), round(b.enemy_slack, 1), b.enemy_slack > 4,
            tuple(b.enemy_deck), tuple(b.enemy_rotation), len(b.history),
            tuple(e for e in b.history[-4:] if b.elapsed - e.t > 0.1),
            # Ignore sub-tile jitter only in the short-lived cache key.
            tuple((u.name, u.unit, u.team, _cache_position(u), u.y >= 14.4, u.hp, u.hits >= 2,
                   u.confidence >= 0.51, u.confidence >= 0.35, u.observed) for u in b.units),
        )
        if self._previous is not None:
            at, prior, result = self._previous
            if (0 <= b.elapsed - at < 0.075 and key == prior and
                    (b.last_source is None or 0 <= b.last_source - self._source < 0.075)):
                return result
        data, order = encode(b)
        gate, cards, tiles = self.net.run(None, data)
        if not all(np.isfinite(v).all() for v in (gate, cards, tiles)):
            raise ValueError("Модель вернула некорректное предсказание.")
        result = float(softmax(gate[0, :2])[1]), cards[0, order], tiles[order].reshape(4, 32, 18)
        self._previous = b.elapsed, key, result
        self._source = b.last_source if b.last_source is not None else -1
        return result
