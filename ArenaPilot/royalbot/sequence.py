"""Learned play, lane and depth preferences from the visible hand and history."""
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np


@lru_cache(maxsize=2)
def _load(filename):
    with np.load(Path(__file__).with_name("data") / filename, allow_pickle=False) as archive:
        values = {k:archive[k] for k in archive.files}
    return values, {n:i for i,n in enumerate(values["names"].tolist())}


class LegacySequence:
    def __init__(self):
        self.params, self.ids = _load("sequence.npz")
        self.metrics = json.loads(self.params["metrics"].item())
        self.cached = None

    def predict(self, ids, ages, elapsed):
        p = self.params
        x = np.empty(104, np.float32)
        x[:96] = p["emb.weight"][ids].ravel()
        x[96:102] = [math.log1p(min(20., max(0., t))) / 3.05 for t in ages]
        x[102:] = elapsed / 300, float(elapsed >= 120)
        for layer in ("a", "b"):
            x = np.maximum(0., p[layer+".weight"] @ x + p[layer+".bias"])
        scores = p["card.weight"] @ x + p["card.bias"]
        depths = (p["depth.weight"] @ x + p["depth.bias"]).reshape(-1, 4)
        return scores, depths

class SequencePrior:
    def __init__(self, filename="sequence19.npz"):
        self.params, self.ids = _load(filename)
        self.metrics = json.loads(self.params["metrics"].item())
        self.cached = None

    def predict(self, ids, ages, elapsed, hand, xs, ys, mana=None):
        p = self.params
        x = np.zeros(p["a.weight"].shape[1], np.float32)
        x[:192] = p["emb.weight"][ids].ravel()
        x[192:208] = p["emb.weight"][hand].sum(0) / max(1, sum(i != 0 for i in hand))
        x[208:220] = [math.log1p(min(40., max(0., math.floor(t*2+.5)/2))) / 3.72 for t in ages]
        x[220:222] = math.floor(elapsed/2) / 150, float(elapsed >= 120)
        for j,(cx,cy) in enumerate(zip(xs,ys)):
            if j>=8 or (j>=4 and len(x)==234):
                break
            if cx is not None and cy is not None:
                pos = (222 if j<4 else 234) + j%4
                x[pos] = (min(17, max(0, int(cx))) - 8.5) / 9
                x[pos+4] = (min(31, max(0, int(cy))) - 15.5) / 16
                x[pos+8] = 1.
        if len(x)>=256 and mana is not None and 0 <= mana <= 10:
            x[246:248] = mana/10,1.
            x[248:256] = [max(0.,min(1.,(mana-i)*2+.5)) for i in range(2,10)]
        if len(x)==384:
            for j,k in enumerate((0,1,6,7)):
                emb=x[k*16:k*16+16]
                start=256+16*j
                x[start:start+16]=emb*max(-1.,min(1.,x[222+j]*1.5))
                fade=math.floor(max(0.,ages[k])*2+.5)/16
                x[start+64:start+80]=emb*max(0.,1.-fade)
        def affine(key, vec):
            return np.einsum("ij,j->i",p[key+".weight"],vec) + p[key+".bias"]
        for layer in ("a","b","c"):
            x = np.maximum(0.,affine(layer,x))
        return affine("card",x),affine("depth",x).reshape(-1,4),affine("lane",x).reshape(-1,3)

    def infer(self, b):
        if not b.history or not any(e.team == "enemy" for e in b.history[-12:]):
            return {}
        hand = tuple(c["name"] for c in b.hand[:4])
        mana = b.elixir if b.source in ("bar","digit") else None
        key = (b, len(b.history), b.history[-1], hand, b.elapsed >= 120, mana)
        if self.cached:
            old, at, result = self.cached
            if key == old and 0 <= b.elapsed - at < .10:
                return result
        ids, ages, xs, ys = [], [], [], []
        for team in ("ally", "enemy"):
            n = 0
            for event in reversed(b.history):
                if event.team != team:
                    continue
                ids.append(self.ids.get(event.name, 0))
                ages.append(b.elapsed - event.t)
                if n < 4:
                    xs.append(event.x)
                    ys.append(event.y)
                n += 1
                if n == 6:
                    break
            ids.extend([0]*(6-n))
            ages.extend([40.]*(6-n))
            xs.extend([None]*max(0,4-n))
            ys.extend([None]*max(0,4-n))
        cards = {name:self.ids[name] for name in hand if self.ids.get(name, 0)}
        result = {}
        if len(cards) >= 2:
            order = (0,1,4,5,2,3,6,7)
            scores, depths, lanes = self.predict(ids,ages,b.elapsed,sorted(cards.values()),
                                                [xs[i] for i in order],[ys[i] for i in order],mana)
            center = sum(float(scores[i]) for i in cards.values()) / len(cards)
            for name, i in cards.items():
                adjustment = max(-.75, min(.75, (float(scores[i]) - center) * .40))
                # Relative to the best zone, only small corrections to the raw
                # heatmap. No inference of a legal target from this model.
                z = np.maximum(-.40, (depths[i] - depths[i].max()) * .16)
                lane = np.maximum(-.20, (lanes[i] - lanes[i].max()) * .11)
                rows = np.repeat(z, [16,3,6,7]).reshape(32,1)
                result[name] = (adjustment, rows + np.repeat(lane, [7,4,7]))
        self.cached = key, b.elapsed, result
        return result
