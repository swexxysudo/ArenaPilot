"""Lightweight conditional placement maps and explicitly hypothetical deck suggestions."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).with_name('data')


@lru_cache(maxsize=1)
def _deck_table():
    with np.load(ROOT/'decks19.npz',allow_pickle=False) as data:
        names = data["names"].tolist()
        ids = {n:i for i,n in enumerate(names)}
        guesses = {int(key):(names[int(i)],float(rate),int(count)) for key,i,rate,count
                   in zip(data["keys"],data["card"],data["rate"],data["support"])}
        return ids,guesses,json.loads(data["metrics"].item())


@lru_cache(maxsize=256)
def forecast(observed):
    if not 3 <= len(observed) < 8:
        return None
    ids,guesses,meta = _deck_table()
    a,b,c = sorted(ids.get(n,0) for n in observed[:3])
    if not a or a==b or b==c:
        return None
    result = guesses.get((a*len(ids)+b)*len(ids)+c)
    if result and result[0] not in observed and result[2]>=60 and result[1]>=meta["threshold"]-1e-6:
        return result[0]
    return None


@lru_cache(maxsize=1)
def _placements():
    with np.load(ROOT/'placements17.npz',allow_pickle=False) as data:
        names = data['names'].tolist()
        maps = data["maps"]
        return {(names[i],names[j]):m for i,j,m in zip(data["cards"],data["enemies"],maps)}


def relative_tiles(b, card):
    if not b.history:
        return None
    last = b.history[-1]
    if (last.team!='enemy' or last.x is None or not 0.25 <= b.elapsed-last.t <= 5.
            or 7 <= last.x < 11):
        return None
    board = _placements().get((card,last.name))
    if board is None:
        return None
    return board if last.x<7 else board[:,::-1]
