"""Read the pinned replay snapshot as data only, without unpacking any paths."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from royalbot.hand import COSTS
from royalbot.tactics import ANYWHERE

SNAPSHOT = '01fa9b8973b67c8115547f815e9ca0218240fe928aa2f2f33a3c29f040ea7fc9'
CROWNS = re.compile(r'team_crowns=([0-3])&opponent_crowns=([0-3])')
MARKER = re.compile(r'data-x="(\d+)"\s+data-y="(\d+)"\s+data-c="([^"]*)"\s+data-t="(\d+)"\s+data-i="\d+"\s+data-s="([ot])"')
NAMES = ["unknown"] + sorted(COSTS)
IDS = {name:i for i, name in enumerate(NAMES)}


def samples(plays, winner, split):
    decks = [sorted({IDS[c] for t, s, c, y in plays if s == side}) for side in (0, 1)]
    if max(map(len, decks)) != 8:
        return
    # Orientation is used only for the target zone, never as a feature.
    votes = [int((y > 16000) != bool(s)) for t, s, c, y in plays if c not in ANYWHERE]
    if not votes or .15 < sum(votes) / len(votes) < .85:
        return
    bottom = int(sum(votes) * 2 < len(votes))
    history = [[], []]
    for tick, side, name, y in plays:
        c = IDS[name]
        mine, theirs = history[side], history[1 - side]
        prev = {k for t, k in mine[-4:]}
        deck = decks[side]
        choices = [k for k in deck if k not in prev]
        if len(deck) == 8 and c in choices and (side == winner or split == 0):
            # Candidate mask uses only past plays. Missing starting hands and
            # shortened champion cycles are evaluated separately by filtering.
            recent = mine[-3:][::-1] + [(0, 0)] * max(0, 3-len(mine))
            recent += theirs[-3:][::-1] + [(0, 0)] * max(0, 3-len(theirs))
            ids = [k for t, k in recent]
            dt = [min(400, tick-t) if k else 400 for t,k in recent]
            depth = (y if side == bottom else 32000-y) / 1000
            zone = sum(depth >= limit for limit in (16, 19, 25))
            yield [split, int(side == winner), c, zone, tick, *ids, *dt, *choices,
                   *([0]*(8-len(choices)))]
        mine.append((tick, c))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with args.archive.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == SNAPSHOT
    games, chunks, seen, raw = Counter(), [], set(), 0
    with tarfile.open(args.archive, 'r|gz') as archive:
        for m in archive:
            if not (m.isfile() and m.name.startswith("data/raw/") and m.name.endswith(".json")
                    and m.size < 1000000):
                continue
            raw += 1
            try:
                html = json.load(archive.extractfile(m)).get('payload', {}).get('html', '')
            except (ValueError, AttributeError):
                continue
            if not isinstance(html, str):
                continue
            match = CROWNS.search(html)
            markers = MARKER.findall(html)
            if not match or match[1] == match[2] or len(markers) < 16:
                continue
            if len(markers) != html.count('data-ability="0"') or any(c not in IDS for _,_,c,_,_ in markers):
                continue
            plays = sorted((int(t), int(s=='o'), c, int(y)) for x,y,c,t,s in markers)
            if plays[-1][0] > 6400:
                continue
            # Group mirrored copies by timestamp and card sequence, ignoring
            # participant tags, screen orientation and team/opponent order.
            digest = hashlib.sha256(str(sorted((t,c) for t,s,c,y in plays)).encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:4], 'big') % 10
            split = 0 if bucket < 8 else bucket-7
            rows = list(samples(plays, int(match[2] > match[1]), split))
            if rows:
                games[split] += 1
                chunks.append(np.array(rows, np.int16))
    data = np.concatenate(chunks)
    print("raw", raw, "games", games, "rows", np.bincount(data[:,0]), "winning plays",
          np.bincount(data[data[:,1]==1,0]), "4 choices", np.bincount(data[data[:,21]==0,0]))
    np.savez(args.out, data=data, names=NAMES, games=[games[i] for i in range(3)])


if __name__ == '__main__':
    main()
