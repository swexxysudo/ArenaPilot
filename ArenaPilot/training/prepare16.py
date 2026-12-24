"""Anonymized event logs to compact causal sequence batches. No screen data or user IDs."""
import argparse, concurrent.futures, json, hashlib, struct
from pathlib import Path
import numpy as np

NAMES = json.loads(Path(__file__).with_name("names16.json").read_text())
IDS = {n:i for i,n in enumerate(NAMES)}
TEAM = ('team', 'opponent')
PACK = struct.Struct('<HBBBB')


def compact(path):
    import pyarrow.parquet as pq
    out = []
    for batch in pq.ParquetFile(path).iter_batches(128,columns=['result','payload_json']):
        for result, raw in zip(*[col.to_pylist() for col in batch.columns]):
            if result not in ('victory','defeat'):
                continue
            try:
                obj = json.loads(raw)
                deck = [sorted(IDS[c['card_key'].removesuffix('-ev1').removesuffix('-hero')]
                               for c in obj['battle'][s]['players'][0]['deck']) for s in TEAM]
                if any(len(set(d)) != 8 or len(d)!=8 or 0 in d for d in deck):
                    continue
                moves = []
                for e in obj['events']:
                    if e['kind'] != 'play_card':
                        continue
                    f = e['source_fields']
                    t, s, c = e['replay_tick_20hz'], TEAM.index(e['side']), IDS[e['card_key']]
                    if c not in deck[s] or f['data_i'] not in (0,1) or not 0 <= t <= 6400:
                        raise ValueError()
                    x,y = f['data_x'], f['data_y']
                    if not (0 <= x <= 18000 and 0 <= y <= 32000):
                        raise ValueError()
                    if s != f['data_i']:
                        x,y = 18000-x, 32000-y
                    moves.append((t,s,c,min(17,x//1000),min(31,y//1000)))
                if len(moves) < 16:
                    continue
                moves.sort(key=lambda e:e[0])
                # Same grouping as prepare_games.py, independent of side labels and orientation.
                digest = hashlib.sha256(str(sorted((t,NAMES[c]) for t,s,c,x,y in moves)).encode()).digest()
                out.append((digest, int(result=='defeat'), bytes(deck[0]+deck[1]),
                            b''.join(PACK.pack(*e) for e in moves)))
            except (KeyError, TypeError, IndexError, ValueError, AttributeError, struct.error):
                continue
    return out


def encode(games, extended=False):
    lens = np.array([len(row[3])//6 for row in games])
    side_decks = np.frombuffer(b''.join(r[2] for r in games),np.uint8).reshape(-1,2,8)
    winner = np.array([r[1] for r in games])
    split = np.array([max(0,int.from_bytes(r[0][:4],'big')%10-7) for r in games])
    data = np.frombuffer(b''.join(r[3] for r in games),np.uint8).reshape(-1,6)
    group = np.repeat(np.arange(len(games)), lens)
    tick = data[:,0].astype(np.int32) + 256*data[:,1].astype(np.int32)
    side,c,x,y = data[:,2:].T
    # Index the six previous plays per side. Mask across game boundaries.
    index = np.arange(len(data))
    hist = []
    for team in (0,1):
        ids = np.flatnonzero(side == team)
        if not len(ids):
            hist.append(np.full((len(index), 6), -1, dtype=np.intp))
            continue
        pos = np.searchsorted(ids,index,side='left')[:,None] - np.arange(1,7)
        k = ids[np.maximum(0,pos)]
        hist.append(np.where((pos>=0)&(group[k]==group[:,None])&(tick[k]<tick[:,None]), k, -1))
    mine = np.where(side[:,None]==0,hist[0],hist[1])
    other = np.where(side[:,None]==0,hist[1],hist[0])
    past = np.concatenate((mine,other),axis=1)
    cards = np.where(past>=0,c[past],0)
    # Half-second resolution. 40 seconds is enough to preserve slow cycles.
    ages = np.where(past>=0,np.minimum(80,(tick[:,None]-tick[past]+5)//10),80)
    deck = side_decks[group,side]
    eligible = (deck[:,:,None]!=cards[:,None,:4]).all(axis=2)
    options = np.sort(np.where(eligible,deck,255),axis=1)
    options[options==255]=0
    # Own and enemy locations expressed in the acting player's coordinates.
    k = past[:,[0,1,6,7]]
    px = np.where(k<0,0,np.where(side[k]==side[:,None],x[k]+1,18-x[k]))
    py = np.where(k<0,0,np.where(side[k]==side[:,None],y[k]+1,32-y[k]))
    chosen = (options==c[:,None])
    win = side==winner[group]
    ok = chosen.any(axis=1) & ((split[group]==0) | (win & (options[:,4]==0)))
    # 0..5 metadata, 6:18 history, 18:30 ages, 30:38 slots, 38:42 X, 42:46 Y.
    arr = np.column_stack((split[group],win,c,y,x,tick//40,cards,ages,options,px,py)).astype(np.uint8)
    if extended:
        from features17 import additional
        arr = np.column_stack((arr,additional(group,tick,side,c,x,y,past,NAMES)))
    used = np.unique(group[ok])
    return arr[ok],np.bincount(split[used],minlength=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--extended",action="store_true")
    args = parser.parse_args()
    files = sorted(args.folder.glob("*-part-*.parquet"))
    if not files:
        parser.error("No replay shards found in the input folder")
    args.out.mkdir(exist_ok=True)
    seen = set()
    counts = np.zeros(3,np.int64)
    totals = counts.copy()
    raw = unique = 0
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i, batch in enumerate(pool.map(compact,files)):
            fresh = []
            raw += len(batch)
            for record in batch:
                if record[0] not in seen:
                    seen.add(record[0])
                    fresh.append(record)
            if not fresh:
                continue
            unique += len(fresh)
            arr, count = encode(fresh,args.extended)
            counts += count
            totals += np.bincount(arr[:,0],minlength=3)
            np.save(args.out / f"part{i:03}.npy",arr)
            if i%5==0:
                print(i,counts,totals,flush=True)
    if not totals.any():
        parser.error("No usable replay events found")
    info = dict(files=len(files),valid=raw,unique=unique,games=counts.tolist(),rows=totals.tolist())
    print(info,flush=True)
    (args.out/'info.json').write_text(json.dumps(info))


if __name__ == '__main__':
    main()
