"""Learn likely missing cards from complete training decks. Keep predictions separate from observations."""
import argparse, itertools, json
from pathlib import Path
import numpy as np

NAMES = json.loads(Path(__file__).with_name('names16.json').read_text())
N = len(NAMES)
ROOT = Path(__file__).resolve().parents[1] / 'royalbot' / 'data'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"decks17.npz")
    parser.add_argument("--manifest",type=Path,help="Optional AlphaClash deck records")
    args = parser.parse_args()
    train,val,test = [],[],[]
    for file in sorted(args.folder.glob('part*.npy')):
        a = np.load(file)
        # One opening row per training perspective. No repeat weighting for long games.
        train.append(a[(a[:,0]==0)&(a[:,6]==0)&(a[:,37]!=0),30:38])
        for split,target in [(1,val),(2,test)]:
            # Before play five: mask every card after the first three.
            rows = a[(a[:,0]==split)&(a[:,9]!=0)&(a[:,10]==0)]
            target.append(np.column_stack((rows[:,7:10], rows[:,6],rows[:,30:34])))
    extra=0
    if args.manifest:
        ids={n:i for i,n in enumerate(NAMES)}
        seen=set()
        additions=[]
        for line in args.manifest.read_text(encoding="utf-8").splitlines():
            rec=json.loads(line)
            if rec["stem"] in seen:
                continue
            seen.add(rec["stem"])
            for d in rec["decks"].values():
                cards=sorted(ids.get((n or "").replace("_","-"),0) for n in d)
                if len(cards)==len(set(cards))==8 and cards[0]>0:
                    additions.append(cards)
        if additions:
            train.append(np.array(additions,dtype=np.uint8))
        extra=len(additions)
    train = np.vstack(train)
    val,test = np.vstack(val),np.vstack(test)
    decks,counts = np.unique(train,axis=0,return_counts=True)
    decks = decks.astype(np.int32)
    triples = np.array(list(itertools.combinations(range(8),3)))
    idx = np.full(N**3,-1,np.int32)
    idx[np.array([a*N*N+b*N+c for a,b,c in itertools.combinations(range(1,N),3)])] = np.arange(
        (N-1)*(N-2)*(N-3)//6)
    table = np.zeros(((N-1)*(N-2)*(N-3)//6,N),np.int32)
    for i,j,k in triples:
        code = decks[:,i]*N*N+decks[:,j]*N+decks[:,k]
        group = idx[code]
        np.add.at(table,(group[:,None],decks),counts[:,None])
    keys = np.flatnonzero(idx>=0)
    support = table.sum(1)//8
    for col in (keys//N//N,keys//N%N,keys%N):
        table[np.arange(len(keys)),col] = 0
    best = table.argmax(1)
    rate = table.max(1)/(support+10)
    def evaluate(rows,cutoff):
        keys = np.sort(rows[:,:3].astype(int),axis=1) @ [N*N,N,1]
        g = idx[keys]
        eligible = (support[g]>=60)&(rate[g]>=cutoff)
        hits = (best[g,None]==rows[:,3:]).any(1)
        return int(eligible.sum()),int((hits&eligible).sum())
    thresholds = [.65,.70,.75,.80]
    checks = [evaluate(val,x) for x in thresholds]
    threshold = next((x for x,(a,b) in zip(thresholds,checks) if a and b/a>=.80),.80)
    cases,hits = evaluate(test,threshold)
    keep = (support>=60)&(rate>=threshold)
    metrics = dict(train=len(train),extra=extra,unique=len(decks),threshold=threshold,
                   test=len(test),cases=cases,hits=hits,triples=int(keep.sum()))
    print("validation",checks,"result",metrics,flush=True)
    np.savez_compressed(args.out,names=NAMES,metrics=json.dumps(metrics),keys=keys[keep],
                        card=best[keep],support=support[keep],rate=rate[keep].astype(np.float32))


if __name__=="__main__":
    main()
