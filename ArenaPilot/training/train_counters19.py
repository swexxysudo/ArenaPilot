"""Estimate the conditional preference for an affordable reply under pressure."""
import argparse, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'royalbot'/'data'
names=json.loads(Path(__file__).with_name('names16.json').read_text())
N=len(names)
prices=json.loads(Path(__file__).with_name('costs17.json').read_text())
price=np.array([prices.get(c,99) for c in names])
price[0]=99


def samples(data):
    # Bridge or closer, after a visible play. Ignore the first four uncertain draws.
    mask=((data[:,1]==1)&(data[:,12]!=0)&(data[:,24]>=1)&(data[:,24]<=10)&
          (data[:,24]<data[:,18])&(data[:,44]>=12)&(data[:,34]==0))
    a=data[mask]
    slots=a[:,30:34]
    legal=price[slots]*10<=a[:,46:47]
    ok=(legal.sum(1)>=2)&(price[a[:,2]]*10<=a[:,46])
    return a[ok,0],a[ok,12],a[ok,2],slots[ok],legal[ok]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"counters19.npz")
    args=parser.parse_args()
    records=[samples(np.load(f)) for f in sorted(args.folder.glob("part*.npy"))]
    split,enemy,card,slots,legal=[np.concatenate(v) for v in zip(*records)]
    train=split==0
    used=np.bincount(enemy[train].astype(int)*N+card[train],minlength=N*N).reshape(N,N)
    seen=np.bincount((enemy[train,None].astype(int)*N+slots[train])[legal[train]],minlength=N*N).reshape(N,N)
    prior=(used.sum(0)+10)/(seen.sum(0)+30)
    def table(k):
        rates=(used+k*prior)/(seen+k)
        return np.where(seen>=40,np.log(rates/prior).clip(-1.3,1.3),0.)
    def score(i,bonus):
        m=split==i
        scores=(np.log(prior[slots[m]])+bonus[enemy[m,None],slots[m]])
        actions=np.where(legal[m],scores,-100).argmax(1)
        return float((slots[m][np.arange(m.sum()),actions]==card[m]).mean())
    k=max((25,80,240,600),key=lambda x:score(1,table(x)))
    lifts=table(k)
    metrics=dict(train=int(train.sum()),test=int((split==2).sum()),pairs=int((seen>=40).sum()),
                 smoothing=k,base=score(2,lifts*0),accuracy=score(2,lifts))
    print(metrics)
    assert metrics['accuracy']>metrics['base']
    np.savez_compressed(args.out,names=names,metrics=json.dumps(metrics),lift=lifts.astype('f'))

if __name__=="__main__":main()
