"""Fit and evaluate relative placement preferences with horizontal reflection."""
import argparse, json
from pathlib import Path
import numpy as np

NAMES = json.loads(Path(__file__).with_name("names16.json").read_text())
N = len(NAMES)
ROOT = Path(__file__).resolve().parents[1] / "royalbot" / "data"


def examples(a):
    # Last opponent action is the latest move, on a distinct side, within 5s.
    ok = ((a[:,12]!=0) & (a[:,40]>0) & ((a[:,40]<=7)|(a[:,40]>=12))
          & (a[:,24]<a[:,18]) & (a[:,24]<=10) & (a[:,24]>=1))
    a = a[ok].astype(np.int32)
    col = np.where(a[:,40]<=7,a[:,4],17-a[:,4])
    cell = 18*a[:,3]+col
    return a[:,2],a[:,12],cell,a[:,1]


def build(folder):
    hist = np.zeros((N,N,576),np.float32)
    neutral = np.zeros((N,576),np.float32)
    seen = 0
    for part in sorted(folder.glob("part*.npy")):
        data = np.load(part)
        data = data[data[:,0]==0]
        np.add.at(neutral,(data[:,2],data[:,3].astype(int)*18+data[:,4]),.55+.45*data[:,1])
        card,enemy,cell,won = examples(data)
        np.add.at(hist,(card,enemy,cell),.55+.45*won)
        seen += len(card)
    neutral = neutral.reshape(N,32,18)
    neutral = (neutral+neutral[:,:,::-1]).reshape(N,576)
    neutral /= neutral.sum(1,keepdims=True).clip(min=1)
    return hist,neutral,seen


def evaluate(folder,split,tables):
    numbers = np.zeros((len(tables),2))
    n = 0
    for part in sorted(folder.glob("part*.npy")):
        data = np.load(part)
        card,enemy,cell,_ = examples(data[data[:,0]==split])
        n += len(card)
        for i,table in enumerate(tables):
            best = table[card,enemy]
            numbers[i,0] += (best==cell).sum()
            numbers[i,1] += ((np.abs(best%18-cell%18)<=1)&(np.abs(best//18-cell//18)<=1)).sum()
    return n,numbers/n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"placements17.npz")
    args = parser.parse_args()
    hist,neutral,seen = build(args.folder)
    baseline = np.broadcast_to(neutral.argmax(1)[:,None],(N,N))
    smoothing = [10,40,120,350]
    counts = hist.sum(2)
    estimators = [np.where(counts>=60,(hist+s*neutral[:,None,:]).argmax(2),baseline) for s in smoothing]
    nv,val = evaluate(args.folder,1,estimators)
    i = int((val[:,0]+val[:,1]).argmax())
    nt,test = evaluate(args.folder,2,[baseline,estimators[i]])
    cards,enemies = np.where(counts>=60)
    rates = hist[cards,enemies] + smoothing[i]*neutral[cards]
    # Store only common pairs. Smooth neighboring tiles slightly for soft ranking.
    rates = rates.reshape(-1,32,18)
    padded = np.pad(rates,((0,0),(1,1),(1,1)))
    rates += .15*(padded[:,:-2,1:-1]+padded[:,2:,1:-1]+padded[:,1:-1,:-2]+padded[:,1:-1,2:])
    rates /= rates.max((1,2),keepdims=True)
    maps = np.rint(255*np.sqrt(rates)).astype(np.uint8)
    metrics = dict(train=seen,validation=nv,test=nt,pairs=len(maps),smooth=smoothing[i],
                   baseline=test[0].tolist(),score=test[1].tolist())
    print(metrics,flush=True)
    np.savez_compressed(args.out,metrics=json.dumps(metrics),names=NAMES,cards=cards,
                        enemies=enemies,maps=maps)


if __name__ == "__main__":
    main()
