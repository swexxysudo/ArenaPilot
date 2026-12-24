"""Audit shipped CPU scores against a deterministic sample of withheld games."""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from royalbot.sequence import SequencePrior, LegacySequence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stride",type=int,default=67)
    args = parser.parse_args()
    model, base = SequencePrior("sequence16.npz"), LegacySequence()
    assert model.ids == base.ids
    total = np.zeros(7)
    count = 0
    for part in sorted(args.folder.glob("part*.npy")):
        data = np.load(part)
        for row in data[data[:,0]==2][::args.stride].astype(int):
            t = row[5] * 2
            ids, ages, choices = row[6:18],row[18:30]/2,row[30:34]
            xs,ys = [[v-1 if v else None for v in group] for group in (row[38:42],row[42:46])]
            scores, depth, lane = model.predict(ids,ages,t,choices,xs,ys)
            hidden = model.predict(ids,ages,t,choices,[None]*4,[None]*4)[0]
            prev, old_depth = base.predict(ids[[0,1,2,6,7,8]],ages[[0,1,2,6,7,8]],t)
            card,y,x = row[2:5]
            zone = np.searchsorted([16,19,25],y,side='right')
            side = np.searchsorted([7,11],x,side='right')
            total += [choices[prev[choices].argmax()] == card,choices[scores[choices].argmax()] == card,
                      old_depth[card].argmax() == zone,depth[card].argmax() == zone,
                      lane[card].argmax() == side, choices[hidden[choices].argmax()] == card,
                      card in choices[np.argsort(-scores[choices])[:2]]]
            count += 1
    print(count, "old/new cards, old/new zone, lane, no locations, top2",total/count)
    assert total[1]>total[0] and total[3]>total[2] and total[5]>total[0]
    assert abs(total[1]/count-model.metrics["top1"]) < .02


if __name__ == "__main__":
    main()
