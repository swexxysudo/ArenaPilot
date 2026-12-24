"""Adapt the 1.6 sequence network to mana, longer placement history and reflection."""
from pathlib import Path
import argparse, copy, json, time
import numpy as np
import torch
from torch.nn import functional as F
from train16 import ROOT, NAMES, Network, evaluate, truth


def restore(path,device,expand=False):
    with np.load(path,allow_pickle=False) as p:
        assert p["names"].tolist()==NAMES
        weights = {k:torch.from_numpy(p[k]) for k in p.files if k.endswith(('weight','bias'))}
    net = Network(len(weights['a.bias']))
    if expand and weights['a.weight'].size(1)==234:
        weights['a.weight'] = F.pad(weights['a.weight'], (0,22))
    if weights['a.weight'].size(1)==256:
        net.a = torch.nn.Linear(256,len(weights['a.bias']))
    net.load_state_dict(weights)
    return net.to(device)


def augment(batch):
    # Reflect the entire board including the label, keeping blank locations blank.
    reflect = torch.rand((len(batch),1),device=batch.device)<.5
    batch[:,4:5] = torch.where(reflect,17-batch[:,4:5],batch[:,4:5])
    for start in (38,47):
        col = batch[:,start:start+4]
        col.copy_(torch.where(reflect & (col!=0),19-col,col))
    return batch


@torch.no_grad()
def by_group(model, rows):
    counts = torch.zeros(5,2,device=rows.device,dtype=torch.float64)
    spells = torch.tensor([name in ("the-log","zap","fireball","arrows","rocket","lightning",
                                     "barbarian-barrel","poison","tornado","giant-snowball")
                           for name in NAMES],device=rows.device)
    prices = json.loads(Path(__file__).with_name("costs17.json").read_text())
    price = torch.tensor([prices.get(c,100) for c in NAMES],device=rows.device)
    model.eval()
    for x in rows.split(16384):
        scores = model(x)[0]
        card = x[:,2].long()
        slots = x[:,30:38].long()
        good = slots.gather(1,scores.argmax(1,keepdim=True)).squeeze(1)==card
        mana = x[:,46].float()/10
        affordable = price[slots]<=mana[:,None]+.04
        feasible = (price[card]<=mana+.04) & (affordable.sum(1)>=2)
        filtered = scores.masked_fill(~affordable,-1e6)
        legal_hit = slots.gather(1,filtered.argmax(1,keepdim=True)).squeeze(1)==card
        for i,mask in enumerate((mana<4,mana>=8,spells[card],x[:,24]<=8,feasible)):
            counts[i,0] += mask.sum()
            counts[i,1] += (mask & (legal_hit if i==4 else good)).sum()
    return (counts[:,1]/counts[:,0]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"sequence17.npz")
    parser.add_argument("--epochs",type=int,default=15)
    args = parser.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads((args.folder/'info.json').read_text())
    print(device,info,flush=True)
    data = [torch.empty((count,55),dtype=torch.uint8,device=device) for count in info["rows"]]
    indices = [0]*3
    for file in sorted(args.folder.glob("part*.npy")):
        arr = np.load(file)
        for i in range(3):
            block = torch.from_numpy(arr[arr[:,0]==i])
            data[i][indices[i]:indices[i]+len(block)].copy_(block)
            indices[i] += len(block)
    assert indices == info["rows"]
    train,val,test = data
    prev = restore(ROOT/'sequence16.npz',device)
    model = restore(ROOT/'sequence16.npz',device,True)
    optim = torch.optim.AdamW(model.parameters(),lr=.00125,fused=(device=="cuda"))
    best = evaluate(prev,val)[0]
    print("base val",best,flush=True)
    chosen = 0
    for epoch in range(args.epochs):
        start = time.perf_counter()
        if epoch in (args.epochs//2,args.epochs-3):
            optim.param_groups[0]['lr'] *= .35
        model.train()
        for index in torch.randperm(len(train),device=device).split(16384):
            x = augment(train.index_select(0,index))
            targets = truth(x)
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = sum(w*F.cross_entropy(a,b,reduction="none") for w,a,b in zip((1,.36,.25),logits,targets))
            (loss*(.55+.45*x[:,1].float())).mean().backward()
            optim.step()
        v = evaluate(model,val)
        print(epoch+1, round(time.perf_counter()-start,2),np.round(v[:5],6),flush=True)
        if v[0] < best:
            best, chosen, state = v[0], epoch+1, copy.deepcopy(model.state_dict())
        if epoch+1-chosen>=5:
            break
    if not chosen:
        raise RuntimeError("No validation gain, retain 1.6")
    model.load_state_dict(state)
    old = evaluate(prev,test)
    score = evaluate(model,test)
    torch.manual_seed(1740)
    partial_old = evaluate(prev,test,noisy=True)
    torch.manual_seed(1740)
    partial = evaluate(model,test,noisy=True)
    groups = [by_group(net,test) for net in (prev,model)]
    test[:,46] = 255
    missing = evaluate(model,test)
    metrics = dict(info,train=len(train),test=len(test),validation=len(val),width=320,epoch=chosen,
                   top1=score[1],top2=score[2],zone=score[3],lane=score[4],base=[old[1],old[3]],
                   before=old[1:5].tolist(),groups=groups,partial=partial[1],
                   partial_old=partial_old[1],unknown=missing[1])
    print(json.dumps(metrics),flush=True)
    np.savez(args.out,names=NAMES,metrics=json.dumps(metrics),**{k:v.cpu().numpy() for k,v in state.items()})


if __name__ == "__main__":
    main()
