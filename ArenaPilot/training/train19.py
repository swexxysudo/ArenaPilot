"""Widen the 1.7 model, add lane and time interactions, select on validation only."""
import argparse, json, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from train16 import ROOT, NAMES, N, Network, evaluate, truth
from train17 import restore, augment, by_group


def expand(old,device):
    new=Network(512)
    new.a=nn.Linear(384,512)
    new.b=nn.Linear(512,256)
    new.c=nn.Linear(256,192)
    new.card=nn.Linear(192,N)
    new.depth=nn.Linear(192,N*4)
    new.lane=nn.Linear(192,N*3)
    new.to(device)
    with torch.no_grad():
        for key,dst in new.state_dict().items():
            src=old.state_dict()[key]
            if dst.ndim==2:
                dst[:len(src),src.shape[1]:]=0
            dst[tuple(slice(n) for n in src.shape)]=src
    return new


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"sequence19.npz")
    parser.add_argument("--epochs",type=int,default=24)
    args=parser.parse_args()
    torch.manual_seed(1901)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    info=json.loads((args.folder/'info.json').read_text())
    print(device,info,flush=True)
    data=[torch.empty((count,55),dtype=torch.uint8,device=device) for count in info["rows"]]
    pos=[0]*3
    for file in sorted(args.folder.glob("part*.npy")):
        arr=np.load(file)
        for i in range(3):
            block=torch.from_numpy(arr[arr[:,0]==i])
            data[i][pos[i]:pos[i]+len(block)].copy_(block)
            pos[i]+=len(block)
    assert pos==info["rows"]
    train,val,test=data
    prev=restore(ROOT/'sequence17.npz',device)
    model=expand(prev,device)
    optim=torch.optim.AdamW(model.parameters(),lr=.00125,fused=device=="cuda")
    before=evaluate(prev,val)
    print("base val",before,flush=True)
    best=before[0]
    chosen=0
    for epoch in range(args.epochs):
        start=time.perf_counter()
        if epoch in (args.epochs//2,args.epochs-5):
            optim.param_groups[0]['lr']*=.35
        model.train()
        for index in torch.randperm(len(train),device=device).split(16384):
            x=augment(train.index_select(0,index))
            targets=truth(x)
            optim.zero_grad(set_to_none=True)
            logits=model(x)
            loss=sum(w*F.cross_entropy(a,b,reduction="none") for w,a,b in zip((1,.36,.25),logits,targets))
            (loss*(.48+.52*x[:,1].float())).mean().backward()
            optim.step()
        v=evaluate(model,val)
        print(epoch+1,round(time.perf_counter()-start,2),np.round(v[:5],6),flush=True)
        if v[0]<best and v[1]>before[1]:
            best,chosen,state=v[0],epoch+1,copy.deepcopy(model.state_dict())
        if epoch+1-max(chosen,4)>=6:break
    if not chosen:
        raise RuntimeError("No validation gain, retain 1.7")
    model.load_state_dict(state)
    old=evaluate(prev,test)
    score=evaluate(model,test)
    torch.manual_seed(1907)
    partial_old=evaluate(prev,test,noisy=True)
    torch.manual_seed(1907)
    partial=evaluate(model,test,noisy=True)
    groups=[by_group(net,test) for net in (prev,model)]
    test[:,46]=255
    missing=evaluate(model,test)
    missing_old=evaluate(prev,test)
    metrics=dict(info,train=len(train),test=len(test),validation=len(val),width=512,epoch=chosen,
                 epochs_run=epoch+1,top1=score[1],top2=score[2],zone=score[3],lane=score[4],
                 base=[old[1],old[3]],before=old[1:5].tolist(),groups=groups,
                 partial=partial[1],partial_old=partial_old[1],unknown=missing[1],unknown_old=missing_old[1])
    print(json.dumps(metrics),flush=True)
    np.savez(args.out,names=NAMES,metrics=json.dumps(metrics),**{k:v.cpu().numpy() for k,v in state.items()})

if __name__=="__main__":main()
