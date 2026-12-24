"""Train two multistage sequence models and compare them to the frozen v1.5 model."""
from pathlib import Path
import argparse, json, time, copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] / 'royalbot' / 'data'
NAMES = json.loads(Path(__file__).with_name("names16.json").read_text())
N = len(NAMES)


class Network(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.emb = nn.Embedding(N,16,padding_idx=0)
        self.a = nn.Linear(234,width)
        self.b = nn.Linear(width,160)
        self.c = nn.Linear(160,128)
        self.card = nn.Linear(128,N)
        self.depth = nn.Linear(128,N*4)
        self.lane = nn.Linear(128,N*3)

    def forward(self, x, noisy=False):
        ids = x[:,6:18].long()
        age = x[:,18:30].float()
        slots = x[:,30:38].long()
        px, py = x[:,38:42].float(), x[:,42:46].float()
        visible = px > 0
        if self.training or noisy:
            # Partial location and history dropout for missed screen detections.
            keep = torch.rand_like(age) > (.065 if self.training else .15)
            ids = ids * keep
            age = torch.where(keep, age, 80.)
            visible = visible & (torch.rand_like(px)>.18) & torch.cat((keep[:,:2],keep[:,6:8]),1)
        clock = x[:,5:6].float()
        hand = self.emb(slots).sum(1) / (slots!=0).sum(1,keepdim=True).clamp(min=1)
        data = torch.cat((self.emb(ids).flatten(1), hand, torch.log1p(age*.5)/3.72,
                          clock/150, (clock>=60).float(), (px-9.5)/9*visible,
                          (py-16.5)/16*visible, visible.float()),1)
        if self.a.in_features >= 256:
            more_x,more_y = x[:,47:51].float(),x[:,51:55].float()
            more_visible = more_x > 0
            mana = x[:,46:47].float() / 10
            known = mana <= 10
            if self.training or noisy:
                more_visible = (more_visible & (torch.rand_like(more_x)>.18)
                                & torch.cat((keep[:,2:4],keep[:,8:10]),1))
                known = known & (torch.rand_like(mana)>.12)
                mana = (mana + torch.randn_like(mana)*.18).clamp(0,10)
            thresholds = torch.arange(2,10,device=x.device)
            levels = ((mana-thresholds)*2+.5).clamp(0,1)
            data = torch.cat((data, (more_x-9.5)/9*more_visible,
                              (more_y-16.5)/16*more_visible, more_visible.float(),
                              mana/10*known, known.float(), levels*known),1)
        if self.a.in_features == 384:
            # Interactions between the last two plays of each side and
            # their lane and recency. Masked locations have zero weight.
            recent = torch.cat((ids[:,:2],ids[:,6:8]),1)
            dt = torch.cat((age[:,:2],age[:,6:8]),1)
            emb = self.emb(recent)
            by_side = emb * (((px-9.5)/6).clamp(-1,1)*visible).unsqueeze(2)
            by_time = emb * (1.-dt/16).clamp(0,1).unsqueeze(2)
            data = torch.cat((data,by_side.flatten(1),by_time.flatten(1)),1)
        h = F.dropout(F.relu(self.a(data)),.10,training=self.training)
        z = F.relu(self.c(F.relu(self.b(h))))
        target = x[:,2:3].long()
        logits = self.card(z).gather(1,slots).masked_fill(slots==0,-1e5)
        def select(layer,k):
            return layer(z).view(-1,N,k).gather(1,target[:,:,None].expand(-1,-1,k)).squeeze(1)
        return logits,select(self.depth,4),select(self.lane,3)


def truth(x):
    y = x[:,3].long()
    col = x[:,4].long()
    return ((x[:,30:38]==x[:,2:3]).long().argmax(1),
            (y>=16).long()+(y>=19)+(y>=25), (col>=7).long()+(col>=11))


def previous(x,p):
    ids = torch.cat((x[:,6:9],x[:,12:15]),1).long()
    dt = torch.cat((x[:,18:21],x[:,24:27]),1).float()*.5
    clock = x[:,5:6].float()*2
    z = torch.cat((p['emb.weight'][ids].flatten(1),torch.log1p(dt.clamp(max=20))/3.05,
                   clock/300,(clock>=120).float()),1)
    def affine(name,z):
        return F.linear(z,p[name+'.weight'],p[name+'.bias'])
    z = F.relu(affine('b',F.relu(affine('a',z))))
    return (affine('card',z).gather(1,x[:,30:34].long()),
            affine('depth',z).view(-1,N,4).gather(1,x[:,2:3,None].long().expand(-1,-1,4)).squeeze(1))


@torch.no_grad()
def evaluate(model, rows, prev=None, noisy=False):
    model.eval()
    totals = torch.zeros(7,device=rows.device,dtype=torch.float64)
    for x in rows.split(16384):
        outputs = model(x,noisy)
        card,zone,lane = truth(x)
        scores = outputs[0]
        loss = sum(w*F.cross_entropy(a,b,reduction="sum") for w,a,b in zip((1,.36,.25),outputs,(card,zone,lane)))
        hits = [loss, (scores.argmax(1)==card).sum(), (scores.topk(2).indices==card[:,None]).any(1).sum(),
                (outputs[1].argmax(1)==zone).sum(),(outputs[2].argmax(1)==lane).sum()]
        if prev is not None:
            base = previous(x,prev)
            hits.extend([(base[0].argmax(1)==card).sum(),(base[1].argmax(1)==zone).sum()])
        totals[:len(hits)] += torch.stack(hits)
    return (totals / len(rows)).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"sequence16.npz")
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--widths",type=int,nargs="+",default=[192,320])
    parser.add_argument("--resume",type=Path,help="Continue from an exported model of the same width")
    args = parser.parse_args()
    torch.manual_seed(1635)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads((args.folder/'info.json').read_text())
    print(device,info,flush=True)
    data = [torch.empty((count,46),dtype=torch.uint8,device=device) for count in info["rows"]]
    indices = [0]*3
    for file in sorted(args.folder.glob("part*.npy")):
        arr = np.load(file)
        for i in range(3):
            block = torch.from_numpy(arr[arr[:,0]==i])
            data[i][indices[i]:indices[i]+len(block)].copy_(block)
            indices[i] += len(block)
    assert indices == info['rows']
    train,val,test = data
    prior = np.load(ROOT/'sequence.npz')
    assert NAMES == prior['names'].tolist()
    prev = {k:torch.from_numpy(prior[k]).to(device) for k in prior if k.endswith(('weight','bias'))}
    best = float('inf')
    for width in args.widths:
        net = Network(width).to(device)
        start = 0
        if args.resume:
            checkpoint = np.load(args.resume)
            assert checkpoint['names'].tolist() == NAMES
            start = json.loads(checkpoint["metrics"].item())["epoch"]
            net.load_state_dict({k:torch.from_numpy(checkpoint[k]) for k in net.state_dict()})
            v = evaluate(net,val)
            best, best_width, chosen, best_state = v[0], width, start, copy.deepcopy(net.state_dict())
            print("resume",best_width,start,v[:5],flush=True)
        optim = torch.optim.AdamW(net.parameters(),lr=.0009 if start else .004,fused=(device=="cuda"))
        for epoch in range(args.epochs):
            t = time.perf_counter()
            net.train()
            if epoch in (args.epochs//2, args.epochs-2):
                optim.param_groups[0]['lr'] *= .35
            for index in torch.randperm(len(train),device=device).split(16384):
                x = train.index_select(0,index)
                targets = truth(x)
                optim.zero_grad(set_to_none=True)
                pred = net(x)
                loss = sum(w*F.cross_entropy(a,b,reduction="none") for w,a,b in zip((1,.36,.25),pred,targets))
                (loss * (.55 + .45*x[:,1].float())).mean().backward()
                optim.step()
            v = evaluate(net,val)
            print(width,start+epoch+1,round(time.perf_counter()-t,2),np.round(v[:5],5),flush=True)
            if v[0] < best:
                best = v[0]
                best_state = copy.deepcopy(net.state_dict())
                best_width, chosen = width, start+epoch+1
                np.savez(args.out.with_suffix('.partial.npz'),names=NAMES,
                         **{k:v.cpu().numpy() for k,v in best_state.items()})
    net = Network(best_width).to(device)
    net.load_state_dict(best_state)
    score = evaluate(net,test,prev)
    partial = evaluate(net,test,noisy=True)
    metrics = dict(info,train=len(train),test=len(test),validation=len(val),width=best_width,epoch=chosen,
                   top1=score[1],top2=score[2],zone=score[3],lane=score[4],base=score[5:].tolist(),
                   partial=partial[1])
    print(json.dumps(metrics),flush=True)
    np.savez(args.out,names=NAMES,metrics=json.dumps(metrics),**{k:v.cpu().numpy() for k,v in best_state.items()})
    args.out.with_suffix('.partial.npz').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
