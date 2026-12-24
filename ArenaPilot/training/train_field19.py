"""Train an independent lane hint from the simulator-aligned archive, never on a test shard."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]/'royalbot'/'data'
names=json.loads(Path(__file__).with_name('names16.json').read_text())
def norm(n):
    return ''.join(x for x in n.lower().removeprefix('hero') if x.isalpha())


def build(folder):
    source=pq.read_table(next(folder.glob('card_catalog*'))).to_pylist()
    ids={norm(n):i for i,n in enumerate(names)}
    lut=np.zeros(256,np.int64)
    for v in source:
        lut[v['card_id']]=ids.get(norm(v['name']),0)
    allrows=[[],[],[]]
    count=0
    for file in sorted(folder.glob('aligned*')):
        t=pq.read_table(file,columns=['shard_id','hand_ids','card_action','entity_feats_f16',
                                    'pos_x','global_feats','outcome'])
        part=int(t['shard_id'][0].as_py())
        split=0 if part<28 else (1 if part<30 else 2)
        count+=len(t)
        act=t['card_action'].to_numpy()
        hand=t['hand_ids'].combine_chunks().values.to_numpy().reshape(-1,4)
        chosen=lut[hand[np.arange(len(t)),act%4]]
        mask=(act!=4)&(chosen!=0)
        x=t['pos_x'].to_numpy()[mask]
        f=np.frombuffer(t['entity_feats_f16'].combine_chunks().buffers()[1],np.float16).reshape(-1,48,14)[mask].astype('f')
        # In this schema our towers (team bit 1) have y near 0.18.
        # Ignore time-to-next-action, private resources, outcome and hidden cards as inputs.
        alive=(f[:,:,6]==0)&(f[:,:,7]==1)
        own=f[:,:,0]>.5
        near=f[:,:,2]<.53
        features=[]
        for left in [True,False]:
            side=(f[:,:,1]<.5)==left
            for team in [True,False]:
                u=side&alive&(own==team)
                front=u&(near!=team)
                features.extend([u.sum(1),front.sum(1),(u&(f[:,:,4]>.5)).sum(1),
                                (u&(f[:,:,5]>.5)).sum(1)])
        mana=t['global_feats'].combine_chunks().values.to_numpy().reshape(-1,24)[mask,0]
        win=(t['outcome'].to_numpy()[mask]>0)
        y=np.where(x<7,0,np.where(x>=11,2,1))
        allrows[split].append(np.column_stack([chosen[mask],y,win,mana,*features]).astype('f'))
    print('read',count,flush=True)
    return [torch.from_numpy(np.concatenate(a)) for a in allrows]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'field19.npz')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(191)
    train,val,test=build(args.folder)
    print([len(v) for v in (train,val,test)],flush=True)
    net=nn.Sequential(nn.Linear(len(names)+17,96),nn.ReLU(),nn.Linear(96,48),nn.ReLU(),nn.Linear(48,3))
    def features(a):
        return torch.cat((F.one_hot(a[:,0].long(),len(names)).float(),a[:,3:4],a[:,4:].clamp(max=5)/3),1)
    def score(data):
        with torch.no_grad():
            z=net(features(data))
            labels=data[:,1].long()
            return F.cross_entropy(z,labels).item(),(z.argmax(1)==labels).float().mean().item()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    best=10
    for epoch in range(24):
        if epoch in (13,19):
            opt.param_groups[0]['lr']*=.35
        for idx in torch.randperm(len(train)).split(4096):
            a=train[idx]
            reflect=torch.rand(len(a))<.5
            a[reflect,4:]=a[reflect,4:].roll(8,1)
            a[reflect,1]=2-a[reflect,1]
            logits=net(features(a))
            loss=F.cross_entropy(logits,a[:,1].long(),reduction='none')
            opt.zero_grad(set_to_none=True)
            (loss*(.72+.28*a[:,2])).mean().backward()
            opt.step()
        err,acc=score(val)
        print(epoch+1,round(err,5),round(acc,5),flush=True)
        if err<best:
            chosen=epoch+1
            state={k:v.clone() for k,v in net.state_dict().items()}
            best=err
        if epoch+1-chosen>=5:break
    net.load_state_dict(state)
    counts=np.zeros((len(names),3))
    np.add.at(counts,(train[:,0].numpy().astype(int),train[:,1].numpy().astype(int)),1)
    base=(counts.argmax(1)[test[:,0].numpy().astype(int)]==test[:,1].numpy()).mean()
    err,acc=score(test)
    meta=dict(train=len(train),val=len(val),test=len(test),epoch=chosen,accuracy=acc,baseline=base)
    print(meta,flush=True)
    assert acc>base
    np.savez(args.out,names=names,metrics=json.dumps(meta),**{k:v.numpy() for k,v in state.items()})

if __name__=='__main__':main()
