"""Lightweight preference among left, middle and right. No tile permissions."""
import json
from pathlib import Path
import numpy as np
from .combat import confirmed, stats


class FieldPrior:
    def __init__(self):
        with np.load(Path(__file__).with_name('data')/'field19.npz',allow_pickle=False) as archive:
            self.ids={name:i for i,name in enumerate(archive['names'].tolist())}
            self.metrics=json.loads(archive['metrics'].item())
            self.params={key:archive[key] for key in archive.files if key.endswith(('weight','bias'))}
        with np.load(Path(__file__).with_name('data')/'counters19.npz',allow_pickle=False) as archive:
            if archive['names'].tolist()!=list(self.ids):
                raise ValueError("Разные словари карт")
            self.counter_metrics=json.loads(archive['metrics'].item())
            self.lift=archive['lift']

    def counters(self,danger):
        # Weight distinct visible threats in priority order. Do not count
        # each member of a group as another play of the same card.
        score=None
        seen=set()
        for u in danger:
            i=self.ids.get(u.name,0)
            if not i or i in seen or not confirmed(u):
                continue
            seen.add(i)
            if score is None:
                score=self.lift[i]*.32
            else:
                score+=self.lift[i]*(.18 if len(seen)==2 else .10)
            if len(seen)>=3:
                break
        return None if score is None else score.clip(-.46,.46)

    def features(self,b):
        values=np.zeros(17,np.float32)
        values[0]=min(10,max(0,b.elixir))/10
        for u in b.units:
            if not confirmed(u):
                continue
            unit=stats(u)
            ours=u.team=='ally'
            offset=1+8*int(u.x>=9)+4*int(not ours)
            values[offset]+=1
            if (u.y>=15) != ours:
                values[offset+1]+=1
            if unit.get('flying'):
                values[offset+2]+=1
            if unit.get('building'):
                values[offset+3]+=1
        values[1:]=np.minimum(values[1:],5)/3
        return values

    def predict(self,features,cards):
        p=self.params
        weight=p['0.weight']
        shared=np.einsum('ij,j->i',weight[:,len(self.ids):],features)+p['0.bias']
        x=np.maximum(0,shared+weight[:,cards].T)
        x=np.maximum(0,x@p['2.weight'].T+p['2.bias'])
        return x@p['4.weight'].T+p['4.bias']

    def infer(self,b,options):
        cards=[name for name in options if self.ids.get(name,0)]
        if not cards or b.source not in ('digit','bar') or b.elixir is None:
            return {}
        features=self.features(b)
        if not (features[1] or features[5] or features[9] or features[13]):
            return {}
        logits=self.predict(features,[self.ids[n] for n in cards])
        delta=np.maximum(-.32,(logits-logits.max(axis=1,keepdims=True))*.18)
        return {name:np.repeat(v,[7,4,7]) for name,v in zip(cards,delta)}
