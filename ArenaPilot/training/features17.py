"""Causal resources and extra spatial history. No future moves or result as inputs."""
import json
from pathlib import Path
import numpy as np

def additional(group,tick,side,c,x,y,past,names):
    costs = json.loads(Path(__file__).with_name("costs17.json").read_text())
    price = np.array([costs.get(s,0) for s in names])[c]
    # Infer elixir BEFORE each action, using past actions only. Mirror, abilities,
    # pumps and nonstandard game modes can make this approximation imperfect.
    table = np.arange(6401)
    regen = table + np.maximum(0,table-2400) + np.maximum(0,table-4800)
    mana = np.empty(len(tick),np.uint8)
    for team in (0,1):
        ids = np.flatnonzero(side==team)
        groups = group[ids]
        # Advance teams in parallel, one play per game in each round.
        starts = np.flatnonzero(np.r_[True,groups[1:]!=groups[:-1]])
        stops = np.r_[starts[1:],len(ids)]
        last = np.zeros(len(starts),np.int32)
        bank = np.full(len(starts),5*56,np.int32)
        prev = np.zeros(len(starts),np.int32)
        for pos in range(int((stops-starts).max())):
            j = np.flatnonzero(starts+pos<stops)
            ind = ids[starts[j]+pos]
            now = regen[tick[ind]]
            current = np.minimum(560,bank[j]+now-last[j])
            mana[ind] = (current*10+28)//56
            spent = np.where(c[ind]==names.index("mirror"),np.minimum(10,prev[j]+1),price[ind])
            bank[j] = np.maximum(0,current-spent*56)
            prev[j] = spent
            last[j] = now
    k = past[:,[2,3,8,9]]
    px = np.where(k<0,0,np.where(side[k]==side[:,None],x[k]+1,18-x[k]))
    py = np.where(k<0,0,np.where(side[k]==side[:,None],y[k]+1,32-y[k]))
    return np.column_stack((mana,px,py)).astype(np.uint8)
