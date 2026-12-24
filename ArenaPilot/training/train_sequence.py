"""Learn card and depth priors from previous actions only. CPU training with PyTorch."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1] / "royalbot" / "data"


class Sequence(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 16, padding_idx=0)
        self.a = nn.Linear(104, 128)
        self.b = nn.Linear(128, 80)
        self.card = nn.Linear(80, n)
        self.depth = nn.Linear(80, n * 4)

    def forward(self, row):
        ids = row[:, 5:11]
        dt = row[:, 11:17].float() / 20
        clock = row[:, 4:5].float() / 20
        x = torch.cat((self.emb(ids).flatten(1), torch.log1p(dt) / 3.05,
                       clock / 300, (clock >= 120).float()), 1)
        z = F.relu(self.a(x))
        z = F.dropout(z, .18, training=self.training)
        z = F.relu(self.b(z))
        choices = row[:, 17:]
        logits = self.card(z).gather(1, choices).masked_fill(choices == 0, -1e5)
        depth = self.depth(z).view(len(row), -1, 4)[torch.arange(len(row)), row[:, 2]]
        return logits, depth


def targets(row):
    return (row[:, 17:] == row[:, 2:3]).long().argmax(1)


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    total = np.zeros(5)
    for x in rows.split(2048):
        scores, zones = model(x)
        y = targets(x)
        total += [F.cross_entropy(scores, y, reduction='sum').item(),
                  F.cross_entropy(zones, x[:, 3], reduction='sum').item(),
                  (scores.argmax(1) == y).sum().item(),
                  (scores.topk(2).indices == y[:, None]).any(1).sum().item(),
                  (zones.argmax(1) == x[:, 3]).sum().item()]
    return total / len(rows)


def baseline(train, rows, names):
    # Same per-card frequency + response adjustment used in the small 1.3 model.
    selected = np.bincount(train[:, 2], minlength=len(names)) + 4
    chances = np.bincount(train[:, 17:].ravel(), minlength=len(names)) + 32
    scores = np.log(selected / chances)
    scores[0] = -1e5
    lift = json.loads((ROOT / "replies.json").read_bytes())["lift"]
    table = np.array([[lift.get(e, {}).get(c, 0.) for c in names] for e in names])
    visible = ((rows[:, 14] >= 5) & (rows[:, 14] <= 100) & (rows[:, 14] < rows[:, 11]))
    options = rows[:, 17:]
    adjustment = table[rows[:, 8:9], options] * visible[:, None]
    guess = (scores[options] + adjustment).argmax(1)
    zones = np.zeros((len(names), 4))
    np.add.at(zones, (train[:, 2], train[:, 3]), 1)
    return [float((options[np.arange(len(rows)), guess] == rows[:, 2]).mean()),
            float((zones.argmax(1)[rows[:,2]] == rows[:,3]).mean())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'sequence.npz')
    args = parser.parse_args()
    torch.manual_seed(427)
    torch.set_num_threads(4)
    data = np.load(args.input, allow_pickle=False)
    names = data["names"].tolist()
    rows = torch.from_numpy(data["data"]).long()
    train = rows[rows[:, 0] == 0]
    val = rows[(rows[:, 0] == 1) & (rows[:, 21] == 0)]
    test = rows[(rows[:, 0] == 2) & (rows[:, 21] == 0)]
    model = Sequence(len(names))
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    best = float("inf")
    print("train, validation, test", len(train), len(val), len(test), flush=True)
    for epoch in range(24):
        model.train()
        if epoch in (10, 17):
            opt.param_groups[0]["lr"] *= .4
        for batch in torch.randperm(len(train)).split(2048):
            x = train[batch]
            logits, depth = model(x)
            rank = F.cross_entropy(logits, targets(x), reduction='none')
            zone = F.cross_entropy(depth, x[:, 3], reduction='none')
            loss = ((rank + .45 * zone) * (.45 + .55 * x[:, 1].float())).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v = evaluate(model, val)
        print(epoch + 1, np.round(v, 5), flush=True)
        objective = v[0] + .45 * v[1]
        if objective < best:
            best, chosen, state = objective, epoch + 1, copy.deepcopy(model.state_dict())
        elif epoch + 1 - chosen >= 5:
            break
    model.load_state_dict(state)
    base = baseline(train.numpy(), test.numpy(), names)
    results = evaluate(model, test)
    metrics = dict(games=data["games"].tolist(), train=len(train), validation=len(val), test=len(test),
                   epoch=chosen, base=base, top1=results[2], top2=results[3], zone=results[4])
    print(metrics, flush=True)
    np.savez(args.out, names=names, metrics=json.dumps(metrics),
             **{k: v.numpy() for k,v in state.items()})


if __name__ == '__main__':
    main()
