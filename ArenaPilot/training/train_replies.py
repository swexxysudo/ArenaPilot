"""Fit a smoothed conditional card model using only adjacent, winner-side responses."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import argparse
import json

SOURCE = "https://huggingface.co/datasets/Cochon123/clash-royale-replays"
REV = "10cca44e9d863d06cf078f142d3e744f78698b0a"
OUTPUT = Path(__file__).resolve().parents[1] / "royalbot" / "data" / "replies.json"


def dataset(folder):
    def read(name):
        with (folder / (name + ".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    matches = {m["battle_id"]: m for m in read("matches")}
    groups = defaultdict(list)
    for e in read("events"):
        if e["event_type"] == "card_play":
            groups[e["battle_id"]].append(e)
    # Keep entire matches together, including any repeated content hashes.
    split = sorted(set(m["content_hash"] for m in matches.values()))
    train_ids = set(split[:len(split) * 4 // 5])
    train, test = [], []
    for mid, m in matches.items():
        scores = m["crowns"]
        if scores["team"] == scores["opponent"]:
            continue
        winner = max(scores, key=scores.get)
        deck = sorted(m["decks"][winner])
        if len(set(deck)) != 8:
            continue
        events = sorted(groups[mid], key=lambda e: e["sequence"])
        target = train if m["content_hash"] in train_ids else test
        for a, b in zip(events, events[1:]):
            if a["side"] == winner or b["side"] != winner or b["card"] not in deck:
                continue
            if 0.25 <= b["seconds"] - a["seconds"] <= 5.0:
                target.append((a["card"], b["card"], deck))
    return train, test, len(train_ids), len(split) - len(train_ids)


def fit(rows):
    opportunities, selected = Counter(), Counter()
    seen, pairs = Counter(), Counter()
    for enemy, card, deck in rows:
        opportunities.update(deck)
        selected[card] += 1
        seen.update((enemy, c) for c in deck)
        pairs[enemy, card] += 1
    base = {c: (selected[c] + 4) / (n + 32) for c, n in opportunities.items()}
    lift = defaultdict(dict)
    for (enemy, c), n in seen.items():
        if n < 15:
            continue
        # Shrink uncertain response rates towards each card's ordinary frequency.
        rate = (pairs[enemy, c] + 32 * base[c]) / (n + 32)
        lift[enemy][c] = round(max(-0.65, min(0.65, math.log(rate / base[c]))), 5)
    return base, dict(lift)


def evaluate(rows, base, lift):
    hits = [0, 0]
    for enemy, played, deck in rows:
        for i in range(2):
            def score(c):
                return math.log(base.get(c, 1 / 8)) + i * lift.get(enemy, {}).get(c, 0)
            hits[i] += max(deck, key=score) == played
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Local copy of cleaned-legacy")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train, test, n, k = dataset(args.folder)
    base, lift = fit(train)
    hits = evaluate(test, base, lift)
    metrics = dict(train_matches=n, test_matches=k, train_examples=len(train),
                   test_examples=len(test), base_hits=hits[0], response_hits=hits[1])
    print(metrics, [round(100 * h / len(test), 2) for h in hits])
    result = dict(source=SOURCE, revision=REV, license="MIT", metrics=metrics, lift=lift)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
