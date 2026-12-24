"""Numerically compare our ONNX export to a reviewed local copy of Buttercup by B)."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

from export_buttercup import read_payload, DEFAULT_OUT


def generate(seed, hand_count, enemy_count):
    r = np.random.default_rng(seed)
    n = int(r.integers(6, 55))

    def ids(n, start=1, end=120):
        return r.integers(start, end, size=n, dtype=np.int64)

    def f(*shape):
        return r.random(shape, dtype=np.float32)

    nh, no = max(hand_count, 1), max(enemy_count, 1)
    return {
        "unit_id": ids(n, 200, 425),
        "entities": f(n, 32),
        "cells": ids((n, 1), 0, 100),
        "hand": ids(4),
        "deck": ids(8),
        "forms": ids(8, 0, 3),
        "next_id": ids(1),
        "our_mask": np.array([[hand_count > 0]], np.float32),
        "their_mask": np.array([[enemy_count > 0]], np.float32),
        "our_plays": ids(nh),
        "their_plays": ids(no),
        "our_times": f(nh, 4),
        "our_places": f(nh, 10),
        "their_places": f(no, 6),
        "own": f(1, 91),
        "history_info": f(1, 2),
        "spatial_info": f(1, 12),
        "opponent": f(1, 10),
        "likely_hand": ids(4) if seed % 2 else np.zeros(1, np.int64),
        "likely_next": ids(1),
        "timing": f(1, 11),
    }


def reference(model, values):
    def t(key):
        return torch.as_tensor(values[key])

    def b(key):
        return t(key)[None]

    batch = dict(
        node_ids=b("unit_id"),
        nodes=b("entities"),
        cells=b("cells").squeeze(-1),
        node_mask=torch.ones_like(b("unit_id"), dtype=torch.bool),
        hand_ids=b("hand"),
        deck_ids=b("deck"),
        forms=b("forms"),
        next_id=t("next_id"),
        history_ids=b("our_plays"),
        history_values=b("our_times"),
        spatial_plays=b("our_places"),
        opponent_play_values=b("their_places"),
        opponent_play_ids=b("their_plays"),
        opponent_next_id=t("likely_next"),
        opponent_hand_ids=b("likely_hand"),
        revealed_ids=torch.zeros((1, 32), dtype=torch.long),
        history_length=torch.tensor([int(t("our_mask").item() * len(t("our_plays")))]),
        opponent_play_length=torch.tensor([int(t("their_mask").item() * len(t("their_plays")))]),
        own=t("own"),
        history_known=t("history_info")[:, 0],
        history_truncated=t("history_info")[:, 1],
        spatial_evidence=t("spatial_info"),
        opponent_public=t("opponent"),
    )
    with torch.inference_mode():
        state = model.spatial(batch)["decision_state"]
        gate = model.timing(torch.cat((state, t("timing")), 1))
        cards = model.spatial.card_logits(state, b("hand"))
        tiles = model.spatial.placement_logits(state.expand(4, -1), t("hand"))
        return [v.cpu().numpy() for v in (gate, cards, tiles)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_source", type=Path)
    parser.add_argument("--model", default=str(DEFAULT_OUT / "policy.onnx"))
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    payload = read_payload(args.reviewed_source)
    sys.path.insert(0, str(args.reviewed_source.resolve()))
    from live_bot.buttercup_model_v3 import from_payload_v3

    torch.set_num_threads(2)
    model = from_payload_v3(payload).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
    timings, errors, hits = [], [], []
    sizes = [(0, 0), (1, 3), (7, 10), (17, 0), (29, 21), (64, 64)]
    for i in range(args.count):
        data = generate(i, *sizes[i % len(sizes)])
        expected = reference(model, data)
        then = time.perf_counter()
        actual = session.run(None, data)
        timings.append((time.perf_counter() - then) * 1000)
        errors.append([abs(a - e).max() for a, e in zip(actual, expected)])
        hits.append([(a.argmax(-1) == e.argmax(-1)).mean() for a, e in zip(actual, expected)])
    print(
        "samples",
        args.count,
        "maximum absolute errors",
        np.max(errors, 0),
        "argmax agreement",
        np.mean(hits, 0),
        "ms p50,95",
        np.percentile(timings, [50, 95]),
    )
    if str(args.model).endswith("policy.onnx"):
        assert np.max(errors) < 0.001


if __name__ == "__main__":
    main()
