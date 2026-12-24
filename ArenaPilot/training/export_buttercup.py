"""Build the portable ONNX graph from the published Buttercup by B) checkpoint.

Conversion only. The installed player never opens .pt, imports torch, or runs
downloaded code. Input is a verified local copy of the Hugging Face model repo.
For the exact revision see SOURCE. Compare against the upstream PyTorch forward
pass with training/compare_policy.py after reviewing the upstream sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as NH
import torch

SOURCE = "https://huggingface.co/beeahk/buttercup-clash-royale-ai-model/tree/28427bf50fe9c321efa440de50410b681a4baa5b"
SHA = "59d9221f90a27f2e9ba860c8e954569c8e239b1f844aafd80478416a292de770"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "royalbot" / "data"


def read_payload(root):
    path = root / "buttercup-e8.pt"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected checkpoint. See the pinned revision in SOURCE.")
    if torch.serialization.get_unsafe_globals_in_checkpoint(path):
        raise ValueError("Checkpoint uses unsupported globals")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["spec"]
    assert spec["encoder"] == "pool" and spec["embed"] == 48 and spec["width"] == 2048
    return payload


def make_graph(payload):
    """Fixed batch=1, variable entity and history lengths, outputs for all cards."""
    p = {k.removeprefix("spatial."): v.detach().numpy() for k, v in payload["model"].items()}
    assert not p["embedding.weight"][0].any()
    nodes, initializers, inputs = [], [], []

    def data(array, name=None):
        name = name or f"const_{len(initializers)}"
        initializers.append(NH.from_array(np.ascontiguousarray(array), name))
        return name

    def x(name, dims, dtype=T.FLOAT):
        inputs.append(H.make_tensor_value_info(name, dtype, dims))
        return name

    def op(typ, *args, name=None, **kw):
        key = name or f"{typ}_{len(nodes)}"
        nodes.append(H.make_node(typ, args, [key], name=key, **kw))
        return key

    def join(*args):
        return op("Concat", *args, axis=1)

    def linear(arg, key, act=False, out=None):
        v = op(
            "Gemm",
            arg,
            data(p[key + ".weight"], key + ".w"),
            data(p[key + ".bias"], key + ".b"),
            transB=1,
            name=out,
        )
        return op("Gelu", v) if act else v

    def norm(val, key):
        return op(
            "LayerNormalization",
            val,
            data(p[key + ".weight"]),
            data(p[key + ".bias"]),
            axis=-1,
            epsilon=1e-5,
        )

    def reshape(val, shape):
        return op("Reshape", val, data(np.array(shape, np.int64)))

    def conv(val, key):
        y = op(
            "Conv", val, data(p[key + ".weight"]), data(p[key + ".bias"]), strides=[2, 2], pads=[1, 1, 1, 1]
        )
        return op("Gelu", y)

    def gru(features, key):
        # ONNX uses update, reset, candidate, whereas torch uses reset first.
        def pack(which):
            arr = p[f"{key}.{which}_l0"]
            a, b, c = np.split(arr, 3)
            return np.concatenate([b, a, c], axis=0)[None, ...]

        w, r = pack("weight_ih"), pack("weight_hh")
        b = np.concatenate([pack("bias_ih"), pack("bias_hh")], axis=1)
        seq = op("Unsqueeze", features, data(np.array([1], np.int64)))
        nodes.append(
            H.make_node(
                "GRU",
                [seq, data(w), data(r), data(b)],
                ["", key],
                name=key,
                hidden_size=512,
                linear_before_reset=1,
            )
        )
        return reshape(key, [1, 512])

    zero_axis = data(np.array([0], np.int64))
    embed_table = data(p["embedding.weight"], "embed")

    def tokens(key, num):
        return op("Gather", embed_table, x(key, [num], T.INT64), axis=0)

    def mean(arg):
        return op("ReduceMean", arg, zero_axis, keepdims=1)

    # Live observation uses no pad rows. Six crown towers are ordinary entities.
    unit = tokens("unit_id", "n")
    node = linear(join(unit, x("entities", ["n", 32])), "entity.0", True)
    node = linear(node, "entity.2")
    pooled = [mean(node), op("ReduceMax", node, zero_axis, keepdims=1)]
    cells = x("cells", ["n", 1], T.INT64)
    layer = op(
        "ScatterND",
        data(np.zeros((576, 16), np.float32)),
        cells,
        linear(node, "spatial_channels"),
        reduction="add",
    )
    grid = reshape(op("Transpose", layer, perm=[1, 0]), [1, 16, 32, 18])
    grid = conv(conv(grid, "grid.0"), "grid.2")
    flat = linear(reshape(grid, [1, 10240]), "grid.5", True)
    forms = op("Gather", data(p["form_embedding.weight"]), x("forms", [8], T.INT64))
    deck = mean(linear(join(tokens("deck", 8), forms), "deck_encoder.0", True))
    hand = tokens("hand", 4)
    hids = tokens("our_plays", "h")
    oids = tokens("their_plays", "o")
    seen = x("our_mask", [1, 1])
    other = x("their_mask", [1, 1])
    own_gru = op("Mul", gru(join(hids, x("our_times", ["h", 4])), "own_history"), seen)
    spatial_gru = op("Mul", gru(join(hids, x("our_places", ["h", 10])), "spatial_history"), seen)
    opp_gru = op("Mul", gru(join(oids, x("their_places", ["o", 6])), "opponent_history"), other)
    fused = join(
        *pooled,
        flat,
        reshape(hand, [1, 192]),
        tokens("next_id", 1),
        deck,
        x("own", [1, 91]),
        own_gru,
        # v3 encodes only our plays in the first history branch.
        data(np.zeros((1, 48), np.float32)),
        x("history_info", [1, 2]),
        spatial_gru,
        x("spatial_info", [1, 12]),
        x("opponent", [1, 10]),
        mean(tokens("likely_hand", "k")),
        tokens("likely_next", 1),
        opp_gru,
    )
    trunk = op("Gelu", norm(linear(fused, "fuse.0"), "fuse.1"))
    residual = linear(linear(trunk, "trunk.0", True), "trunk.2")
    state = norm(op("Add", trunk, residual), "norm")
    # Keep raw logits, so the caller can mask legal cards, tiles and abilities.
    hidden = linear(join(state, x("timing", [1, 11])), "timing.network.0", True)
    linear(hidden, "timing.network.2", out="gate")
    query = linear(state, "slot_query")
    similarity = op("MatMul", query, op("Transpose", hand, perm=[1, 0]))
    op("Div", similarity, data(np.asarray([48**0.5], np.float32)), name="cards")
    states = op("Expand", state, data(np.array([4, 2048], np.int64)))
    places = linear(join(states, hand), "position.0", True)
    linear(places, "position.2", out="tiles")
    outputs = [
        H.make_tensor_value_info(n, T.FLOAT, dims)
        for n, dims in [("gate", [1, 3]), ("cards", [1, 4]), ("tiles", [4, 576])]
    ]
    graph = H.make_graph(nodes, "Buttercup-e8-single-observation", inputs, outputs, initializer=initializers)
    model = H.make_model(
        graph, opset_imports=[H.make_opsetid("", 20)], ir_version=9, producer_name="Arena Pilot"
    )
    H.set_model_props(model, {"credit": "Buttercup by B)", "source": SOURCE, "sha256": SHA})
    onnx.checker.check_model(model)
    return model


def export(root, out):
    out.mkdir(exist_ok=True, parents=True)
    payload = read_payload(root)
    graph = make_graph(payload)
    onnx.save(graph, out / "policy.onnx")
    src = root / "generated"

    def read(name):
        return json.loads((src / (name + ".json")).read_bytes())

    db = read("engine_catalog")
    anchors = read("level_anchors_crforge")["anchors"]
    info = {
        "credit": "Buttercup by B)",
        "source": SOURCE,
        "weights_sha256": SHA,
        "vocab": payload["spec"]["vocabulary"],
        "evo": {
            row["base_card"]: row["normal_plays_before_evolution"]
            for row in read("evolution_cycle_catalog")["rules"]
        },
        "costs": {k: v["fields"]["ManaCost"] for k, v in db["cards"].items() if "ManaCost" in v["fields"]},
        "stats": {},
    }
    for key, row in db["definitions"].items():
        family, _, name = key.partition(".")
        if family not in ("CHARACTER", "BUILDING", "EXT"):
            continue
        fields = row["fields"]
        a = anchors.get(name, {})
        info["stats"][name] = [
            a.get("max_hp", 0),
            a.get("level", 11),
            int(family == "BUILDING"),
            int(bool(fields.get("FlyingHeight"))),
            int(bool(fields.get("AttacksAir"))),
            int(bool(fields.get("TargetOnlyBuildings"))),
        ]
    for name in ("PrincessTower", "KingTower"):
        a = anchors[name]
        info["stats"][name] = [a["max_hp"], a["level"], 2, 0, 1, 0]
    (out / "policy.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copyfile(root / "LICENSE", out / "Buttercup_LICENSE.txt")
    print("Exported", out / "policy.onnx")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = cli.parse_args()
    export(args.source, args.out)
